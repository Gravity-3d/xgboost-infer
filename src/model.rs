//! XGBoost model representation and parser.
//!
//! Parses the dumps produced by XGBoost's `save_model` (`gbtree` and `dart`
//! boosters, numerical and categorical splits) and validates them eagerly so
//! that prediction cannot fail on malformed model data. Both the text-JSON
//! and the binary UBJSON formats are decoded into one `serde_json::Value`
//! tree and validated by a single shared path. Unknown JSON fields are
//! tolerated because the dump format evolves across XGBoost versions.

use std::path::Path;

use serde_json::Value;

use crate::tree::Tree;
use crate::{Error, Result};

/// Objective transform applied to the summed tree margins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObjectiveKind {
    /// `reg:squarederror`: the raw margin is the prediction.
    RegSquarederror,
    /// `binary:logistic`: sigmoid of the margin.
    BinaryLogistic,
    /// `multi:softprob`: softmax over per-class margins.
    MultiSoftprob,
}

/// A parsed XGBoost model.
///
/// Fields are opaque; inspect the model with [`Model::num_features`],
/// [`Model::num_classes`] and [`Model::objective`], and evaluate rows with
/// [`crate::Predictor`].
#[derive(Debug, Clone)]
pub struct Model {
    pub(crate) num_features: usize,
    pub(crate) num_classes: usize,
    pub(crate) objective: String,
    pub(crate) objective_kind: ObjectiveKind,
    /// Base margin(s) added before tree contributions. For
    /// `binary:logistic` this is the logit of `base_score`; for
    /// `multi:softprob` it holds one raw margin per class.
    pub(crate) base_margins: Vec<f64>,
    /// Per-tree dart drop weights (`weight_drop`), quantized to f32 like
    /// libxgboost stores them. `None` for `gbtree` boosters and for dart
    /// dumps without weights (implicitly all `1.0`).
    pub(crate) tree_weights: Option<Vec<f64>>,
    pub(crate) feature_names: Vec<String>,
    pub(crate) trees: Vec<Tree>,
}

impl Model {
    /// Parse a model from an XGBoost `save_model` JSON dump string.
    ///
    /// This is the text-JSON format; the binary UBJSON dialect written by
    /// `save_model(format='ubj')` loads through [`Model::from_ubjson`] and
    /// shares this exact parsing path.
    ///
    /// The `gbtree` and `dart` gradient boosters are supported, including
    /// numerical and categorical splits. Returns [`Error::InvalidModel`] for
    /// malformed JSON, missing or ill-typed required fields, unsupported
    /// boosters/objectives, malformed categorical split metadata or dart
    /// `weight_drop` arrays, inconsistent node arrays or out-of-range tree
    /// references.
    pub fn from_json(s: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(s)
            .map_err(|e| Error::InvalidModel(format!("malformed JSON: {e}")))?;
        Self::from_value(&root)
    }

    /// Parse a model from an XGBoost `save_model` UBJSON binary dump.
    ///
    /// XGBoost's UBJSON dialect is big-endian: object keys are length-prefixed
    /// byte strings and arrays are strongly typed with an explicit element
    /// count. The document is decoded into the same value tree as the JSON
    /// path and then validated by the identical field-extraction code, so a
    /// `.ubj` dump written by the same `save_model` call yields predictions
    /// that are bit-identical to the JSON dump.
    ///
    /// The entire input must be consumed: trailing bytes are rejected.
    /// Malformed or truncated input reports [`Error::InvalidModel`] with the
    /// failing byte offset and never panics.
    pub fn from_ubjson(bytes: &[u8]) -> Result<Self> {
        let root = crate::ubj::parse_ubjson(bytes)?;
        Self::from_value(&root)
    }

    /// Load a model from an XGBoost UBJSON file on disk.
    ///
    /// Returns [`Error::Io`] if the file cannot be read and
    /// [`Error::InvalidModel`] if its contents are not a valid model.
    pub fn from_file_ubj<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_ubjson(&bytes)
    }

    /// Build a model from an already-parsed JSON value tree.
    ///
    /// Both text JSON ([`Model::from_json`]) and the binary UBJSON dialect
    /// ([`Model::from_ubjson`]) are decoded into a `serde_json::Value` tree
    /// first; this shared path guarantees identical field extraction and
    /// validation for the two formats.
    fn from_value(root: &Value) -> Result<Self> {
        let learner = require_field(root, "learner", "")?;

        // learner.learner_model_param
        let params = require_field(learner, "learner_model_param", "learner")?;
        let param_path = "learner.learner_model_param";
        let base_score_raw = require_str(params, "base_score", param_path)?;
        let base_score = parse_base_score(base_score_raw)?;
        let num_feature_raw = require_field(params, "num_feature", param_path)?;
        let num_features =
            parse_param_usize(num_feature_raw, &join_path(param_path, "num_feature"))?;
        if num_features == 0 {
            return Err(Error::InvalidModel(format!(
                "`{}.num_feature` must be greater than 0",
                param_path
            )));
        }
        let raw_num_class = match params.as_object().and_then(|o| o.get("num_class")) {
            None | Some(Value::Null) => 0,
            Some(v) => parse_param_usize(v, &join_path(param_path, "num_class"))?,
        };

        // learner.objective
        let objective = require_field(learner, "objective", "learner")?;
        let objective_name = require_str(objective, "name", "learner.objective")?.to_string();
        let objective_kind = match objective_name.as_str() {
            "reg:squarederror" => ObjectiveKind::RegSquarederror,
            "binary:logistic" => ObjectiveKind::BinaryLogistic,
            "multi:softprob" => ObjectiveKind::MultiSoftprob,
            other => {
                return Err(Error::InvalidModel(format!(
                    "unsupported objective `{other}` (supported: reg:squarederror, binary:logistic, multi:softprob)"
                )));
            }
        };

        // learner.feature_names: optional; absent/null/empty means the model
        // was saved without feature names (named prediction then errors).
        let feature_names = match learner.as_object().and_then(|o| o.get("feature_names")) {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(arr)) => {
                let mut names = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    let s = item.as_str().ok_or_else(|| {
                        Error::InvalidModel(format!(
                            "`learner.feature_names[{i}]` must be a string, got {item}"
                        ))
                    })?;
                    names.push(s.to_string());
                }
                names
            }
            Some(other) => {
                return Err(Error::InvalidModel(format!(
                    "field `learner.feature_names` must be an array, got {other}"
                )));
            }
        };

        // learner.gradient_booster: `gbtree` (plain / rf) or `dart`, which
        // wraps the same gbtree model payload under `gbtree` and adds
        // per-tree `weight_drop`.
        let booster = require_field(learner, "gradient_booster", "learner")?;
        let booster_path = "learner.gradient_booster";
        let booster_name = require_str(booster, "name", booster_path)?;
        let (booster_model, model_path, weight_drop_raw) = match booster_name {
            "gbtree" => (
                require_field(booster, "model", booster_path)?,
                join_path(booster_path, "model"),
                None,
            ),
            "dart" => {
                let gbtree_path = join_path(booster_path, "gbtree");
                let gbtree = require_field(booster, "gbtree", booster_path)?;
                if !gbtree.is_object() {
                    return Err(Error::InvalidModel(format!(
                        "field `{gbtree_path}` must be an object"
                    )));
                }
                if let Some(inner_name) = gbtree.as_object().and_then(|o| o.get("name")) {
                    if !inner_name.is_null() && inner_name.as_str() != Some("gbtree") {
                        return Err(Error::InvalidModel(format!(
                            "field `{gbtree_path}.name` must be `gbtree` for a dart booster"
                        )));
                    }
                }
                let model_path = join_path(&gbtree_path, "model");
                let model = require_field(gbtree, "model", &gbtree_path)?;
                let weight_drop = match booster.as_object().and_then(|o| o.get("weight_drop")) {
                    None | Some(Value::Null) => None,
                    Some(raw) => Some(parse_f64_array(
                        raw,
                        &join_path(booster_path, "weight_drop"),
                    )?),
                };
                (model, model_path, weight_drop)
            }
            other => {
                return Err(Error::InvalidModel(format!(
                    "unsupported booster `{other}` (only gbtree and dart are supported)"
                )));
            }
        };
        let trees_val = require_field(booster_model, "trees", &model_path)?;
        let tree_vals = trees_val.as_array().ok_or_else(|| {
            Error::InvalidModel(format!(
                "field `{}` must be an array",
                join_path(&model_path, "trees")
            ))
        })?;

        // tree_info is optional in old dumps; default every tree to class 0.
        let tree_info = parse_tree_info(booster_model, tree_vals.len(), &model_path)?;

        // dart weight_drop: absent/null means every tree weighs 1.0; when
        // present there must be exactly one weight per tree. libxgboost
        // stores weight_drop as float32, so the values are quantized to f32
        // exactly like split_conditions: JSON decimals are 7-digit f32
        // round-trips while the UBJSON dialect carries the exact f32 bits,
        // and only this shared quantization makes the two loaders produce
        // bit-identical dart predictions.
        let tree_weights = match weight_drop_raw {
            None => None,
            Some(weights) => {
                if weights.len() != tree_vals.len() {
                    return Err(Error::InvalidModel(format!(
                        "`{booster_path}.weight_drop` has length {}, expected {} (one per tree)",
                        weights.len(),
                        tree_vals.len()
                    )));
                }
                Some(weights.into_iter().map(quantize_f32).collect())
            }
        };

        // Objective-specific configuration of class count and base margins.
        let mut num_classes = 0usize;
        let base_margins = match objective_kind {
            ObjectiveKind::RegSquarederror => vec![base_score[0]],
            ObjectiveKind::BinaryLogistic => {
                let b = base_score[0];
                if !(b > 0.0 && b < 1.0) {
                    return Err(Error::InvalidModel(format!(
                        "binary:logistic requires base_score strictly between 0 and 1, got {b}"
                    )));
                }
                vec![(b / (1.0 - b)).ln()]
            }
            ObjectiveKind::MultiSoftprob => {
                if raw_num_class < 2 {
                    return Err(Error::InvalidModel(format!(
                        "multi:softprob requires num_class >= 2, got {raw_num_class}"
                    )));
                }
                num_classes = raw_num_class;
                for (i, class_id) in tree_info.iter().enumerate() {
                    if *class_id >= num_classes {
                        return Err(Error::InvalidModel(format!(
                            "tree_info[{i}] = {class_id} is not less than num_class = {num_classes}"
                        )));
                    }
                }
                match base_score.len() {
                    1 => vec![base_score[0]; num_classes],
                    n if n == num_classes => base_score.clone(),
                    n => {
                        return Err(Error::InvalidModel(format!(
                            "base_score has {n} entries, expected 1 or num_class = {num_classes}"
                        )));
                    }
                }
            }
        };

        let mut trees = Vec::with_capacity(tree_vals.len());
        for (i, tree_val) in tree_vals.iter().enumerate() {
            trees.push(parse_tree(tree_val, i, num_features, tree_info[i])?);
        }

        Ok(Model {
            num_features,
            num_classes,
            objective: objective_name,
            objective_kind,
            base_margins,
            tree_weights,
            feature_names,
            trees,
        })
    }

    /// Load a model from an XGBoost JSON file on disk.
    ///
    /// Text JSON only; for the binary UBJSON dump use [`Model::from_file_ubj`].
    ///
    /// Returns [`Error::Io`] if the file cannot be read and
    /// [`Error::InvalidModel`] if its contents are not a valid model.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())?;
        Self::from_json(&text)
    }

    /// Number of input features the model expects.
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Number of output classes; `0` unless the objective is `multi:softprob`.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Objective name exactly as stored in the model (e.g. `"binary:logistic"`).
    pub fn objective(&self) -> &str {
        &self.objective
    }
}

fn join_path(parent: &str, key: &str) -> String {
    if parent.is_empty() {
        key.to_string()
    } else {
        format!("{parent}.{key}")
    }
}

fn require_field<'a>(parent: &'a Value, key: &str, parent_path: &str) -> Result<&'a Value> {
    let full = join_path(parent_path, key);
    let obj = parent.as_object().ok_or_else(|| {
        Error::InvalidModel(format!(
            "missing required field `{full}` (parent is not a JSON object)"
        ))
    })?;
    match obj.get(key) {
        Some(v) if !v.is_null() => Ok(v),
        _ => Err(Error::InvalidModel(format!(
            "missing required field `{full}`"
        ))),
    }
}

fn require_str<'a>(parent: &'a Value, key: &str, parent_path: &str) -> Result<&'a str> {
    let full = join_path(parent_path, key);
    let value = require_field(parent, key, parent_path)?;
    value
        .as_str()
        .ok_or_else(|| Error::InvalidModel(format!("field `{full}` must be a string")))
}

fn parse_param_usize(value: &Value, path: &str) -> Result<usize> {
    match value {
        Value::String(s) => s.trim().parse::<usize>().map_err(|_| {
            Error::InvalidModel(format!(
                "field `{path}` must be a non-negative integer string, got `{s}`"
            ))
        }),
        Value::Number(n) => n
            .as_u64()
            .and_then(|u| usize::try_from(u).ok())
            .ok_or_else(|| {
                Error::InvalidModel(format!(
                    "field `{path}` must be a non-negative integer, got {n}"
                ))
            }),
        other => Err(Error::InvalidModel(format!(
            "field `{path}` must be a string, got {other}"
        ))),
    }
}

/// Parse `base_score`: optional surrounding `[ ]`, comma-separated `f64`s.
fn parse_base_score(raw: &str) -> Result<Vec<f64>> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut values = Vec::new();
    for part in inner.split(',') {
        let token = part.trim();
        let value: f64 = token.parse().map_err(|_| {
            Error::InvalidModel(format!("invalid base_score entry `{token}` in `{raw}`"))
        })?;
        if !value.is_finite() {
            return Err(Error::InvalidModel(format!(
                "base_score entry `{token}` in `{raw}` is not finite"
            )));
        }
        values.push(value);
    }
    if values.is_empty() {
        return Err(Error::InvalidModel(format!(
            "base_score `{raw}` must contain at least one value"
        )));
    }
    Ok(values)
}

fn parse_tree_info(
    booster_model: &Value,
    num_trees: usize,
    model_path: &str,
) -> Result<Vec<usize>> {
    let path = join_path(model_path, "tree_info");
    let raw = match booster_model.as_object().and_then(|o| o.get("tree_info")) {
        None | Some(Value::Null) => return Ok(vec![0usize; num_trees]),
        Some(v) => v,
    };
    let arr = raw
        .as_array()
        .ok_or_else(|| Error::InvalidModel(format!("field `{path}` must be an array")))?;
    if arr.len() != num_trees {
        return Err(Error::InvalidModel(format!(
            "`{path}` has length {} but trees has length {num_trees}",
            arr.len()
        )));
    }
    let mut info = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let value = item.as_i64().filter(|n| *n >= 0).ok_or_else(|| {
            Error::InvalidModel(format!("`{path}[{i}]` must be a non-negative integer"))
        })?;
        let class_id = usize::try_from(value)
            .map_err(|_| Error::InvalidModel(format!("`{path}[{i}]` = {value} is out of range")))?;
        info.push(class_id);
    }
    Ok(info)
}

fn parse_i32_array(value: &Value, path: &str) -> Result<Vec<i32>> {
    let arr = value
        .as_array()
        .ok_or_else(|| Error::InvalidModel(format!("field `{path}` must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_i64()
            .ok_or_else(|| Error::InvalidModel(format!("`{path}[{i}]` must be an integer")))?;
        let n = i32::try_from(n).map_err(|_| {
            Error::InvalidModel(format!("`{path}[{i}]` = {n} is out of range for i32"))
        })?;
        out.push(n);
    }
    Ok(out)
}

fn parse_i64_array(value: &Value, path: &str) -> Result<Vec<i64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| Error::InvalidModel(format!("field `{path}` must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let n = item
            .as_i64()
            .ok_or_else(|| Error::InvalidModel(format!("`{path}[{i}]` must be an integer")))?;
        out.push(n);
    }
    Ok(out)
}

fn parse_optional_array<T>(
    tree: &Value,
    key: &str,
    ctx: &str,
    parse: fn(&Value, &str) -> Result<Vec<T>>,
) -> Result<Option<Vec<T>>> {
    match tree.as_object().and_then(|o| o.get(key)) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => Ok(Some(parse(raw, &join_path(ctx, key))?)),
    }
}

fn parse_f64_array(value: &Value, path: &str) -> Result<Vec<f64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| Error::InvalidModel(format!("field `{path}` must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let x = item
            .as_f64()
            .ok_or_else(|| Error::InvalidModel(format!("`{path}[{i}]` must be a number")))?;
        out.push(x);
    }
    Ok(out)
}

fn check_len(name: &str, actual: usize, expected: usize, ctx: &str) -> Result<()> {
    if actual != expected {
        return Err(Error::InvalidModel(format!(
            "`{ctx}.{name}` has length {actual}, expected {expected} (parallel node arrays must have equal length)"
        )));
    }
    Ok(())
}

/// Quantize a value to the `f32` precision libxgboost uses for DMatrix
/// features and JSON-stored thresholds/leaf values.
fn quantize_f32(x: f64) -> f64 {
    (x as f32) as f64
}

fn parse_tree(value: &Value, index: usize, num_features: usize, class_id: usize) -> Result<Tree> {
    let ctx = format!("learner.gradient_booster.model.trees[{index}]");
    if !value.is_object() {
        return Err(Error::InvalidModel(format!("`{ctx}` must be an object")));
    }

    let left_children = parse_i32_array(
        require_field(value, "left_children", &ctx)?,
        &join_path(&ctx, "left_children"),
    )?;
    let right_children = parse_i32_array(
        require_field(value, "right_children", &ctx)?,
        &join_path(&ctx, "right_children"),
    )?;
    let default_left_raw = parse_i32_array(
        require_field(value, "default_left", &ctx)?,
        &join_path(&ctx, "default_left"),
    )?;
    let split_indices_raw = parse_i64_array(
        require_field(value, "split_indices", &ctx)?,
        &join_path(&ctx, "split_indices"),
    )?;
    let split_conditions_raw = parse_f64_array(
        require_field(value, "split_conditions", &ctx)?,
        &join_path(&ctx, "split_conditions"),
    )?;

    let num_nodes = left_children.len();
    if num_nodes == 0 {
        return Err(Error::InvalidModel(format!("`{ctx}` has no nodes")));
    }
    check_len("right_children", right_children.len(), num_nodes, &ctx)?;
    check_len("default_left", default_left_raw.len(), num_nodes, &ctx)?;
    check_len("split_indices", split_indices_raw.len(), num_nodes, &ctx)?;
    check_len(
        "split_conditions",
        split_conditions_raw.len(),
        num_nodes,
        &ctx,
    )?;

    // split_type: 0 = numerical threshold, 1 = categorical set membership.
    let split_type = match value.as_object().and_then(|o| o.get("split_type")) {
        None | Some(Value::Null) => vec![0i32; num_nodes],
        Some(raw) => {
            let arr = parse_i32_array(raw, &join_path(&ctx, "split_type"))?;
            check_len("split_type", arr.len(), num_nodes, &ctx)?;
            arr
        }
    };
    for (i, &ty) in split_type.iter().enumerate() {
        if ty != 0 && ty != 1 {
            return Err(Error::InvalidModel(format!(
                "`{ctx}.split_type[{i}]` = {ty} is unsupported (only 0 = numerical and 1 = categorical splits are supported)"
            )));
        }
    }

    // Categorical split metadata: the four arrays are present-or-absent
    // together (absent is legal only when no categorical split node exists).
    let cat_nodes_raw = parse_optional_array(value, "categories_nodes", &ctx, parse_i32_array)?;
    let cat_segments_raw =
        parse_optional_array(value, "categories_segments", &ctx, parse_i64_array)?;
    let cat_sizes_raw = parse_optional_array(value, "categories_sizes", &ctx, parse_i64_array)?;
    let cat_codes_raw = parse_optional_array(value, "categories", &ctx, parse_i64_array)?;

    let present_flags = [
        cat_nodes_raw.is_some(),
        cat_segments_raw.is_some(),
        cat_sizes_raw.is_some(),
        cat_codes_raw.is_some(),
    ];
    if present_flags.iter().any(|&p| p) && !present_flags.iter().all(|&p| p) {
        return Err(Error::InvalidModel(format!(
            "`{ctx}` categorical category arrays (categories_nodes, categories_segments, categories_sizes, categories) must be present or absent together"
        )));
    }
    let has_categorical_split = split_type.contains(&1);
    let mut categories: Vec<Option<Vec<i64>>> = vec![None; num_nodes];
    match (
        cat_nodes_raw,
        cat_segments_raw,
        cat_sizes_raw,
        cat_codes_raw,
    ) {
        (None, None, None, None) => {
            if has_categorical_split {
                return Err(Error::InvalidModel(format!(
                    "`{ctx}` has a categorical split node (split_type = 1) but is missing categorical category arrays (categories_nodes, categories_segments, categories_sizes, categories)"
                )));
            }
        }
        (Some(cat_nodes), Some(cat_segments), Some(cat_sizes), Some(cat_codes)) => {
            if cat_nodes.len() != cat_segments.len() || cat_nodes.len() != cat_sizes.len() {
                return Err(Error::InvalidModel(format!(
                    "`{ctx}` categorical arrays have mismatched lengths (categories_nodes = {}, categories_segments = {}, categories_sizes = {})",
                    cat_nodes.len(),
                    cat_segments.len(),
                    cat_sizes.len()
                )));
            }
            for (k, &code) in cat_codes.iter().enumerate() {
                if code < 0 {
                    return Err(Error::InvalidModel(format!(
                        "`{ctx}.categories[{k}]` = {code} is negative (categorical codes must be >= 0)"
                    )));
                }
            }
            for k in 0..cat_nodes.len() {
                let raw_node = cat_nodes[k];
                if raw_node < 0 || raw_node as usize >= num_nodes {
                    return Err(Error::InvalidModel(format!(
                        "`{ctx}.categories_nodes[{k}]` = {raw_node} is out of range for a tree with {num_nodes} nodes"
                    )));
                }
                let node = raw_node as usize;
                if split_type[node] == 0 {
                    return Err(Error::InvalidModel(format!(
                        "`{ctx}.categories_nodes[{k}]` = {node} points at a numerical node (split_type = 0); categorical category entries must belong to categorical split nodes"
                    )));
                }
                if categories[node].is_some() {
                    return Err(Error::InvalidModel(format!(
                        "`{ctx}.categories_nodes[{k}]` = {node} is listed more than once"
                    )));
                }
                let segment = cat_segments[k];
                let size = cat_sizes[k];
                let bounds = if segment < 0 || size < 0 {
                    None
                } else {
                    usize::try_from(segment).ok().and_then(|lo| {
                        usize::try_from(size)
                            .ok()
                            .and_then(|len| lo.checked_add(len))
                            .map(|end| (lo, end))
                    })
                };
                let (lo, end) = bounds
                    .filter(|&(_, end)| end <= cat_codes.len())
                    .ok_or_else(|| {
                        Error::InvalidModel(format!(
                            "`{ctx}` categorical entry {k} is out of bounds (segment = {segment}, size = {size}, categories length = {})",
                            cat_codes.len()
                        ))
                    })?;
                categories[node] = Some(cat_codes[lo..end].to_vec());
            }
            for (i, &ty) in split_type.iter().enumerate() {
                if ty == 1 && categories[i].is_none() {
                    return Err(Error::InvalidModel(format!(
                        "`{ctx}` categorical split node {i} (split_type = 1) has no entry in categories_nodes"
                    )));
                }
            }
        }
        _ => {
            return Err(Error::InvalidModel(format!(
                "`{ctx}` categorical category arrays (categories_nodes, categories_segments, categories_sizes, categories) must be present or absent together"
            )));
        }
    }

    // tree_param is optional; validate the fields whose values we rely on.
    if let Some(tree_param) = value
        .as_object()
        .and_then(|o| o.get("tree_param"))
        .filter(|v| !v.is_null())
    {
        let tp_path = join_path(&ctx, "tree_param");
        if !tree_param.is_object() {
            return Err(Error::InvalidModel(format!(
                "`{tp_path}` must be an object"
            )));
        }
        if let Some(declared_nodes) = tree_param
            .as_object()
            .and_then(|o| o.get("num_nodes"))
            .filter(|v| !v.is_null())
        {
            let declared = parse_param_usize(declared_nodes, &join_path(&tp_path, "num_nodes"))?;
            if declared != num_nodes {
                return Err(Error::InvalidModel(format!(
                    "`{tp_path}.num_nodes` = {declared} does not match actual node count {num_nodes}"
                )));
            }
        }
        if let Some(slv) = tree_param
            .as_object()
            .and_then(|o| o.get("size_leaf_vector"))
            .filter(|v| !v.is_null())
        {
            let supported = match slv {
                Value::String(s) => s == "0" || s == "1",
                Value::Number(n) => n.as_u64().map(|u| u <= 1).unwrap_or(false),
                _ => false,
            };
            if !supported {
                return Err(Error::InvalidModel(format!(
                    "unsupported `{tp_path}.size_leaf_vector` value {slv}: vector leaves are not supported in v0.1"
                )));
            }
        }
    }

    // Feature indices must reference an existing feature.
    let mut split_indices = Vec::with_capacity(num_nodes);
    for (i, &feature) in split_indices_raw.iter().enumerate() {
        if feature < 0 {
            return Err(Error::InvalidModel(format!(
                "`{ctx}.split_indices[{i}]` = {feature} is negative"
            )));
        }
        let feature = feature as usize;
        if feature >= num_features {
            return Err(Error::InvalidModel(format!(
                "`{ctx}.split_indices[{i}]` = {feature} is out of range for num_feature = {num_features}"
            )));
        }
        split_indices.push(feature);
    }

    // Child references: both -1 (leaf) or two in-range child ids.
    for i in 0..num_nodes {
        let left = left_children[i];
        let right = right_children[i];
        if left == -1 && right == -1 {
            continue;
        }
        if left < -1 || right < -1 {
            return Err(Error::InvalidModel(format!(
                "`{ctx}` node {i} has invalid child id (left = {left}, right = {right})"
            )));
        }
        if left == -1 || right == -1 {
            return Err(Error::InvalidModel(format!(
                "`{ctx}` node {i} has only one child (left = {left}, right = {right})"
            )));
        }
        if left as usize >= num_nodes || right as usize >= num_nodes {
            return Err(Error::InvalidModel(format!(
                "`{ctx}` node {i} child id out of range (left = {left}, right = {right}, num_nodes = {num_nodes})"
            )));
        }
    }

    // Reachability/cycle check from the root so evaluation always terminates.
    let mut visited = vec![false; num_nodes];
    visited[0] = true;
    let mut stack = vec![0usize];
    while let Some(node) = stack.pop() {
        let left = left_children[node];
        let right = right_children[node];
        if left == -1 && right == -1 {
            continue;
        }
        for child in [left as usize, right as usize] {
            if visited[child] {
                return Err(Error::InvalidModel(format!(
                    "`{ctx}` has a cycle or shared child at node {node} -> {child}"
                )));
            }
            visited[child] = true;
            stack.push(child);
        }
    }

    let default_left = default_left_raw.into_iter().map(|v| v != 0).collect();
    let split_conditions = split_conditions_raw.into_iter().map(quantize_f32).collect();
    let split_types: Vec<u8> = split_type.into_iter().map(|ty| ty as u8).collect();

    Ok(Tree::new(
        left_children,
        right_children,
        default_left,
        split_types,
        split_indices,
        split_conditions,
        categories,
        class_id,
    ))
}
