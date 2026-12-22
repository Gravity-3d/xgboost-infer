//! XGBoost JSON model representation and parser.
//!
//! Parses the JSON produced by XGBoost's `save_model` (`gbtree` booster) and
//! validates it eagerly so that prediction cannot fail on malformed model
//! data. Unknown JSON fields are tolerated because the dump format evolves
//! across XGBoost versions.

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
    pub(crate) feature_names: Vec<String>,
    pub(crate) trees: Vec<Tree>,
}

impl Model {
    /// Parse a model from an XGBoost `save_model` JSON dump string.
    ///
    /// Only the `gbtree` gradient booster is supported. Returns
    /// [`Error::InvalidModel`] for malformed JSON, missing or ill-typed
    /// required fields, unsupported boosters/objectives/categorical splits,
    /// inconsistent node arrays or out-of-range tree references.
    pub fn from_json(s: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(s)
            .map_err(|e| Error::InvalidModel(format!("malformed JSON: {e}")))?;

        let learner = require_field(&root, "learner", "")?;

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

        // learner.gradient_booster
        let booster = require_field(learner, "gradient_booster", "learner")?;
        let booster_name = require_str(booster, "name", "learner.gradient_booster")?;
        if booster_name != "gbtree" {
            return Err(Error::InvalidModel(
                "only gbtree is supported in v0.1".to_string(),
            ));
        }
        let booster_model = require_field(booster, "model", "learner.gradient_booster")?;
        let model_path = "learner.gradient_booster.model";
        let trees_val = require_field(booster_model, "trees", model_path)?;
        let tree_vals = trees_val.as_array().ok_or_else(|| {
            Error::InvalidModel(format!(
                "field `{}` must be an array",
                join_path(model_path, "trees")
            ))
        })?;

        // tree_info is optional in old dumps; default every tree to class 0.
        let tree_info = parse_tree_info(booster_model, tree_vals.len(), model_path)?;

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
            feature_names,
            trees,
        })
    }

    /// Load a model from an XGBoost JSON file on disk.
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

    // split_type: 0 = numerical; 1 = categorical (unsupported in v0.1).
    let split_type = match value.as_object().and_then(|o| o.get("split_type")) {
        None | Some(Value::Null) => vec![0i32; num_nodes],
        Some(raw) => {
            let arr = parse_i32_array(raw, &join_path(&ctx, "split_type"))?;
            check_len("split_type", arr.len(), num_nodes, &ctx)?;
            arr
        }
    };
    if split_type.iter().any(|&ty| ty != 0) {
        return Err(Error::InvalidModel(
            "categorical splits are not supported in v0.1".to_string(),
        ));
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

    Ok(Tree::new(
        left_children,
        right_children,
        default_left,
        split_indices,
        split_conditions,
        class_id,
    ))
}
