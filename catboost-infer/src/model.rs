//! CatBoost JSON model representation and parser.
//!
//! The parser uses `serde_json` and validates the complete inference-relevant
//! structure up front so that evaluation cannot panic. Only oblivious-tree
//! numeric models from CatBoost `save_model(path, format="json")` dumps are
//! accepted.

use std::path::Path;

use serde_json::{Map, Value};

use crate::{Error, Result};

/// Objective transform applied to raw CatBoost approximations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObjectiveKind {
    Rmse,
    Logloss,
    MultiClass,
}

/// NaN routing for one float feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NanTreatment {
    Is,
    False,
    True,
}

/// Inference data for one float feature.
#[derive(Debug, Clone)]
pub(crate) struct Feature {
    pub(crate) flat_feature_index: usize,
    pub(crate) nan_treatment: NanTreatment,
}

/// One level of an oblivious tree, packed for evaluation.
///
/// The feature index is the resolved flat feature index; NaN routing is
/// folded into `nan_flags` (bit 0 = route NaN to bit 1, i.e. `AsTrue`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LevelSplit {
    pub(crate) feature: u32,
    pub(crate) border: f64,
    pub(crate) nan_flags: u8,
}

impl LevelSplit {
    pub(crate) const NAN_TRUE: u8 = 1;

    #[inline]
    pub(crate) fn nan_routes_true(&self) -> bool {
        self.nan_flags & Self::NAN_TRUE != 0
    }
}

/// One oblivious tree with levels in `splits` order (level 0 first).
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    pub(crate) splits: Vec<LevelSplit>,
    pub(crate) leaf_values: Vec<f64>,
}

/// A parsed CatBoost JSON model.
///
/// Fields are opaque; inspect the model with [`Model::num_features`],
/// [`Model::num_classes`], [`Model::objective`] and [`Model::num_trees`], and
/// evaluate rows with [`crate::Predictor`].
#[derive(Debug, Clone)]
pub struct Model {
    pub(crate) num_features: usize,
    pub(crate) num_classes: usize,
    pub(crate) objective: String,
    pub(crate) objective_kind: ObjectiveKind,
    pub(crate) trees: Vec<Tree>,
    pub(crate) scale: f64,
    pub(crate) bias: Vec<f64>,
}

impl Model {
    /// Parse a model from a CatBoost JSON dump string.
    ///
    /// Returns [`Error::InvalidModel`] for non-JSON input, unsupported model
    /// features (categorical features, one-hot/CTR splits, non-symmetric
    /// `trees`, objectives other than `RMSE`/`Logloss`/`MultiClass`), and
    /// semantic validation failures.
    // The inherent API is frozen by the public parity contract.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(s)
            .map_err(|e| invalid_model(format!("input is not valid JSON: {e}")))?;
        let object = root
            .as_object()
            .ok_or_else(|| invalid_model("top-level JSON value must be an object"))?;

        if !object.contains_key("oblivious_trees") {
            if object.contains_key("trees") {
                return Err(invalid_model(
                    "model uses non-symmetric `trees` (unsupported growth policy such as Depthwise); only `oblivious_trees` are supported",
                ));
            }
            return Err(invalid_model(
                "missing required top-level key `oblivious_trees`",
            ));
        }

        let features_info = required_object(object, "features_info", "top-level model")?;
        if features_info.contains_key("categorical_features") {
            return Err(invalid_model(
                "model uses categorical features (`features_info.categorical_features`), which are not supported",
            ));
        }
        let float_features_val = features_info.get("float_features").ok_or_else(|| {
            invalid_model("missing required array `features_info.float_features`")
        })?;
        let float_features = float_features_val
            .as_array()
            .ok_or_else(|| invalid_model("`features_info.float_features` must be an array"))?;
        if float_features.is_empty() {
            return Err(invalid_model(
                "`features_info.float_features` must not be empty",
            ));
        }
        let features = parse_features(float_features)?;
        // In a numeric-only model the flat feature indices are a permutation of
        // 0..float_features.len(); num_features is max(flat) + 1.
        let max_flat = features
            .iter()
            .map(|feature| feature.flat_feature_index)
            .max()
            .unwrap_or(0);
        let num_features = max_flat
            .checked_add(1)
            .ok_or_else(|| invalid_model("flat_feature_index is too large"))?;

        let model_info = required_object(object, "model_info", "top-level model")?;
        let params = required_object(model_info, "params", "model_info")?;
        let loss_function = required_object(params, "loss_function", "model_info.params")?;
        let loss_type = loss_function
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                invalid_model("missing required string `model_info.params.loss_function.type`")
            })?;
        let (objective_kind, objective) = match loss_type {
            "RMSE" => (ObjectiveKind::Rmse, "RMSE"),
            "Logloss" => (ObjectiveKind::Logloss, "Logloss"),
            "MultiClass" => (ObjectiveKind::MultiClass, "MultiClass"),
            other => {
                return Err(invalid_model(format!(
                "unsupported loss_function.type `{other}` (supported: RMSE, Logloss, MultiClass)"
            )))
            }
        };

        let num_classes = match objective_kind {
            ObjectiveKind::Rmse => 1,
            ObjectiveKind::Logloss => {
                let names = class_names(model_info, "Logloss")?;
                if names.len() != 2 {
                    return Err(invalid_model(format!(
                        "Logloss requires class_params.class_names with exactly 2 entries, found {}",
                        names.len()
                    )));
                }
                1
            }
            ObjectiveKind::MultiClass => {
                let names = class_names(model_info, "MultiClass")?;
                if names.len() < 2 {
                    return Err(invalid_model(format!(
                        "MultiClass requires class_params.class_names with at least 2 entries, found {}",
                        names.len()
                    )));
                }
                names.len()
            }
        };

        let (scale, bias) = parse_scale_and_bias(object, num_classes)?;

        let raw_trees = object
            .get("oblivious_trees")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid_model("`oblivious_trees` must be an array"))?;
        if raw_trees.is_empty() {
            return Err(invalid_model(
                "model contains no trees (`oblivious_trees` is empty)",
            ));
        }
        let mut trees = Vec::with_capacity(raw_trees.len());
        for (tree_index, raw_tree) in raw_trees.iter().enumerate() {
            trees.push(parse_tree(raw_tree, tree_index, &features, num_classes)?);
        }

        Ok(Model {
            num_features,
            num_classes,
            objective: objective.to_string(),
            objective_kind,
            trees,
            scale,
            bias,
        })
    }

    /// Alias for [`Model::from_str`] (XGBoost-sibling naming).
    pub fn from_json(s: &str) -> Result<Self> {
        Self::from_str(s)
    }

    /// Load a model from a CatBoost JSON file on disk.
    ///
    /// Returns [`Error::Io`] if the file cannot be read and
    /// [`Error::InvalidModel`] if its contents are not a valid model.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())?;
        Self::from_str(&text)
    }

    /// Number of input features the model expects (`max flat_feature_index + 1`).
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Number of output classes: `1` for `RMSE`/`Logloss`, the number of
    /// `class_names` for `MultiClass`.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Objective name: `RMSE`, `Logloss`, or `MultiClass`.
    pub fn objective(&self) -> &str {
        &self.objective
    }

    /// Number of oblivious trees in the model.
    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }
}

fn invalid_model(message: impl Into<String>) -> Error {
    Error::InvalidModel(message.into())
}

fn required_object<'a>(
    parent: &'a Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<&'a Map<String, Value>> {
    parent
        .get(key)
        .ok_or_else(|| invalid_model(format!("{context}: missing required object `{key}`")))?
        .as_object()
        .ok_or_else(|| invalid_model(format!("{context}.{key} must be an object")))
}

fn class_names<'a>(model_info: &'a Map<String, Value>, objective: &str) -> Result<&'a [Value]> {
    let class_params = model_info
        .get("class_params")
        .ok_or_else(|| {
            invalid_model(format!(
                "{objective} model is missing `model_info.class_params`"
            ))
        })?
        .as_object()
        .ok_or_else(|| invalid_model("`model_info.class_params` must be an object"))?;
    class_params
        .get("class_names")
        .ok_or_else(|| invalid_model("`model_info.class_params.class_names` is missing"))?
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid_model("`model_info.class_params.class_names` must be an array"))
}

fn value_as_f64(value: &Value, context: &str) -> Result<f64> {
    value
        .as_f64()
        .ok_or_else(|| invalid_model(format!("{context} must be a number")))
}

fn value_as_usize(value: &Value, context: &str) -> Result<usize> {
    if let Some(raw) = value.as_u64() {
        return usize::try_from(raw).map_err(|_| {
            invalid_model(format!("{context} = {raw} is too large for this platform"))
        });
    }
    if let Some(raw) = value.as_i64() {
        return Err(invalid_model(format!(
            "{context} must be a non-negative integer (got {raw})"
        )));
    }
    if let Some(raw) = value.as_f64() {
        if raw.is_finite() && raw >= 0.0 && raw.fract() == 0.0 && raw <= usize::MAX as f64 {
            return Ok(raw as usize);
        }
    }
    Err(invalid_model(format!(
        "{context} must be a non-negative integer"
    )))
}

fn required_usize(object: &Map<String, Value>, key: &str, context: &str) -> Result<usize> {
    let value = object
        .get(key)
        .ok_or_else(|| invalid_model(format!("{context} is missing required field `{key}`")))?;
    value_as_usize(value, &format!("{context}.{key}"))
}

fn validate_border(value: f64, context: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(invalid_model(format!(
            "{context} must be finite (got {value})"
        )));
    }
    if (value as f32) as f64 != value {
        return Err(invalid_model(format!(
            "{context} = {value} is not representable as f32"
        )));
    }
    Ok(())
}

fn parse_features(float_features: &[Value]) -> Result<Vec<Feature>> {
    let mut features = Vec::with_capacity(float_features.len());
    let mut seen_flat = vec![false; float_features.len()];
    for (position, raw_feature) in float_features.iter().enumerate() {
        let ctx = format!("features_info.float_features[{position}]");
        let object = raw_feature
            .as_object()
            .ok_or_else(|| invalid_model(format!("{ctx} must be an object")))?;
        let feature_index = required_usize(object, "feature_index", &ctx)?;
        if feature_index != position {
            return Err(invalid_model(format!(
                "{ctx}.feature_index = {feature_index} is inconsistent with array position {position}"
            )));
        }
        let flat_feature_index = required_usize(object, "flat_feature_index", &ctx)?;
        if flat_feature_index >= float_features.len() {
            return Err(invalid_model(format!(
                "{ctx}.flat_feature_index = {flat_feature_index} is out of range for {} float features",
                float_features.len()
            )));
        }
        if seen_flat[flat_feature_index] {
            return Err(invalid_model(format!(
                "{ctx}.flat_feature_index = {flat_feature_index} is a duplicate"
            )));
        }
        if flat_feature_index != feature_index {
            return Err(invalid_model(format!(
                "{ctx}.flat_feature_index = {flat_feature_index} is inconsistent with feature_index {feature_index} for a numeric-only model"
            )));
        }
        seen_flat[flat_feature_index] = true;

        let borders = object
            .get("borders")
            .ok_or_else(|| invalid_model(format!("{ctx} is missing required array `borders`")))?
            .as_array()
            .ok_or_else(|| invalid_model(format!("{ctx}.borders must be an array")))?;
        for (border_index, border) in borders.iter().enumerate() {
            let border_ctx = format!("{ctx}.borders[{border_index}]");
            let value = value_as_f64(border, &border_ctx)?;
            validate_border(value, &border_ctx)?;
        }

        let nan_treatment = match object.get("nan_value_treatment") {
            None => NanTreatment::Is,
            Some(Value::String(raw)) => match raw.as_str() {
                "AsIs" => NanTreatment::Is,
                "AsFalse" => NanTreatment::False,
                "AsTrue" => NanTreatment::True,
                other => {
                    return Err(invalid_model(format!(
                        "{ctx}.nan_value_treatment `{other}` is unsupported (supported: AsIs, AsFalse, AsTrue)"
                    )))
                }
            },
            Some(_) => {
                return Err(invalid_model(format!(
                    "{ctx}.nan_value_treatment must be a string"
                )))
            }
        };

        features.push(Feature {
            flat_feature_index,
            nan_treatment,
        });
    }
    Ok(features)
}

fn parse_scale_and_bias(
    object: &Map<String, Value>,
    num_classes: usize,
) -> Result<(f64, Vec<f64>)> {
    let raw = match object.get("scale_and_bias") {
        Some(value) => value,
        None => return Ok((1.0, vec![0.0; num_classes])),
    };
    let pair = raw.as_array().ok_or_else(|| {
        invalid_model("`scale_and_bias` must be a two-element array [scale, [bias...]]")
    })?;
    if pair.len() != 2 {
        return Err(invalid_model(format!(
            "`scale_and_bias` must have 2 elements, found {}",
            pair.len()
        )));
    }
    let scale = value_as_f64(&pair[0], "scale_and_bias[0]")?;
    if !scale.is_finite() {
        return Err(invalid_model("`scale_and_bias[0]` (scale) must be finite"));
    }
    let raw_bias = pair[1]
        .as_array()
        .ok_or_else(|| invalid_model("`scale_and_bias[1]` must be an array of biases"))?;
    let mut bias = Vec::with_capacity(raw_bias.len());
    for (index, value) in raw_bias.iter().enumerate() {
        let bias_ctx = format!("scale_and_bias[1][{index}]");
        let parsed = value_as_f64(value, &bias_ctx)?;
        if !parsed.is_finite() {
            return Err(invalid_model(format!("`{bias_ctx}` must be finite")));
        }
        bias.push(parsed);
    }
    Ok((scale, bias))
}

fn checked_leaf_count(depth: usize, dim: usize) -> Option<usize> {
    let leaves = 1usize.checked_shl(u32::try_from(depth).ok()?)?;
    leaves.checked_mul(dim)
}

fn parse_tree(
    raw_tree: &Value,
    tree_index: usize,
    features: &[Feature],
    num_classes: usize,
) -> Result<Tree> {
    let ctx = format!("oblivious_trees[{tree_index}]");
    let object = raw_tree
        .as_object()
        .ok_or_else(|| invalid_model(format!("{ctx} must be an object")))?;
    let raw_splits = object
        .get("splits")
        .ok_or_else(|| invalid_model(format!("{ctx} is missing required array `splits`")))?
        .as_array()
        .ok_or_else(|| invalid_model(format!("{ctx}.splits must be an array")))?;
    let depth = raw_splits.len();
    if depth > 63 {
        return Err(invalid_model(format!(
            "{ctx}: depth {depth} overflows the supported 63-level leaf index arithmetic"
        )));
    }
    let mut splits = Vec::with_capacity(depth);
    for (level, raw_split) in raw_splits.iter().enumerate() {
        let sctx = format!("{ctx}.splits[{level}]");
        let split = raw_split
            .as_object()
            .ok_or_else(|| invalid_model(format!("{sctx} must be an object")))?;
        let split_type = split
            .get("split_type")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                invalid_model(format!("{sctx} is missing required string `split_type`"))
            })?;
        if split_type != "FloatFeature" {
            return Err(invalid_model(format!(
                "{sctx} has unsupported split_type `{split_type}` (only FloatFeature splits are supported; OneHotFeature/CTR splits are deferred)"
            )));
        }
        let feature = required_usize(split, "float_feature_index", &sctx)?;
        if feature >= features.len() {
            return Err(invalid_model(format!(
                "{sctx}.float_feature_index = {feature} is out of range for {} float features",
                features.len()
            )));
        }
        let border_ctx = format!("{sctx}.border");
        let border = value_as_f64(
            split.get("border").ok_or_else(|| {
                invalid_model(format!("{sctx} is missing required number `border`"))
            })?,
            &border_ctx,
        )?;
        validate_border(border, &border_ctx)?;
        let feature_info = &features[feature];
        let flat = u32::try_from(feature_info.flat_feature_index).map_err(|_| {
            invalid_model(format!(
                "{sctx}.float_feature_index = {feature} resolves to a flat feature index that exceeds u32"
            ))
        })?;
        let nan_flags = match feature_info.nan_treatment {
            NanTreatment::True => LevelSplit::NAN_TRUE,
            NanTreatment::Is | NanTreatment::False => 0,
        };
        splits.push(LevelSplit {
            feature: flat,
            border,
            nan_flags,
        });
    }

    let raw_leaves = object
        .get("leaf_values")
        .ok_or_else(|| invalid_model(format!("{ctx} is missing required array `leaf_values`")))?
        .as_array()
        .ok_or_else(|| invalid_model(format!("{ctx}.leaf_values must be an array")))?;
    let expected = checked_leaf_count(depth, num_classes).ok_or_else(|| {
        invalid_model(format!(
            "{ctx}: depth {depth} with {num_classes} outputs overflows leaf_values length"
        ))
    })?;
    let actual = raw_leaves.len();
    if actual != expected {
        return Err(invalid_model(format!(
            "{ctx}.leaf_values has length {actual}, expected {expected} (2^{depth} leaves * {num_classes} outputs)"
        )));
    }
    let mut leaf_values = Vec::with_capacity(expected);
    for (index, value) in raw_leaves.iter().enumerate() {
        let leaf_ctx = format!("{ctx}.leaf_values[{index}]");
        let parsed = value_as_f64(value, &leaf_ctx)?;
        if !parsed.is_finite() {
            return Err(invalid_model(format!(
                "{leaf_ctx} must be finite (got {parsed})"
            )));
        }
        leaf_values.push(parsed);
    }
    Ok(Tree {
        splits,
        leaf_values,
    })
}
