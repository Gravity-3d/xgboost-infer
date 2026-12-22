//! sklearn-infer/1 JSON model representation and parser.
//!
//! The parser uses `serde_json` (with the `float_roundtrip` feature so f64
//! thresholds round-trip exactly) and validates the complete
//! inference-relevant structure up front so that evaluation cannot panic.
//! Structural guarantees the exporter enforces (section 2 of `schema.md`) are
//! re-checked here and reported as [`Error::InvalidModel`].

use std::fmt;
use std::path::Path;

use serde_json::{Map, Value};

use crate::{Error, Result};

/// Schema format string accepted by this crate.
pub(crate) const SCHEMA_FORMAT: &str = "sklearn-infer/1";

/// The estimator family a model was exported from (schema section 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `sklearn.tree.DecisionTreeClassifier` / `DecisionTreeRegressor`.
    DecisionTree,
    /// `sklearn.ensemble.RandomForestClassifier` / `RandomForestRegressor`.
    RandomForest,
    /// `sklearn.ensemble.ExtraTreesClassifier` / `ExtraTreesRegressor`.
    ExtraTrees,
    /// `sklearn.ensemble.GradientBoostingClassifier`.
    GradientBoostingClassifier,
    /// `sklearn.ensemble.GradientBoostingRegressor`.
    GradientBoostingRegressor,
    /// `sklearn.ensemble.AdaBoostClassifier` (SAMME).
    AdaBoostClassifier,
    /// `sklearn.ensemble.AdaBoostRegressor`.
    AdaBoostRegressor,
    /// `sklearn.ensemble.IsolationForest`.
    IsolationForest,
}

impl Kind {
    /// Schema string for this kind (`"decision_tree"`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::DecisionTree => "decision_tree",
            Kind::RandomForest => "random_forest",
            Kind::ExtraTrees => "extra_trees",
            Kind::GradientBoostingClassifier => "gradient_boosting_classifier",
            Kind::GradientBoostingRegressor => "gradient_boosting_regressor",
            Kind::AdaBoostClassifier => "adaboost_classifier",
            Kind::AdaBoostRegressor => "adaboost_regressor",
            Kind::IsolationForest => "isolation_forest",
        }
    }

    /// Whether NaN input is accepted (schema 4.3): DT / RF / ET / IsoForest.
    pub(crate) fn accepts_nan(self) -> bool {
        matches!(
            self,
            Kind::DecisionTree | Kind::RandomForest | Kind::ExtraTrees | Kind::IsolationForest
        )
    }

    /// Whether +/-inf input is accepted (schema 4.3): isolation_forest only.
    pub(crate) fn accepts_inf(self) -> bool {
        matches!(self, Kind::IsolationForest)
    }
}

/// Supervised task of a model. An isolation forest has no supervised task and
/// reports `None` from [`Model::task`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// Classification model (predict returns a class label).
    Classification,
    /// Regression model (predict returns a real value).
    Regression,
}

impl Task {
    /// Schema string for this task (`"classification"` / `"regression"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Task::Classification => "classification",
            Task::Regression => "regression",
        }
    }
}

/// A class label, preserved exactly as it appeared in the export JSON
/// (JSON numbers and strings are kept distinct).
#[derive(Debug, Clone, PartialEq)]
pub enum ClassLabel {
    /// Numeric class label (exact `serde_json::Number` representation).
    Number(serde_json::Number),
    /// String class label.
    String(String),
}

impl ClassLabel {
    /// The numeric value of the label, or `None` for string labels.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ClassLabel::Number(number) => number.as_f64().filter(|value| value.is_finite()),
            ClassLabel::String(_) => None,
        }
    }

    /// The string value of the label, or `None` for numeric labels.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            ClassLabel::String(value) => Some(value),
            ClassLabel::Number(_) => None,
        }
    }

    /// Whether this label is a JSON string.
    pub fn is_string(&self) -> bool {
        matches!(self, ClassLabel::String(_))
    }
}

impl fmt::Display for ClassLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClassLabel::Number(number) => write!(f, "{number}"),
            ClassLabel::String(value) => write!(f, "{value}"),
        }
    }
}

/// A packed tree node. sklearn thresholds stay unquantized `f64` (never
/// f32-rounded); per-node leaf value rows and isolation depth terms live in
/// side tables so the routing array stays compact (24 bytes per node).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct PackedNode {
    /// Unquantized f64 threshold at internal nodes (ignored at leaves).
    pub(crate) condition: f64,
    /// Left child index; `-1` marks no child.
    pub(crate) left: i32,
    /// Right child index; `-1` marks no child.
    pub(crate) right: i32,
    /// Split feature index (global, after `estimator_features` remapping).
    pub(crate) split_index: u32,
    /// Bit 0: `missing_go_to_left`.
    pub(crate) flags: u8,
}

const MISSING_LEFT_FLAG: u8 = 1;

impl PackedNode {
    #[inline]
    pub(crate) const fn missing_go_left(&self) -> bool {
        self.flags & MISSING_LEFT_FLAG != 0
    }

    #[inline]
    pub(crate) const fn is_leaf(&self) -> bool {
        self.left == -1 && self.right == -1
    }
}

/// A parsed TREE object (schema section 3).
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    /// Packed routing nodes; nodes keep sklearn's internal preorder.
    pub(crate) nodes: Vec<PackedNode>,
    /// Row-major `n_nodes * value_dim` value table (`values` in the schema).
    pub(crate) values: Vec<f64>,
    /// Number of columns in `values` (row length in the schema).
    pub(crate) value_dim: usize,
    /// isolation_forest trees only: per-node `iso_depth_term`.
    pub(crate) iso_depth_term: Option<Vec<f64>>,
}

/// Loss of a `gradient_boosting_classifier` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GbcLoss {
    LogLoss,
    Exponential,
}

impl GbcLoss {
    fn as_str(self) -> &'static str {
        match self {
            GbcLoss::LogLoss => "log_loss",
            GbcLoss::Exponential => "exponential",
        }
    }
}

/// Loss of a `gradient_boosting_regressor` model (all four share one raw
/// identity predict path, schema 4.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GbrLoss {
    Squared,
    Absolute,
    Huber,
    Quantile,
}

impl GbrLoss {
    fn as_str(self) -> &'static str {
        match self {
            GbrLoss::Squared => "squared_error",
            GbrLoss::Absolute => "absolute_error",
            GbrLoss::Huber => "huber",
            GbrLoss::Quantile => "quantile",
        }
    }
}

/// Kind-specific payload (schema section 2).
#[derive(Debug, Clone)]
pub(crate) enum Payload {
    AdaBoostClassifier {
        weights: Vec<f64>,
        trees: Vec<Tree>,
    },
    AdaBoostRegressor {
        weights: Vec<f64>,
        trees: Vec<Tree>,
    },
    DecisionTree {
        tree: Tree,
    },
    Forest {
        trees: Vec<Tree>,
    },
    GradientBoostingClassifier {
        loss: GbcLoss,
        learning_rate: f64,
        init_raw: Vec<f64>,
        /// Stage-major: `stages[s]` has 1 tree (binary) or K trees (multiclass).
        stages: Vec<Vec<Tree>>,
    },
    GradientBoostingRegressor {
        loss: GbrLoss,
        learning_rate: f64,
        init_constant: f64,
        trees: Vec<Tree>,
    },
    IsolationForest {
        trees: Vec<Tree>,
        denominator: f64,
        offset: f64,
    },
}

/// A parsed sklearn-infer/1 model.
///
/// Fields are opaque; inspect the model with [`Model::kind`],
/// [`Model::task`], [`Model::num_features`], [`Model::num_classes`],
/// [`Model::num_trees`], [`Model::classes`] and [`Model::feature_names`], and
/// evaluate rows with [`crate::Predictor`].
#[derive(Debug, Clone)]
pub struct Model {
    pub(crate) kind: Kind,
    pub(crate) task: Option<Task>,
    pub(crate) num_features: usize,
    pub(crate) feature_names: Vec<String>,
    pub(crate) classes: Vec<ClassLabel>,
    pub(crate) payload: Payload,
}

impl Model {
    /// Parse a model from a `sklearn-infer/1` JSON string.
    ///
    /// Returns [`Error::InvalidModel`] for non-JSON input, unsupported
    /// formats/kinds (with guidance on what to export instead), and any
    /// structural validation failure.
    pub fn from_json(s: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(s)
            .map_err(|e| invalid_model(format!("input is not valid JSON: {e}")))?;
        let object = root
            .as_object()
            .ok_or_else(|| invalid_model("top-level JSON value must be an object"))?;

        let format = object
            .get("format")
            .ok_or_else(|| {
                invalid_model(format!(
                    "missing required string field `format` (expected \"{SCHEMA_FORMAT}\")"
                ))
            })?
            .as_str()
            .ok_or_else(|| invalid_model("`format` must be a string"))?;
        if format != SCHEMA_FORMAT {
            return Err(invalid_model(format!(
                "unsupported model format `{format}`; this crate reads format \"{SCHEMA_FORMAT}\""
            )));
        }

        let kind_raw = object
            .get("kind")
            .ok_or_else(|| invalid_model("missing required string field `kind`"))?
            .as_str()
            .ok_or_else(|| invalid_model("`kind` must be a string"))?;
        let kind = parse_kind(kind_raw)?;

        let num_features = required_usize(object, "n_features", "model")?;
        if num_features == 0 {
            return Err(invalid_model("`n_features` must be at least 1"));
        }
        if num_features > u32::MAX as usize {
            return Err(invalid_model(format!(
                "`n_features` = {num_features} exceeds the supported u32 feature index range"
            )));
        }
        let feature_names = parse_feature_names(object, num_features)?;

        let (task, classes, payload) = match kind {
            Kind::AdaBoostClassifier => parse_adaboost_classifier(object, num_features)?,
            Kind::AdaBoostRegressor => parse_adaboost_regressor(object, num_features)?,
            Kind::DecisionTree => parse_decision_tree(object, num_features)?,
            Kind::RandomForest | Kind::ExtraTrees => parse_forest(object, num_features, kind)?,
            Kind::GradientBoostingClassifier => parse_gbc(object, num_features)?,
            Kind::GradientBoostingRegressor => parse_gbr(object, num_features)?,
            Kind::IsolationForest => parse_isolation_forest(object, num_features)?,
        };

        Ok(Model {
            kind,
            task,
            num_features,
            feature_names,
            classes,
            payload,
        })
    }

    /// Load a model from a JSON file on disk.
    ///
    /// Returns [`Error::Io`] if the file cannot be read and
    /// [`Error::InvalidModel`] if its contents are not a valid model.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())?;
        Self::from_json(&text)
    }

    /// Estimator family this model was exported from.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Supervised task, or `None` for isolation forests.
    pub fn task(&self) -> Option<Task> {
        self.task
    }

    /// Whether this model is a classifier.
    pub fn is_classifier(&self) -> bool {
        self.task == Some(Task::Classification)
    }

    /// Whether this model is a regressor.
    pub fn is_regressor(&self) -> bool {
        self.task == Some(Task::Regression)
    }

    /// Number of input features the model expects.
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Number of classes for classifiers, `1` for every other kind.
    pub fn num_classes(&self) -> usize {
        if self.is_classifier() {
            self.classes.len()
        } else {
            1
        }
    }

    /// Number of tree objects in the model (a decision tree counts as 1; for
    /// gradient boosting this is the total across all stages and classes).
    pub fn num_trees(&self) -> usize {
        match &self.payload {
            Payload::AdaBoostClassifier { trees, .. }
            | Payload::AdaBoostRegressor { trees, .. } => trees.len(),
            Payload::DecisionTree { .. } => 1,
            Payload::Forest { trees } => trees.len(),
            Payload::GradientBoostingClassifier { stages, .. } => stages.iter().map(Vec::len).sum(),
            Payload::GradientBoostingRegressor { trees, .. } => trees.len(),
            Payload::IsolationForest { trees, .. } => trees.len(),
        }
    }

    /// Class labels in `classes_` order (empty for regressors and isolation
    /// forests).
    pub fn classes(&self) -> &[ClassLabel] {
        &self.classes
    }

    /// Fitted `feature_names_in_` (empty when the model was fitted without
    /// feature names, i.e. `feature_names` was null).
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }

    /// Loss name of gradient boosting models (`"log_loss"`, `"exponential"`,
    /// `"squared"`, ...), `None` for every other kind.
    pub fn loss(&self) -> Option<&'static str> {
        match &self.payload {
            Payload::GradientBoostingClassifier { loss, .. } => Some(loss.as_str()),
            Payload::GradientBoostingRegressor { loss, .. } => Some(loss.as_str()),
            _ => None,
        }
    }
}

fn invalid_model(message: impl Into<String>) -> Error {
    Error::InvalidModel(message.into())
}

const SUPPORTED_KINDS: &str = "decision_tree, random_forest, extra_trees, gradient_boosting_classifier, gradient_boosting_regressor, adaboost_classifier, adaboost_regressor, isolation_forest";

fn parse_kind(raw: &str) -> Result<Kind> {
    match raw {
        "adaboost_classifier" => Ok(Kind::AdaBoostClassifier),
        "adaboost_regressor" => Ok(Kind::AdaBoostRegressor),
        "decision_tree" => Ok(Kind::DecisionTree),
        "random_forest" => Ok(Kind::RandomForest),
        "extra_trees" => Ok(Kind::ExtraTrees),
        "gradient_boosting_classifier" => Ok(Kind::GradientBoostingClassifier),
        "gradient_boosting_regressor" => Ok(Kind::GradientBoostingRegressor),
        "isolation_forest" => Ok(Kind::IsolationForest),
        other => {
            let lower = other.to_ascii_lowercase();
            let hint = if lower.contains("hist") {
                "HistGradientBoosting* estimators are dense histogram boosters with no per-node export; export a supported kind (e.g. gradient_boosting_classifier, gradient_boosting_regressor, random_forest or decision_tree) instead"
            } else if lower.contains("bagging")
                || lower.contains("stacking")
                || lower.contains("voting")
            {
                "Bagging / Stacking / Voting wrappers are not supported; export the wrapped base estimator directly instead"
            } else {
                "unsupported estimator kind; export one of the supported estimator kinds instead"
            };
            Err(invalid_model(format!(
                "unsupported estimator kind `{other}`: {hint} (supported kinds: {SUPPORTED_KINDS})"
            )))
        }
    }
}

fn required_array<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<&'a Vec<Value>> {
    let value = object
        .get(key)
        .ok_or_else(|| invalid_model(format!("{context} is missing required array `{key}`")))?;
    value
        .as_array()
        .ok_or_else(|| invalid_model(format!("{context}.{key} must be an array")))
}

fn value_as_f64(value: &Value, context: &str) -> Result<f64> {
    value
        .as_f64()
        .ok_or_else(|| invalid_model(format!("{context} must be a number")))
}

fn finite_f64(value: &Value, context: &str) -> Result<f64> {
    let number = value_as_f64(value, context)?;
    if !number.is_finite() {
        return Err(invalid_model(format!(
            "{context} must be finite (got {number})"
        )));
    }
    Ok(number)
}

fn value_as_i64(value: &Value, context: &str) -> Result<i64> {
    match value {
        Value::Number(number) => {
            if let Some(raw) = number.as_i64() {
                return Ok(raw);
            }
            if let Some(raw) = number.as_u64() {
                return i64::try_from(raw).map_err(|_| {
                    invalid_model(format!("{context} = {raw} is too large for this platform"))
                });
            }
            if let Some(raw) = number.as_f64() {
                if raw.is_finite()
                    && raw.fract() == 0.0
                    && raw >= i64::MIN as f64
                    && raw <= i64::MAX as f64
                {
                    return Ok(raw as i64);
                }
            }
            Err(invalid_model(format!(
                "{context} must be an integer (got {number})"
            )))
        }
        _ => Err(invalid_model(format!("{context} must be an integer"))),
    }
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

fn parse_feature_names(object: &Map<String, Value>, num_features: usize) -> Result<Vec<String>> {
    match object.get("feature_names") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            if items.len() != num_features {
                return Err(invalid_model(format!(
                    "`feature_names` has length {} but `n_features` is {num_features}",
                    items.len()
                )));
            }
            let mut names: Vec<String> = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let name = item.as_str().ok_or_else(|| {
                    invalid_model(format!("feature_names[{index}] must be a string"))
                })?;
                if names.iter().any(|existing| existing == name) {
                    return Err(invalid_model(format!(
                        "duplicate feature name `{name}` in `feature_names`"
                    )));
                }
                names.push(name.to_string());
            }
            Ok(names)
        }
        Some(_) => Err(invalid_model(
            "`feature_names` must be an array of strings or null",
        )),
    }
}

fn parse_task(object: &Map<String, Value>) -> Result<Task> {
    let raw = object
        .get("task")
        .ok_or_else(|| {
            invalid_model(
                "missing required string field `task` (\"classification\" or \"regression\")",
            )
        })?
        .as_str()
        .ok_or_else(|| {
            invalid_model("`task` must be a string (\"classification\" or \"regression\")")
        })?;
    match raw {
        "classification" => Ok(Task::Classification),
        "regression" => Ok(Task::Regression),
        other => Err(invalid_model(format!(
            "unsupported `task` `{other}` (expected \"classification\" or \"regression\")"
        ))),
    }
}

fn parse_classes(object: &Map<String, Value>) -> Result<Vec<ClassLabel>> {
    let raw = object
        .get("classes")
        .ok_or_else(|| invalid_model("missing required array `classes` for a classifier"))?;
    let array = raw
        .as_array()
        .ok_or_else(|| invalid_model("`classes` must be an array of class labels"))?;
    if array.len() < 2 {
        return Err(invalid_model(format!(
            "classifier must have at least 2 classes, found {}",
            array.len()
        )));
    }
    let mut labels: Vec<ClassLabel> = Vec::with_capacity(array.len());
    for (index, item) in array.iter().enumerate() {
        let label = match item {
            Value::Number(number) => match number.as_f64() {
                Some(value) if value.is_finite() => ClassLabel::Number(number.clone()),
                _ => {
                    return Err(invalid_model(format!(
                        "classes[{index}] must be a finite number or a string"
                    )))
                }
            },
            Value::String(value) => ClassLabel::String(value.clone()),
            _ => {
                return Err(invalid_model(format!(
                    "classes[{index}] must be a number or a string"
                )))
            }
        };
        if labels.iter().any(|existing| existing == &label) {
            return Err(invalid_model(format!(
                "duplicate class label `{label}` in `classes`"
            )));
        }
        labels.push(label);
    }
    Ok(labels)
}

/// Expected row width of a tree's `values` table.
#[derive(Debug, Clone, Copy)]
enum ValueDim {
    /// Every row must have exactly this length (classification K, regression 1).
    Exact(usize),
    /// Any uniform row length is accepted (isolation_forest values are unused).
    Any,
}

fn parse_decision_tree(
    object: &Map<String, Value>,
    num_features: usize,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let task = parse_task(object)?;
    let (classes, dim) = match task {
        Task::Classification => {
            let classes = parse_classes(object)?;
            let dim = classes.len();
            (classes, dim)
        }
        Task::Regression => (Vec::new(), 1),
    };
    let raw_tree = object
        .get("tree")
        .ok_or_else(|| invalid_model("decision_tree model is missing required object `tree`"))?;
    let tree = parse_tree(
        raw_tree,
        "decision_tree.tree",
        num_features,
        None,
        ValueDim::Exact(dim),
        false,
    )?;
    Ok((Some(task), classes, Payload::DecisionTree { tree }))
}

fn parse_forest(
    object: &Map<String, Value>,
    num_features: usize,
    kind: Kind,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let label = kind.as_str();
    let task = parse_task(object)?;
    let (classes, dim) = match task {
        Task::Classification => {
            let classes = parse_classes(object)?;
            let dim = classes.len();
            (classes, dim)
        }
        Task::Regression => (Vec::new(), 1),
    };
    let raw_trees = required_array(object, "trees", label)?;
    if raw_trees.is_empty() {
        return Err(invalid_model(format!(
            "{label}: `trees` must contain at least one tree"
        )));
    }
    let mut trees = Vec::with_capacity(raw_trees.len());
    for (index, raw_tree) in raw_trees.iter().enumerate() {
        trees.push(parse_tree(
            raw_tree,
            &format!("{label}.trees[{index}]"),
            num_features,
            None,
            ValueDim::Exact(dim),
            false,
        )?);
    }
    Ok((Some(task), classes, Payload::Forest { trees }))
}

fn parse_weights(object: &Map<String, Value>, label: &str) -> Result<Vec<f64>> {
    let raw = required_array(object, "weights", label)?;
    if raw.is_empty() {
        return Err(invalid_model(format!(
            "{label}: `weights` must contain at least one estimator weight"
        )));
    }
    let mut weights = Vec::with_capacity(raw.len());
    for (index, item) in raw.iter().enumerate() {
        let weight = finite_f64(item, &format!("{label}.weights[{index}]"))?;
        if weight <= 0.0 {
            return Err(invalid_model(format!(
                "{label}.weights[{index}] must be a positive estimator weight (got {weight})"
            )));
        }
        weights.push(weight);
    }
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(invalid_model(format!(
            "{label}: the sum of `weights` must be a positive finite number"
        )));
    }
    Ok(weights)
}

fn parse_weighted_trees(
    object: &Map<String, Value>,
    num_features: usize,
    label: &str,
    weights: &[f64],
    value_dim: usize,
) -> Result<Vec<Tree>> {
    let raw_trees = required_array(object, "trees", label)?;
    if raw_trees.len() != weights.len() {
        return Err(invalid_model(format!(
            "{label}: `trees` has length {} but `weights` has length {} (one tree per weight, estimator order)",
            raw_trees.len(),
            weights.len()
        )));
    }
    let mut trees = Vec::with_capacity(raw_trees.len());
    for (index, raw_tree) in raw_trees.iter().enumerate() {
        trees.push(parse_tree(
            raw_tree,
            &format!("{label}.trees[{index}]"),
            num_features,
            None,
            ValueDim::Exact(value_dim),
            false,
        )?);
    }
    Ok(trees)
}

fn parse_adaboost_classifier(
    object: &Map<String, Value>,
    num_features: usize,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let label = Kind::AdaBoostClassifier.as_str();
    let classes = parse_classes(object)?;
    let k = classes.len();
    let weights = parse_weights(object, label)?;
    let trees = parse_weighted_trees(object, num_features, label, &weights, k)?;
    Ok((
        Some(Task::Classification),
        classes,
        Payload::AdaBoostClassifier { weights, trees },
    ))
}

fn parse_adaboost_regressor(
    object: &Map<String, Value>,
    num_features: usize,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let label = Kind::AdaBoostRegressor.as_str();
    let weights = parse_weights(object, label)?;
    let trees = parse_weighted_trees(object, num_features, label, &weights, 1)?;
    Ok((
        Some(Task::Regression),
        Vec::new(),
        Payload::AdaBoostRegressor { weights, trees },
    ))
}

fn parse_gbr(
    object: &Map<String, Value>,
    num_features: usize,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let label = Kind::GradientBoostingRegressor.as_str();
    let loss_raw = object
        .get("loss")
        .ok_or_else(|| invalid_model(format!("{label} is missing required string `loss`")))?
        .as_str()
        .ok_or_else(|| invalid_model(format!("`{label}.loss` must be a string")))?;
    let loss = match loss_raw {
        "squared_error" => GbrLoss::Squared,
        "absolute_error" => GbrLoss::Absolute,
        "huber" => GbrLoss::Huber,
        "quantile" => GbrLoss::Quantile,
        // Legacy aliases accepted defensively; the schema pins the sklearn
        // 1.7.2 loss names above.
        "squared" => GbrLoss::Squared,
        "absolute" => GbrLoss::Absolute,
        other => {
            return Err(invalid_model(format!(
                "unsupported {label} loss `{other}` (supported: \"squared_error\", \"absolute_error\", \"huber\", \"quantile\")"
            )))
        }
    };

    let learning_rate = finite_f64(
        object.get("learning_rate").ok_or_else(|| {
            invalid_model(format!(
                "{label} is missing required number `learning_rate`"
            ))
        })?,
        &format!("{label}.learning_rate"),
    )?;
    let init_constant = finite_f64(
        object.get("init_constant").ok_or_else(|| {
            invalid_model(format!(
                "{label} is missing required number `init_constant`"
            ))
        })?,
        &format!("{label}.init_constant"),
    )?;

    let raw_trees = required_array(object, "trees", label)?;
    if raw_trees.is_empty() {
        return Err(invalid_model(format!(
            "{label}: `trees` must contain at least one tree"
        )));
    }
    let mut trees = Vec::with_capacity(raw_trees.len());
    for (index, raw_tree) in raw_trees.iter().enumerate() {
        trees.push(parse_tree(
            raw_tree,
            &format!("{label}.trees[{index}]"),
            num_features,
            None,
            ValueDim::Exact(1),
            false,
        )?);
    }

    Ok((
        Some(Task::Regression),
        Vec::new(),
        Payload::GradientBoostingRegressor {
            loss,
            learning_rate,
            init_constant,
            trees,
        },
    ))
}

/// Float32 epsilon (2^-23) used to clip prior probabilities before taking
/// logs in `gradient_boosting_classifier` init_raw (schema 4.6).
const INIT_EPS: f64 = 1.1920928955078125e-07;

fn logit(value: f64) -> f64 {
    (value / (1.0 - value)).ln()
}

/// Schema 4.6 `init_raw` from `init_prior`:
/// * log_loss binary: `logit(clip(p1, eps, 1 - eps))` (scalar, length 1);
/// * log_loss multiclass: `ln(clip(p_k)) - mean_k(ln(clip(p_k)))`;
/// * exponential binary: `0.5 * logit(clip(p1, eps, 1 - eps))`.
fn gbc_init_raw(loss: GbcLoss, k: usize, prior: &[f64]) -> Vec<f64> {
    let clipped = |p: f64| p.clamp(INIT_EPS, 1.0 - INIT_EPS);
    match loss {
        GbcLoss::LogLoss if k == 2 => vec![logit(clipped(prior[1]))],
        GbcLoss::Exponential => vec![0.5 * logit(clipped(prior[1]))],
        GbcLoss::LogLoss => {
            let logs: Vec<f64> = prior.iter().map(|&p| clipped(p).ln()).collect();
            let mean = logs.iter().sum::<f64>() / k as f64;
            logs.iter().map(|&value| value - mean).collect()
        }
    }
}

fn parse_gbc(
    object: &Map<String, Value>,
    num_features: usize,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let label = Kind::GradientBoostingClassifier.as_str();
    let classes = parse_classes(object)?;
    let k = classes.len();

    let loss_raw = object
        .get("loss")
        .ok_or_else(|| invalid_model(format!("{label} is missing required string `loss`")))?
        .as_str()
        .ok_or_else(|| invalid_model(format!("`{label}.loss` must be a string")))?;
    let loss = match loss_raw {
        "log_loss" => GbcLoss::LogLoss,
        "exponential" => {
            if k != 2 {
                return Err(invalid_model(format!(
                    "{label}: loss \"exponential\" is only supported for binary classification, found {k} classes (sklearn raises at fit for multiclass exponential loss)"
                )));
            }
            GbcLoss::Exponential
        }
        other => {
            return Err(invalid_model(format!(
                "unsupported {label} loss `{other}` (supported: \"log_loss\", \"exponential\"; HistGradientBoosting* estimators are not supported)"
            )))
        }
    };

    let learning_rate = finite_f64(
        object.get("learning_rate").ok_or_else(|| {
            invalid_model(format!(
                "{label} is missing required number `learning_rate`"
            ))
        })?,
        &format!("{label}.learning_rate"),
    )?;

    let raw_prior = required_array(object, "init_prior", label)?;
    if raw_prior.len() != k {
        return Err(invalid_model(format!(
            "{label}.init_prior has length {}, expected {k} (one prior per class)",
            raw_prior.len()
        )));
    }
    let mut init_prior = Vec::with_capacity(k);
    for (index, item) in raw_prior.iter().enumerate() {
        init_prior.push(finite_f64(item, &format!("{label}.init_prior[{index}]"))?);
    }
    let init_raw = gbc_init_raw(loss, k, &init_prior);

    let raw_stages = required_array(object, "trees", label)?;
    if raw_stages.is_empty() {
        return Err(invalid_model(format!(
            "{label}: `trees` must contain at least one boosting stage"
        )));
    }
    let trees_per_stage = if k == 2 { 1 } else { k };
    let mut stages = Vec::with_capacity(raw_stages.len());
    for (stage_index, raw_stage) in raw_stages.iter().enumerate() {
        let stage = raw_stage.as_array().ok_or_else(|| {
            invalid_model(format!(
                "{label}.trees[{stage_index}] must be an array of trees (stage-major)"
            ))
        })?;
        if stage.len() != trees_per_stage {
            return Err(invalid_model(format!(
                "{label}.trees[{stage_index}] has {} trees, expected {trees_per_stage} (stage-major: binary stages have exactly 1 tree, multiclass stages have one tree per class)",
                stage.len()
            )));
        }
        let mut parsed = Vec::with_capacity(trees_per_stage);
        for (class_index, raw_tree) in stage.iter().enumerate() {
            parsed.push(parse_tree(
                raw_tree,
                &format!("{label}.trees[{stage_index}][{class_index}]"),
                num_features,
                None,
                ValueDim::Exact(1),
                false,
            )?);
        }
        stages.push(parsed);
    }

    Ok((
        Some(Task::Classification),
        classes,
        Payload::GradientBoostingClassifier {
            loss,
            learning_rate,
            init_raw,
            stages,
        },
    ))
}

fn parse_isolation_forest(
    object: &Map<String, Value>,
    num_features: usize,
) -> Result<(Option<Task>, Vec<ClassLabel>, Payload)> {
    let label = Kind::IsolationForest.as_str();
    let raw_trees = required_array(object, "trees", label)?;
    if raw_trees.is_empty() {
        return Err(invalid_model(format!(
            "{label}: `trees` must contain at least one tree"
        )));
    }
    let feature_maps: Option<Vec<Vec<u32>>> = match object.get("estimator_features") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let entries = value.as_array().ok_or_else(|| {
                invalid_model(
                    "`estimator_features` must be an array (one feature-index list per tree) or null",
                )
            })?;
            if entries.len() != raw_trees.len() {
                return Err(invalid_model(format!(
                    "`estimator_features` has length {}, expected n_estimators = {} (one list per tree)",
                    entries.len(),
                    raw_trees.len()
                )));
            }
            let mut maps: Vec<Vec<u32>> = Vec::with_capacity(entries.len());
            for (tree_index, entry) in entries.iter().enumerate() {
                let list = entry.as_array().ok_or_else(|| {
                    invalid_model(format!(
                        "estimator_features[{tree_index}] must be an array of feature indices"
                    ))
                })?;
                if list.is_empty() {
                    return Err(invalid_model(format!(
                        "estimator_features[{tree_index}] must not be empty"
                    )));
                }
                let mut map = Vec::with_capacity(list.len());
                for (position, item) in list.iter().enumerate() {
                    let context = format!("estimator_features[{tree_index}][{position}]");
                    let feature = value_as_usize(item, &context)?;
                    if feature >= num_features {
                        return Err(invalid_model(format!(
                            "{context} = {feature} is out of range for n_features = {num_features}"
                        )));
                    }
                    map.push(u32::try_from(feature).map_err(|_| {
                        invalid_model(format!(
                            "{context} = {feature} exceeds the supported u32 range"
                        ))
                    })?);
                }
                maps.push(map);
            }
            Some(maps)
        }
    };

    let mut trees = Vec::with_capacity(raw_trees.len());
    for (tree_index, raw_tree) in raw_trees.iter().enumerate() {
        let map = feature_maps
            .as_ref()
            .map(|maps| maps[tree_index].as_slice());
        trees.push(parse_tree(
            raw_tree,
            &format!("{label}.trees[{tree_index}]"),
            num_features,
            map,
            ValueDim::Any,
            true,
        )?);
    }

    let denominator = finite_f64(
        object.get("denominator").ok_or_else(|| {
            invalid_model("isolation_forest is missing required number `denominator`")
        })?,
        "denominator",
    )?;
    if denominator <= 0.0 {
        return Err(invalid_model(format!(
            "`denominator` must be positive (got {denominator})"
        )));
    }
    let offset = finite_f64(
        object
            .get("offset")
            .ok_or_else(|| invalid_model("isolation_forest is missing required number `offset`"))?,
        "offset",
    )?;
    Ok((
        None,
        Vec::new(),
        Payload::IsolationForest {
            trees,
            denominator,
            offset,
        },
    ))
}

/// Parse and validate one TREE object (schema section 3).
///
/// `feature_map` is `Some` for isolation_forest trees whose features are
/// subtree-local and remapped through `estimator_features`. `iso_terms`
/// requires the `iso_depth_term` array (isolation_forest trees only).
fn parse_tree(
    raw: &Value,
    ctx: &str,
    num_features: usize,
    feature_map: Option<&[u32]>,
    value_dim: ValueDim,
    iso_terms: bool,
) -> Result<Tree> {
    let object = raw
        .as_object()
        .ok_or_else(|| invalid_model(format!("{ctx} must be an object")))?;

    let raw_left = required_array(object, "left", ctx)?;
    let raw_right = required_array(object, "right", ctx)?;
    let raw_feature = required_array(object, "feature", ctx)?;
    let raw_threshold = required_array(object, "threshold", ctx)?;
    let raw_missing = required_array(object, "missing_go_to_left", ctx)?;

    let n = raw_left.len();
    if n == 0 {
        return Err(invalid_model(format!(
            "{ctx}: tree has no nodes (`left` is empty)"
        )));
    }
    if n > i32::MAX as usize {
        return Err(invalid_model(format!(
            "{ctx}: tree has {n} nodes, which exceeds the supported i32 node index range"
        )));
    }
    for (key, len) in [
        ("right", raw_right.len()),
        ("feature", raw_feature.len()),
        ("threshold", raw_threshold.len()),
        ("missing_go_to_left", raw_missing.len()),
    ] {
        if len != n {
            return Err(invalid_model(format!(
                "{ctx}.{key} has length {len}, expected {n} (one entry per node)"
            )));
        }
    }

    let mut nodes: Vec<PackedNode> = Vec::with_capacity(n);
    for index in 0..n {
        let left = value_as_i64(&raw_left[index], &format!("{ctx}.left[{index}]"))?;
        let right = value_as_i64(&raw_right[index], &format!("{ctx}.right[{index}]"))?;
        let feature = value_as_i64(&raw_feature[index], &format!("{ctx}.feature[{index}]"))?;
        let threshold = finite_f64(&raw_threshold[index], &format!("{ctx}.threshold[{index}]"))?;
        let missing_go_left = raw_missing[index].as_bool().ok_or_else(|| {
            invalid_model(format!(
                "{ctx}.missing_go_to_left[{index}] must be a boolean"
            ))
        })?;
        let flags = if missing_go_left {
            MISSING_LEFT_FLAG
        } else {
            0
        };

        if left == -1 && right == -1 {
            // Leaf: sklearn marks leaves with feature == -2 (TREE_UNDEFINED);
            // the export schema normalizes to -1. Accept either marker.
            if feature != -1 && feature != -2 {
                return Err(invalid_model(format!(
                    "{ctx}: leaf node {index} must have feature -1 (TREE_UNDEFINED), got {feature}"
                )));
            }
            nodes.push(PackedNode {
                condition: threshold,
                left: -1,
                right: -1,
                split_index: 0,
                flags,
            });
        } else if left == -1 || right == -1 {
            return Err(invalid_model(format!(
                "{ctx}: node {index} has only one child (left = {left}, right = {right}); leaves must have left == right == -1"
            )));
        } else {
            let n_i64 = n as i64;
            if left < 0 || left >= n_i64 {
                return Err(invalid_model(format!(
                    "{ctx}: node {index} left child {left} is out of range for {n} nodes"
                )));
            }
            if right < 0 || right >= n_i64 {
                return Err(invalid_model(format!(
                    "{ctx}: node {index} right child {right} is out of range for {n} nodes"
                )));
            }
            if feature < 0 {
                return Err(invalid_model(format!(
                    "{ctx}: internal node {index} has negative split feature {feature}"
                )));
            }
            let local = usize::try_from(feature).map_err(|_| {
                invalid_model(format!(
                    "{ctx}: node {index} split feature {feature} is out of range"
                ))
            })?;
            let global = match feature_map {
                Some(map) => {
                    if local >= map.len() {
                        return Err(invalid_model(format!(
                            "{ctx}: node {index} local split feature {local} is out of range for this tree's estimator_features entry of length {}",
                            map.len()
                        )));
                    }
                    map[local] as usize
                }
                None => {
                    if local >= num_features {
                        return Err(invalid_model(format!(
                            "{ctx}: node {index} split feature {local} is out of range for n_features = {num_features}"
                        )));
                    }
                    local
                }
            };
            let split_index = u32::try_from(global).map_err(|_| {
                invalid_model(format!(
                    "{ctx}: node {index} split feature {global} exceeds the supported u32 range"
                ))
            })?;
            nodes.push(PackedNode {
                condition: threshold,
                left: left as i32,
                right: right as i32,
                split_index,
                flags,
            });
        }
    }
    validate_tree_structure(&nodes, ctx)?;

    // Values: one row per node, row-major flattened into a side table.
    let raw_values = required_array(object, "values", ctx)?;
    if raw_values.len() != n {
        return Err(invalid_model(format!(
            "{ctx}.values has length {}, expected {n} (one row per node)",
            raw_values.len()
        )));
    }
    let mut width: Option<usize> = None;
    let mut values: Vec<f64> = Vec::new();
    for (row_index, raw_row) in raw_values.iter().enumerate() {
        let row = raw_row.as_array().ok_or_else(|| {
            invalid_model(format!(
                "{ctx}.values[{row_index}] must be an array of numbers"
            ))
        })?;
        match width {
            None => {
                if let ValueDim::Exact(expected) = value_dim {
                    if row.len() != expected {
                        return Err(invalid_model(format!(
                            "{ctx}.values[{row_index}] has length {}, expected {expected} value columns",
                            row.len()
                        )));
                    }
                }
                width = Some(row.len());
                values.reserve(n.saturating_mul(row.len()));
            }
            Some(expected_width) => {
                if row.len() != expected_width {
                    return Err(invalid_model(format!(
                        "{ctx}.values[{row_index}] has length {}, expected uniform row length {expected_width}",
                        row.len()
                    )));
                }
            }
        }
        for (column, cell) in row.iter().enumerate() {
            values.push(finite_f64(
                cell,
                &format!("{ctx}.values[{row_index}][{column}]"),
            )?);
        }
    }
    let value_dim = width.unwrap_or(0);

    let iso_depth_term = if iso_terms {
        let raw_terms = required_array(object, "iso_depth_term", ctx)?;
        if raw_terms.len() != n {
            return Err(invalid_model(format!(
                "{ctx}.iso_depth_term has length {}, expected {n} (one entry per node)",
                raw_terms.len()
            )));
        }
        let mut terms = Vec::with_capacity(n);
        for (index, term) in raw_terms.iter().enumerate() {
            terms.push(finite_f64(term, &format!("{ctx}.iso_depth_term[{index}]"))?);
        }
        Some(terms)
    } else {
        None
    };

    Ok(Tree {
        nodes,
        values,
        value_dim,
        iso_depth_term,
    })
}

/// Verify that the node array is a single rooted tree: every node reachable
/// from root 0, every non-root node has exactly one parent, no cycles.
fn validate_tree_structure(nodes: &[PackedNode], ctx: &str) -> Result<()> {
    let n = nodes.len();
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = vec![0];
    visited[0] = true;
    let mut visited_count = 1usize;
    while let Some(index) = stack.pop() {
        let packed = &nodes[index];
        if packed.is_leaf() {
            continue;
        }
        for child in [packed.left, packed.right] {
            // Child indices were range-checked to 0..n above.
            let child = child as usize;
            if visited[child] {
                return Err(invalid_model(format!(
                    "{ctx}: node {child} is reached more than once (shared child or cycle in tree indices)"
                )));
            }
            visited[child] = true;
            visited_count += 1;
            stack.push(child);
        }
    }
    if visited_count != n {
        return Err(invalid_model(format!(
            "{ctx}: {} of {n} nodes are unreachable from root 0 (malformed tree indices)",
            n - visited_count
        )));
    }
    Ok(())
}
