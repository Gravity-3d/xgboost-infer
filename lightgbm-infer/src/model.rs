//! LightGBM text model representation and parser.
//!
//! The parser intentionally uses only the standard library. It understands the
//! text-v4 fields needed for inference and validates the complete tree shape
//! before a model can be used by [`crate::Predictor`].

use std::collections::HashMap;
use std::path::Path;

use crate::{Error, Result};

/// Objective transform applied to the summed tree margins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObjectiveKind {
    Regression,
    Binary,
    Multiclass,
}

/// One split node packed for cache-friendly tree walking.
///
/// The low decision-type bits encode categorical (bit 0), default-left
/// (bit 1), and the missing type (bits 2-3), matching LightGBM's
/// `decision_type`. Categorical bitsets stay in the side tables on [`Tree`];
/// only the word-range ordinal is stored here.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedNode {
    pub(crate) feature: u32,
    pub(crate) left_child: i64,
    pub(crate) right_child: i64,
    pub(crate) threshold: f64,
    pub(crate) decision: u8,
    pub(crate) cat_ordinal: u32,
}

impl PackedNode {
    pub(crate) const NO_CAT_ORDINAL: u32 = u32::MAX;

    pub(crate) fn is_categorical(&self) -> bool {
        self.decision & 1 != 0
    }
}

/// The inference-relevant contents of one LightGBM tree.
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    pub(crate) nodes: Vec<PackedNode>,
    pub(crate) leaf_value: Vec<f64>,
    pub(crate) cat_boundaries: Vec<usize>,
    pub(crate) cat_threshold: Vec<u64>,
}

/// A parsed LightGBM text-v4 model.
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
    pub(crate) num_tree_per_iteration: usize,
    pub(crate) trees: Vec<Tree>,
}

#[derive(Debug)]
struct RawTree {
    index: usize,
    fields: HashMap<String, String>,
}

impl Model {
    /// Parse a model from a LightGBM `save_model` text dump.
    ///
    /// Returns [`Error::InvalidModel`] for malformed text, missing required
    /// fields, inconsistent node arrays, invalid child references, or an
    /// unsupported objective. Unknown header and tree fields are ignored so
    /// that newer LightGBM dumps remain readable.
    // The inherent API is frozen by the public parity contract.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self> {
        let (header, raw_trees) = parse_text(s)?;

        let max_feature_idx = parse_usize(
            required_field(&header, "max_feature_idx", "header")?,
            "header.max_feature_idx",
        )?;
        let num_features = max_feature_idx.checked_add(1).ok_or_else(|| {
            invalid_model("header.max_feature_idx is too large for this platform")
        })?;

        let objective_raw = required_field(&header, "objective", "header")?;
        let objective = objective_raw
            .split_whitespace()
            .next()
            .ok_or_else(|| invalid_model("header.objective must not be empty"))?
            .to_string();
        let objective_kind = match objective.as_str() {
            "regression" => ObjectiveKind::Regression,
            "binary" => ObjectiveKind::Binary,
            "multiclass" => ObjectiveKind::Multiclass,
            other => {
                return Err(invalid_model(format!(
                    "unsupported objective `{other}` (supported: regression, binary, multiclass)"
                )))
            }
        };

        let num_class = match header.get("num_class") {
            Some(raw) => parse_usize(raw, "header.num_class")?,
            None => 1,
        };
        if num_class == 0 {
            return Err(invalid_model("header.num_class must be greater than 0"));
        }
        let num_classes = if objective_kind == ObjectiveKind::Multiclass {
            num_class
        } else {
            1
        };

        let num_tree_per_iteration = match header.get("num_tree_per_iteration") {
            Some(raw) => parse_usize(raw, "header.num_tree_per_iteration")?,
            None if objective_kind == ObjectiveKind::Multiclass => num_class,
            None => 1,
        };
        if num_tree_per_iteration == 0 {
            return Err(invalid_model(
                "header.num_tree_per_iteration must be greater than 0",
            ));
        }

        if raw_trees.is_empty() {
            return Err(invalid_model("model contains no trees"));
        }
        let mut trees = Vec::with_capacity(raw_trees.len());
        for raw in &raw_trees {
            trees.push(parse_tree(raw, num_features)?);
        }

        Ok(Model {
            num_features,
            num_classes,
            objective,
            objective_kind,
            num_tree_per_iteration,
            trees,
        })
    }

    /// Load a model from a LightGBM text file on disk.
    ///
    /// Returns [`Error::Io`] if the file cannot be read and
    /// [`Error::InvalidModel`] if its contents are not a valid model.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())?;
        Self::from_str(&text)
    }

    /// Number of input features the model expects (`max_feature_idx + 1`).
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Number of output classes. This is `num_class` for multiclass models and
    /// `1` for regression, binary, and early-stopping models.
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// First whitespace-delimited token of the header objective, such as
    /// `regression`, `binary`, or `multiclass`.
    pub fn objective(&self) -> &str {
        &self.objective
    }
}

fn invalid_model(message: impl Into<String>) -> Error {
    Error::InvalidModel(message.into())
}

fn required_field<'a>(
    fields: &'a HashMap<String, String>,
    key: &str,
    context: &str,
) -> Result<&'a str> {
    fields
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| invalid_model(format!("{context}: missing required field `{key}`")))
}

fn parse_usize(raw: &str, context: &str) -> Result<usize> {
    raw.trim().parse::<usize>().map_err(|_| {
        invalid_model(format!(
            "invalid non-negative integer `{raw}` for {context}"
        ))
    })
}

fn parse_i64(raw: &str, context: &str) -> Result<i64> {
    raw.trim()
        .parse::<i64>()
        .map_err(|_| invalid_model(format!("invalid integer `{raw}` for {context}")))
}

fn parse_u64(raw: &str, context: &str) -> Result<u64> {
    raw.trim()
        .parse::<u64>()
        .map_err(|_| invalid_model(format!("invalid unsigned integer `{raw}` for {context}")))
}

fn parse_f64(raw: &str, context: &str) -> Result<f64> {
    raw.trim().parse::<f64>().map_err(|_| {
        invalid_model(format!(
            "invalid floating-point value `{raw}` for {context}"
        ))
    })
}

fn parse_usize_tokens(raw: &str, context: &str) -> Result<Vec<usize>> {
    raw.split_whitespace()
        .map(|token| parse_usize(token, context))
        .collect()
}

fn parse_i64_tokens(raw: &str, context: &str) -> Result<Vec<i64>> {
    raw.split_whitespace()
        .map(|token| parse_i64(token, context))
        .collect()
}

fn parse_u64_tokens(raw: &str, context: &str) -> Result<Vec<u64>> {
    raw.split_whitespace()
        .map(|token| parse_u64(token, context))
        .collect()
}

fn parse_f64_tokens(raw: &str, context: &str) -> Result<Vec<f64>> {
    raw.split_whitespace()
        .map(|token| parse_f64(token, context))
        .collect()
}

fn is_tree_field(key: &str) -> bool {
    matches!(
        key,
        "num_leaves"
            | "split_feature"
            | "threshold"
            | "decision_type"
            | "left_child"
            | "right_child"
            | "leaf_value"
            | "cat_boundaries"
            | "cat_threshold"
    )
}

/// Split the input into the header and raw tree blocks. Everything after the
/// `end of trees` marker (and the usual importance/parameter sections) is
/// deliberately ignored.
fn parse_text(input: &str) -> Result<(HashMap<String, String>, Vec<RawTree>)> {
    let mut header = HashMap::new();
    let mut trees = Vec::new();
    let mut current: Option<RawTree> = None;
    let mut seen_tree = false;
    let mut after_trees = false;

    for (line_index, raw_line) in input.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(index_raw) = line.strip_prefix("Tree=") {
            if after_trees {
                continue;
            }
            let index = index_raw.trim().parse::<usize>().map_err(|_| {
                invalid_model(format!(
                    "line {}: invalid tree index `{}`",
                    line_index + 1,
                    index_raw.trim()
                ))
            })?;
            if let Some(previous) = current.take() {
                trees.push(previous);
            }
            current = Some(RawTree {
                index,
                fields: HashMap::new(),
            });
            seen_tree = true;
            continue;
        }

        if line == "end of trees"
            || line.starts_with("feature_importances:")
            || line.starts_with("parameters:")
        {
            if let Some(previous) = current.take() {
                trees.push(previous);
            }
            after_trees = true;
            continue;
        }
        if after_trees {
            continue;
        }

        if let Some((key, value)) = line.split_once('=') {
            let key = key.trim();
            let value = value.trim();
            if let Some(raw) = current.as_mut() {
                if is_tree_field(key)
                    && raw
                        .fields
                        .insert(key.to_string(), value.to_string())
                        .is_some()
                {
                    return Err(invalid_model(format!(
                        "tree {} contains duplicate field `{key}`",
                        raw.index
                    )));
                }
            } else if !seen_tree {
                header.insert(key.to_string(), value.to_string());
            }
        }
    }

    if let Some(last) = current.take() {
        trees.push(last);
    }
    Ok((header, trees))
}

fn check_len(name: &str, actual: usize, expected: usize, context: &str) -> Result<()> {
    if actual != expected {
        return Err(invalid_model(format!(
            "{context}.{name} has length {actual}, expected {expected}"
        )));
    }
    Ok(())
}

/// Convert a non-negative child id to a split-node index, if it is in range.
pub(crate) fn split_index(child: i64, split_count: usize) -> Option<usize> {
    if child < 0 {
        return None;
    }
    let index = usize::try_from(child).ok()?;
    if index < split_count {
        Some(index)
    } else {
        None
    }
}

/// Convert a negative child id to its zero-based leaf index.
pub(crate) fn leaf_index(child: i64, num_leaves: usize) -> Option<usize> {
    if child >= 0 {
        return None;
    }
    // i128 avoids overflowing when child is i64::MIN.
    let index = -(child as i128) - 1;
    if index >= num_leaves as i128 {
        None
    } else {
        usize::try_from(index).ok()
    }
}

fn validate_child(
    child: i64,
    split_count: usize,
    num_leaves: usize,
    context: &str,
    node: usize,
    side: &str,
) -> Result<()> {
    let valid = if child >= 0 {
        split_index(child, split_count).is_some()
    } else {
        leaf_index(child, num_leaves).is_some()
    };
    if valid {
        Ok(())
    } else {
        Err(invalid_model(format!(
            "{context} node {node} has invalid {side}_child id {child} (split nodes = {split_count}, leaves = {num_leaves})"
        )))
    }
}

fn parse_categorical_fields(
    fields: &HashMap<String, String>,
    context: &str,
    cat_count: usize,
) -> Result<(Vec<usize>, Vec<u64>)> {
    let boundaries_raw = fields.get("cat_boundaries");
    let threshold_raw = fields.get("cat_threshold");
    if cat_count == 0 && boundaries_raw.is_none() && threshold_raw.is_none() {
        return Ok((vec![0], Vec::new()));
    }

    let boundaries_raw = boundaries_raw.ok_or_else(|| {
        invalid_model(format!(
            "{context}: missing required field `cat_boundaries`"
        ))
    })?;
    let threshold_raw = threshold_raw.ok_or_else(|| {
        invalid_model(format!("{context}: missing required field `cat_threshold`"))
    })?;
    let boundaries = parse_usize_tokens(boundaries_raw, &format!("{context}.cat_boundaries"))?;
    let words = parse_u64_tokens(threshold_raw, &format!("{context}.cat_threshold"))?;

    let expected_boundaries = cat_count
        .checked_add(1)
        .ok_or_else(|| invalid_model(format!("{context}: too many categorical split nodes")))?;
    if boundaries.len() != expected_boundaries {
        return Err(invalid_model(format!(
            "{context}.cat_boundaries has length {}, expected {expected_boundaries}",
            boundaries.len()
        )));
    }
    if boundaries.first().copied() != Some(0) {
        return Err(invalid_model(format!(
            "{context}.cat_boundaries must start at 0"
        )));
    }
    if let Some(&last) = boundaries.last() {
        if last > words.len() {
            return Err(invalid_model(format!(
                "{context}.cat_boundaries refers past cat_threshold (last = {last}, words = {})",
                words.len()
            )));
        }
    }
    for pair in boundaries.windows(2) {
        if pair[0] > pair[1] {
            return Err(invalid_model(format!(
                "{context}.cat_boundaries is not monotonic"
            )));
        }
        if pair[1] > words.len() {
            return Err(invalid_model(format!(
                "{context}.cat_boundaries refers past cat_threshold"
            )));
        }
    }
    Ok((boundaries, words))
}

/// Validate references and topology so evaluation always terminates and never
/// indexes outside an array. LightGBM trees are rooted at split node 0 and are
/// proper binary trees (apart from the useful leaf-only `num_leaves = 1` case).
fn validate_links(
    left: &[i64],
    right: &[i64],
    split_count: usize,
    num_leaves: usize,
    context: &str,
) -> Result<()> {
    if split_count == 0 {
        return Ok(());
    }

    let mut parents = vec![0usize; split_count];
    let mut leaf_uses = vec![0usize; num_leaves];
    for node in 0..split_count {
        for &child in &[left[node], right[node]] {
            if let Some(child_index) = split_index(child, split_count) {
                parents[child_index] += 1;
                if parents[child_index] > 1 {
                    return Err(invalid_model(format!(
                        "{context} has a shared split child at node {child_index}"
                    )));
                }
            } else if let Some(leaf) = leaf_index(child, num_leaves) {
                leaf_uses[leaf] += 1;
            } else {
                return Err(invalid_model(format!(
                    "{context} node {node} has an invalid child id {child}"
                )));
            }
        }
    }

    if parents[0] != 0 {
        return Err(invalid_model(format!(
            "{context} root split node 0 has a parent"
        )));
    }
    for (node, &count) in parents.iter().enumerate().skip(1) {
        if count != 1 {
            return Err(invalid_model(format!(
                "{context} split node {node} has {count} parents, expected 1"
            )));
        }
    }
    if leaf_uses.iter().any(|&count| count != 1) {
        return Err(invalid_model(format!(
            "{context} does not reference every leaf exactly once"
        )));
    }

    // Iterative DFS avoids recursion-depth failures on large models.
    let mut visited = vec![false; split_count];
    let mut active = vec![false; split_count];
    let mut stack = vec![(0usize, false)];
    while let Some((node, exiting)) = stack.pop() {
        if exiting {
            active[node] = false;
            visited[node] = true;
            continue;
        }
        if visited[node] || active[node] {
            return Err(invalid_model(format!(
                "{context} contains a cycle or shared child at node {node}"
            )));
        }
        active[node] = true;
        stack.push((node, true));
        for &child in &[left[node], right[node]] {
            if let Some(child_index) = split_index(child, split_count) {
                if visited[child_index] || active[child_index] {
                    return Err(invalid_model(format!(
                        "{context} contains a cycle or shared child at node {child_index}"
                    )));
                }
                stack.push((child_index, false));
            }
        }
    }
    if let Some(node) = visited.iter().position(|&seen| !seen) {
        return Err(invalid_model(format!(
            "{context} split node {node} is unreachable from the root"
        )));
    }
    Ok(())
}

fn parse_tree(raw: &RawTree, num_features: usize) -> Result<Tree> {
    let context = format!("tree {}", raw.index);
    let num_leaves = parse_usize(
        required_field(&raw.fields, "num_leaves", &context)?,
        &format!("{context}.num_leaves"),
    )?;
    if num_leaves == 0 {
        return Err(invalid_model(format!(
            "{context}.num_leaves must be greater than 0"
        )));
    }
    let split_count = num_leaves
        .checked_sub(1)
        .ok_or_else(|| invalid_model(format!("{context}.num_leaves is too small")))?;

    let split_feature = parse_usize_tokens(
        required_field(&raw.fields, "split_feature", &context)?,
        &format!("{context}.split_feature"),
    )?;
    let threshold = parse_f64_tokens(
        required_field(&raw.fields, "threshold", &context)?,
        &format!("{context}.threshold"),
    )?;
    let decision_type = parse_i64_tokens(
        required_field(&raw.fields, "decision_type", &context)?,
        &format!("{context}.decision_type"),
    )?;
    let left_child = parse_i64_tokens(
        required_field(&raw.fields, "left_child", &context)?,
        &format!("{context}.left_child"),
    )?;
    let right_child = parse_i64_tokens(
        required_field(&raw.fields, "right_child", &context)?,
        &format!("{context}.right_child"),
    )?;
    let leaf_value = parse_f64_tokens(
        required_field(&raw.fields, "leaf_value", &context)?,
        &format!("{context}.leaf_value"),
    )?;

    for (name, actual) in [
        ("split_feature", split_feature.len()),
        ("threshold", threshold.len()),
        ("decision_type", decision_type.len()),
        ("left_child", left_child.len()),
        ("right_child", right_child.len()),
    ] {
        check_len(name, actual, split_count, &context)?;
    }
    check_len("leaf_value", leaf_value.len(), num_leaves, &context)?;

    for (node, &feature) in split_feature.iter().enumerate() {
        if feature >= num_features {
            return Err(invalid_model(format!(
                "{context}.split_feature[{node}] = {feature} is out of range for {} features",
                num_features
            )));
        }
        if u32::try_from(feature).is_err() {
            return Err(invalid_model(format!(
                "{context}.split_feature[{node}] = {feature} exceeds the supported u32 node packing range"
            )));
        }
    }
    for (node, &decision) in decision_type.iter().enumerate() {
        if decision < 0 {
            return Err(invalid_model(format!(
                "{context}.decision_type[{node}] = {decision} is negative"
            )));
        }
    }
    for node in 0..split_count {
        validate_child(
            left_child[node],
            split_count,
            num_leaves,
            &context,
            node,
            "left",
        )?;
        validate_child(
            right_child[node],
            split_count,
            num_leaves,
            &context,
            node,
            "right",
        )?;
    }

    let mut cat_count = 0usize;
    for &decision in &decision_type {
        if decision & 1 != 0 {
            cat_count += 1;
        }
    }
    let (cat_boundaries, cat_threshold) =
        parse_categorical_fields(&raw.fields, &context, cat_count)?;
    if u32::try_from(cat_count).is_err() {
        return Err(invalid_model(format!(
            "{context}: too many categorical split nodes for u32 ordinals"
        )));
    }
    let mut cat_ordinal = vec![PackedNode::NO_CAT_ORDINAL; split_count];
    let mut ordinal = 0u32;
    for (node, &decision) in decision_type.iter().enumerate() {
        if decision & 1 != 0 {
            cat_ordinal[node] = ordinal;
            ordinal += 1;
        }
    }

    validate_links(&left_child, &right_child, split_count, num_leaves, &context)?;

    let mut nodes = Vec::with_capacity(split_count);
    for node in 0..split_count {
        let feature = u32::try_from(split_feature[node]).map_err(|_| {
            invalid_model(format!(
                "{context}.split_feature[{node}] exceeds the supported u32 node packing range"
            ))
        })?;
        nodes.push(PackedNode {
            feature,
            left_child: left_child[node],
            right_child: right_child[node],
            threshold: threshold[node],
            decision: decision_type[node] as u8,
            cat_ordinal: cat_ordinal[node],
        });
    }

    Ok(Tree {
        nodes,
        leaf_value,
        cat_boundaries,
        cat_threshold,
    })
}
