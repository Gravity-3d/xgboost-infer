//! Prediction engine for parsed LightGBM trees.

use crate::model::{leaf_index, split_index, ObjectiveKind, Tree};
use crate::{Error, Model, Result};

/// Evaluates a [`Model`] against feature rows.
///
/// All feature values, thresholds, leaf values, and accumulation are `f64`;
/// unlike the XGBoost sibling crate, no float32 quantization is performed.
#[derive(Debug, Clone)]
pub struct Predictor<'m> {
    model: &'m Model,
}

impl<'m> Predictor<'m> {
    /// Create a predictor for `model`.
    pub fn new(model: &'m Model) -> Self {
        Predictor { model }
    }

    /// Predict a single row of `model.num_features()` values.
    ///
    /// Regression returns the raw sum of leaf values and binary returns the
    /// sigmoid of that sum. Multiclass models are not scalar; use
    /// [`Predictor::predict_one_multi`] instead (this method returns
    /// [`Error::InvalidInput`] for them).
    ///
    /// Returns [`Error::InvalidInput`] when `row.len()` does not match the
    /// model's feature count.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        if self.model.objective_kind == ObjectiveKind::Multiclass {
            return Err(Error::InvalidInput(
                "predict_one is not supported for multiclass models; use predict_one_multi"
                    .to_string(),
            ));
        }
        self.predict_one_multi(row)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::InvalidInput("model produced no output".to_string()))
    }

    /// Predict a single row, returning one value per output:
    ///
    /// * `regression`: one raw margin;
    /// * `binary`: one probability;
    /// * `multiclass`: `num_classes()` softmax probabilities.
    ///
    /// Returns [`Error::InvalidInput`] when `row.len()` does not match the
    /// model's feature count.
    pub fn predict_one_multi(&self, row: &[f64]) -> Result<Vec<f64>> {
        if row.len() != self.model.num_features {
            return Err(Error::InvalidInput(format!(
                "row has {} features but model expects {}",
                row.len(),
                self.model.num_features
            )));
        }

        match self.model.objective_kind {
            ObjectiveKind::Regression => Ok(vec![self.sum_trees(row)?]),
            ObjectiveKind::Binary => Ok(vec![sigmoid(self.sum_trees(row)?)]),
            ObjectiveKind::Multiclass => {
                let mut margins = vec![0.0; self.model.num_classes];
                for (class_id, margin) in margins.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for tree in self
                        .model
                        .trees
                        .iter()
                        .skip(class_id)
                        .step_by(self.model.num_tree_per_iteration)
                    {
                        sum += evaluate(tree, row)?;
                    }
                    *margin = sum;
                }
                Ok(softmax(&margins))
            }
        }
    }

    /// Predict a batch of rows; each output row is the result of
    /// [`Predictor::predict_one_multi`] in input order.
    ///
    /// Returns [`Error::InvalidInput`] if any row has the wrong width.
    pub fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(self.predict_one_multi(row)?);
        }
        Ok(out)
    }

    fn sum_trees(&self, row: &[f64]) -> Result<f64> {
        let mut sum = 0.0;
        for tree in &self.model.trees {
            sum += evaluate(tree, row)?;
        }
        Ok(sum)
    }
}

fn evaluate(tree: &Tree, row: &[f64]) -> Result<f64> {
    evaluate_tree(tree, row).ok_or_else(|| {
        Error::InvalidModel("tree evaluation failed; model failed validation".to_string())
    })
}

/// Evaluate one tree, returning `None` rather than panicking if an internal
/// invariant is violated. Parsed models have already passed the stronger
/// eager validation in `model.rs`.
fn evaluate_tree(tree: &Tree, row: &[f64]) -> Option<f64> {
    if tree.split_feature.is_empty() {
        return tree.leaf_value.first().copied();
    }

    let mut node = 0usize;
    loop {
        let feature = *tree.split_feature.get(node)?;
        let decision = *tree.decision_type.get(node)?;
        let threshold = *tree.threshold.get(node)?;
        let left = *tree.left_child.get(node)?;
        let right = *tree.right_child.get(node)?;
        let value = *row.get(feature)?;

        let go_left = if decision & 1 != 0 {
            categorical_go_left(tree, node, decision, value)?
        } else {
            numerical_go_left(value, threshold, decision)
        };
        let child = if go_left { left } else { right };
        if child < 0 {
            let leaf = leaf_index(child, tree.leaf_value.len())?;
            return tree.leaf_value.get(leaf).copied();
        }
        node = split_index(child, tree.split_feature.len())?;
    }
}

fn numerical_go_left(value: f64, threshold: f64, decision: i64) -> bool {
    if value.is_nan() && ((decision >> 2) & 3) == 2 {
        return decision & 2 != 0;
    }
    // For other missing types LightGBM treats NaN as zero and then applies
    // the ordinary threshold comparison.
    let value = if value.is_nan() { 0.0 } else { value };
    if threshold < 0.0 && threshold.abs() < 1e-30 {
        // The negative zero-bin magic threshold uses a strict comparison.
        value < threshold
    } else {
        // Ordinary LightGBM numerical splits are non-strict: equality goes
        // left.
        value <= threshold
    }
}

fn categorical_go_left(tree: &Tree, node: usize, decision: i64, value: f64) -> Option<bool> {
    if value.is_nan() {
        return Some(decision & 2 != 0);
    }

    // Rust's float-to-integer cast truncates toward zero, as required by the
    // text-format contract. Negative codes cannot be represented by the
    // unsigned bitset and therefore take the unseen/right branch.
    let code = value as i64;
    if code < 0 {
        return Some(false);
    }
    let ordinal = tree.cat_ordinal.get(node).and_then(|ordinal| *ordinal)?;
    let start = *tree.cat_boundaries.get(ordinal)?;
    let end = *tree.cat_boundaries.get(ordinal.checked_add(1)?)?;
    let range_len = end.checked_sub(start)?;
    let word_index = match usize::try_from(code / 32) {
        Ok(index) => index,
        Err(_) => return Some(false),
    };
    if word_index >= range_len {
        return Some(false);
    }
    let word_position = start.checked_add(word_index)?;
    let word = *tree.cat_threshold.get(word_position)?;
    let bit = (code % 32) as u32;
    Some(word & (1u64 << bit) != 0)
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softmax(margins: &[f64]) -> Vec<f64> {
    let max = margins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = margins.iter().map(|margin| (margin - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|value| value / sum).collect()
}
