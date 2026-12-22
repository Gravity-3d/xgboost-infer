//! Prediction engine for parsed LightGBM trees.

use crate::model::{leaf_index, split_index, ObjectiveKind, PackedNode, Tree};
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
        let mut out = [0.0f64; 1];
        self.predict_one_into(row, &mut out)?;
        Ok(out[0])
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
        let mut out = vec![0.0; self.model.num_classes];
        self.predict_one_into(row, &mut out)?;
        Ok(out)
    }

    /// Predict a single row into caller-provided `out`, returning the number
    /// of values written.
    ///
    /// Writes `num_classes()` values (`1` for regression and binary models,
    /// `num_classes()` softmax probabilities for multiclass models) without
    /// allocating. Only the first `num_classes()` slots of `out` are touched.
    ///
    /// Returns [`Error::InvalidInput`] when `row.len()` does not match the
    /// model's feature count or when `out` is smaller than the number of
    /// outputs.
    pub fn predict_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize> {
        let num_features = self.model.num_features;
        if row.len() != num_features {
            return Err(Error::InvalidInput(format!(
                "row has {} features but model expects {}",
                row.len(),
                num_features
            )));
        }
        let outputs = self.model.num_classes;
        if out.len() < outputs {
            return Err(Error::InvalidInput(format!(
                "output buffer has {} values but model produces {}",
                out.len(),
                outputs
            )));
        }
        let out = &mut out[..outputs];

        match self.model.objective_kind {
            ObjectiveKind::Regression => {
                out[0] = self.sum_trees(row)?;
            }
            ObjectiveKind::Binary => {
                out[0] = sigmoid(self.sum_trees(row)?);
            }
            ObjectiveKind::Multiclass => {
                let step = self.model.num_tree_per_iteration;
                for (class_id, slot) in out.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for tree in self.model.trees.iter().skip(class_id).step_by(step) {
                        sum += evaluate(tree, row)?;
                    }
                    *slot = sum;
                }
                softmax_into(out);
            }
        }
        Ok(outputs)
    }

    /// Predict a batch of rows; each output row is the result of
    /// [`Predictor::predict_one_multi`] in input order.
    ///
    /// Returns [`Error::InvalidInput`] if any row has the wrong width.
    pub fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        let outputs = self.model.num_classes;
        let total = rows
            .len()
            .checked_mul(outputs)
            .ok_or_else(|| Error::InvalidInput("batch output size overflows usize".to_string()))?;
        let mut flat = vec![0.0; total];
        let written = self.predict_batch_into(rows, &mut flat)?;
        flat.truncate(written);
        Ok(flat.chunks_exact(outputs).map(<[f64]>::to_vec).collect())
    }

    /// Predict a batch of rows into a flat row-major `out` buffer, returning
    /// the total number of values written.
    ///
    /// Row `i` occupies `out[i * k..(i + 1) * k]` where `k` is the number of
    /// values per row (`num_classes()`), identical to the values returned by
    /// [`Predictor::predict_one_multi`]. Only the first `rows.len() * k` slots
    /// of `out` are written.
    ///
    /// Row widths are validated sequentially before any output is written, so
    /// the error for the first malformed row matches the per-row APIs. Returns
    /// [`Error::InvalidInput`] when a row has the wrong width or `out` is too
    /// small for the whole batch.
    ///
    /// With the optional `parallel` feature enabled, rows are evaluated in
    /// parallel with identical per-row arithmetic; results are bit-identical to
    /// the sequential path.
    pub fn predict_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize> {
        let num_features = self.model.num_features;
        for row in rows {
            if row.len() != num_features {
                return Err(Error::InvalidInput(format!(
                    "row has {} features but model expects {}",
                    row.len(),
                    num_features
                )));
            }
        }
        let outputs = self.model.num_classes;
        let total = rows
            .len()
            .checked_mul(outputs)
            .ok_or_else(|| Error::InvalidInput("batch output size overflows usize".to_string()))?;
        if out.len() < total {
            return Err(Error::InvalidInput(format!(
                "output buffer has {} values but batch produces {}",
                out.len(),
                total
            )));
        }
        let out = &mut out[..total];

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            out.par_chunks_mut(outputs)
                .zip(rows.par_iter())
                .try_for_each(|(chunk, row)| self.predict_one_into(row, chunk).map(|_| ()))?;
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (chunk, row) in out.chunks_mut(outputs).zip(rows.iter()) {
                self.predict_one_into(row, chunk)?;
            }
        }
        Ok(total)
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
    let nodes = &tree.nodes;
    if nodes.is_empty() {
        return tree.leaf_value.first().copied();
    }

    let mut node = 0usize;
    loop {
        // SAFETY: `parse_tree`/`validate_links` in model.rs guarantee that the
        // root is node 0, every positive child id is a valid split-node index
        // in `0..nodes.len()`, the graph is acyclic, and this loop only follows
        // such child ids. `nodes` is non-empty (checked above).
        let packed = unsafe { nodes.get_unchecked(node) };
        let feature = packed.feature as usize;
        // SAFETY: `parse_tree` validated every split_feature is smaller than
        // `num_features`, and every public prediction entry point validates
        // `row.len() == num_features` before calling this evaluator.
        let value = unsafe { *row.get_unchecked(feature) };

        let go_left = if packed.is_categorical() {
            categorical_go_left(tree, packed, value)?
        } else {
            numerical_go_left(value, packed.threshold, packed.decision)
        };
        let child = if go_left {
            packed.left_child
        } else {
            packed.right_child
        };
        if child < 0 {
            let leaf = leaf_index(child, tree.leaf_value.len())?;
            // SAFETY: validate_links requires every leaf id to map into
            // `0..num_leaves` and `parse_tree` requires leaf_value.len() ==
            // num_leaves, so `leaf` is in bounds and never panics.
            return Some(unsafe { *tree.leaf_value.get_unchecked(leaf) });
        }
        node = split_index(child, nodes.len())?;
    }
}

fn numerical_go_left(value: f64, threshold: f64, decision: u8) -> bool {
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

fn categorical_go_left(tree: &Tree, packed: &PackedNode, value: f64) -> Option<bool> {
    if value.is_nan() {
        return Some(packed.decision & 2 != 0);
    }

    // Rust's float-to-integer cast truncates toward zero, as required by the
    // text-format contract. Negative codes cannot be represented by the
    // unsigned bitset and therefore take the unseen/right branch.
    let code = value as i64;
    if code < 0 {
        return Some(false);
    }
    if packed.cat_ordinal == PackedNode::NO_CAT_ORDINAL {
        return None;
    }
    let ordinal = packed.cat_ordinal as usize;
    // SAFETY: parse_categorical_fields validated that `cat_boundaries` has
    // `cat_count + 1` entries, starts at 0, is monotonic, and that its last
    // entry is <= `cat_threshold.len()`. `parse_tree` assigned `cat_ordinal`
    // consecutively in `0..cat_count` to nodes whose decision bit 0 is set,
    // which is exactly when `is_categorical()` routes here.
    let start = unsafe { *tree.cat_boundaries.get_unchecked(ordinal) };
    let end = unsafe { *tree.cat_boundaries.get_unchecked(ordinal + 1) };
    let range_len = end - start;
    let word_index = match usize::try_from(code / 32) {
        Ok(index) => index,
        Err(_) => return Some(false),
    };
    if word_index >= range_len {
        return Some(false);
    }
    // SAFETY: word_index < end - start implies start + word_index < end, and
    // end <= cat_threshold.len() from parse-time validation.
    let word = unsafe { *tree.cat_threshold.get_unchecked(start + word_index) };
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

fn softmax_into(values: &mut [f64]) {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for value in values.iter_mut() {
        *value = (*value - max).exp();
    }
    let sum: f64 = values.iter().sum();
    for value in values.iter_mut() {
        *value /= sum;
    }
}
