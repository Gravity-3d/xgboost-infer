//! Prediction engine for parsed sklearn-infer models.

use crate::model::{ClassLabel, GbcLoss, Payload, Tree};
use crate::{Error, Model, Result};

/// Stack scratch capacity for per-class / per-tree buffers; larger models fall
/// back to a heap allocation so the hot batch path stays allocation-free for
/// ordinary class counts.
const STACK_CLASSES: usize = 64;

/// Evaluates a [`Model`] against feature rows.
///
/// Every input cell is cast to `f32` and widened back to `f64` before routing
/// (`x32 = (f64)(f32)x`, schema 4.1); split thresholds stay unquantized `f64`.
/// NaN routing follows each node's `missing_go_to_left` flag, and equality
/// routes LEFT (`x32 <= threshold`, schema 4.2). Leaf accumulation and output
/// transforms are evaluated in `f64`.
#[derive(Debug, Clone)]
pub struct Predictor<'m> {
    model: &'m Model,
}

impl<'m> Predictor<'m> {
    /// Create a predictor for `model`.
    pub fn new(model: &'m Model) -> Self {
        Predictor { model }
    }

    /// The model this predictor evaluates.
    pub fn model(&self) -> &'m Model {
        self.model
    }

    /// Predict a single row of `model.num_features()` values.
    ///
    /// Returns the scalar prediction: the leaf mean / averaged tree
    /// prediction for regression models, the predicted class label (numeric
    /// classes only; use [`Predictor::predict_one_label`] for string labels)
    /// for classifiers, raw / weighted-median output for the boosting
    /// regressors, and `-1.0` / `+1.0` for isolation forests.
    ///
    /// Returns [`Error::InvalidInput`] when the row width is wrong or the row
    /// contains a value the model kind does not accept (see schema 4.3:
    /// NaN is rejected by GBC/GBR/AdaBoost, infinities are rejected by
    /// everything except isolation_forest).
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        self.validate_row(row)?;
        self.ensure_numeric_labels()?;
        Ok(self.scalar_row(row))
    }

    /// Predict a single row into caller-provided `out`, returning the number
    /// of values written (`1`). Only `out[0]` is written, without allocating.
    ///
    /// Returns [`Error::InvalidInput`] when `out` is empty, the row width is
    /// wrong, or the row contains rejected values.
    pub fn predict_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize> {
        if out.is_empty() {
            return Err(Error::InvalidInput(
                "output buffer has 0 values but model produces 1".to_string(),
            ));
        }
        self.validate_row(row)?;
        self.ensure_numeric_labels()?;
        out[0] = self.scalar_row(row);
        Ok(1)
    }

    /// Predict the class label of a single row, preserving the label exactly
    /// as stored in `classes` (JSON number or string).
    ///
    /// Returns [`Error::InvalidInput`] for non-classifier models, wrong row
    /// width, or rejected input values.
    pub fn predict_one_label(&self, row: &[f64]) -> Result<ClassLabel> {
        self.validate_row(row)?;
        match self.class_index(row) {
            Some(index) => Ok(self.model.classes[index].clone()),
            None => Err(Error::InvalidInput(format!(
                "predict_one_label is only supported for classifiers (model kind is `{}`)",
                self.model.kind.as_str()
            ))),
        }
    }

    /// Predict a batch of rows; one scalar per row in input order (identical
    /// to [`Predictor::predict_one`]).
    ///
    /// Returns [`Error::InvalidInput`] if any row has the wrong width or
    /// contains rejected values.
    pub fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<f64>> {
        let mut flat = vec![0.0; rows.len()];
        let written = self.predict_batch_into(rows, &mut flat)?;
        flat.truncate(written);
        Ok(flat)
    }

    /// Predict a batch of rows into a flat `out` buffer (one value per row),
    /// returning the number of values written.
    ///
    /// Row `i` occupies `out[i]`, identical to [`Predictor::predict_one`].
    /// Only the first `rows.len()` slots of `out` are written; the hot path
    /// allocates nothing. All rows are validated before any output is
    /// written, so the error for the first malformed row matches the per-row
    /// APIs.
    ///
    /// With the optional `parallel` feature enabled, rows are evaluated in
    /// parallel with identical per-row arithmetic; results are bit-identical
    /// to the sequential path.
    pub fn predict_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize> {
        self.ensure_numeric_labels()?;
        self.fill_batch(rows, out, 1, |row, chunk| {
            chunk[0] = self.scalar_row(row);
        })
    }

    /// Per-class probabilities for a single row, in `classes` order.
    ///
    /// Supported for classifiers (decision_tree / random_forest / extra_trees
    /// classification, gradient_boosting_classifier, adaboost_classifier).
    /// For other kinds returns [`Error::InvalidInput`].
    pub fn predict_proba_one(&self, row: &[f64]) -> Result<Vec<f64>> {
        self.validate_row(row)?;
        let width = self.proba_width()?;
        let mut out = vec![0.0; width];
        self.proba_into(row, &mut out);
        Ok(out)
    }

    /// Predict class probabilities for a single row into caller-provided
    /// `out`, returning the number of values written (`num_classes`).
    ///
    /// Only the first `num_classes` slots of `out` are written, without
    /// allocating. Returns [`Error::InvalidInput`] when the kind does not
    /// produce probabilities, the row is malformed, or `out` is too small.
    pub fn predict_proba_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize> {
        self.validate_row(row)?;
        let width = self.proba_width()?;
        let slot = output_slot(out, width)?;
        self.proba_into(row, slot);
        Ok(width)
    }

    /// Predict class probabilities for a batch of rows; each output row has
    /// `num_classes` values in `classes` order (identical to
    /// [`Predictor::predict_proba_one`]).
    pub fn predict_proba_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        let width = self.proba_width()?;
        let total = rows
            .len()
            .checked_mul(width)
            .ok_or_else(|| Error::InvalidInput("batch output size overflows usize".to_string()))?;
        let mut flat = vec![0.0; total];
        let written = self.predict_proba_batch_into(rows, &mut flat)?;
        flat.truncate(written);
        Ok(flat.chunks_exact(width).map(<[f64]>::to_vec).collect())
    }

    /// Predict class probabilities for a batch of rows into a flat row-major
    /// `out` buffer, returning the total number of values written.
    ///
    /// Row `i` occupies `out[i * k..(i + 1) * k]` where `k = num_classes()`.
    /// Allocation-free on the hot path; with the `parallel` feature rows are
    /// evaluated in parallel with bit-identical results.
    pub fn predict_proba_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize> {
        let width = self.proba_width()?;
        self.fill_batch(rows, out, width, |row, chunk| {
            self.proba_into(row, chunk);
        })
    }

    /// Decision function for a single row: raw scores for gradient boosting
    /// classifiers, SAMME scores for AdaBoost classifiers, and
    /// `score_samples - offset` for isolation forests.
    ///
    /// Binary gradient boosting / AdaBoost return a single value
    /// (`decision_0`); multiclass returns one value per class; an isolation
    /// forest returns a single value. Kinds without a decision function
    /// (decision trees, forests, regressors) return [`Error::InvalidInput`].
    pub fn decision_function_one(&self, row: &[f64]) -> Result<Vec<f64>> {
        self.validate_row(row)?;
        let width = self.decision_width()?;
        let mut out = vec![0.0; width];
        self.decision_into(row, &mut out);
        Ok(out)
    }

    /// Decision function for a single row into caller-provided `out`,
    /// returning the number of values written (`decision_width()`). Only the
    /// leading slots are written, without allocating.
    pub fn decision_function_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize> {
        self.validate_row(row)?;
        let width = self.decision_width()?;
        let slot = output_slot(out, width)?;
        self.decision_into(row, slot);
        Ok(width)
    }

    /// Decision function for a batch of rows; each output row has
    /// `decision_width()` values (identical to
    /// [`Predictor::decision_function_one`]).
    pub fn decision_function_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        let width = self.decision_width()?;
        let total = rows
            .len()
            .checked_mul(width)
            .ok_or_else(|| Error::InvalidInput("batch output size overflows usize".to_string()))?;
        let mut flat = vec![0.0; total];
        let written = self.decision_function_batch_into(rows, &mut flat)?;
        flat.truncate(written);
        Ok(flat.chunks_exact(width).map(<[f64]>::to_vec).collect())
    }

    /// Decision function for a batch of rows into a flat row-major `out`
    /// buffer, returning the total number of values written. Row `i` occupies
    /// `out[i * k..(i + 1) * k]` where `k = decision_width()`.
    pub fn decision_function_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize> {
        let width = self.decision_width()?;
        self.fill_batch(rows, out, width, |row, chunk| {
            self.decision_into(row, chunk);
        })
    }

    /// Anomaly score of a single row (isolation_forest only):
    /// `-(2 ^ (-(sum_t / denominator)))` (negated paper score, schema 4.10).
    ///
    /// Returns [`Error::InvalidInput`] for every other model kind.
    pub fn score_samples_one(&self, row: &[f64]) -> Result<f64> {
        self.validate_row(row)?;
        let (trees, denominator) = self.iso_parts()?;
        Ok(iso_score(trees, denominator, row))
    }

    /// Anomaly score of a single row into `out[0]`, returning `1`. Only
    /// `out[0]` is written, without allocating.
    pub fn score_samples_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize> {
        self.validate_row(row)?;
        let (trees, denominator) = self.iso_parts()?;
        let slot = output_slot(out, 1)?;
        slot[0] = iso_score(trees, denominator, row);
        Ok(1)
    }

    /// Anomaly scores for a batch of rows (isolation_forest only), identical
    /// to [`Predictor::score_samples_one`].
    pub fn score_samples_batch(&self, rows: &[&[f64]]) -> Result<Vec<f64>> {
        let mut flat = vec![0.0; rows.len()];
        let written = self.score_samples_batch_into(rows, &mut flat)?;
        flat.truncate(written);
        Ok(flat)
    }

    /// Anomaly scores for a batch of rows into a flat `out` buffer (one value
    /// per row), returning `rows.len()`.
    pub fn score_samples_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize> {
        let (trees, denominator) = self.iso_parts()?;
        self.fill_batch(rows, out, 1, |row, chunk| {
            chunk[0] = iso_score(trees, denominator, row);
        })
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// Width of `predict_proba` output per row; `Err` for kinds without
    /// probabilities.
    fn proba_width(&self) -> Result<usize> {
        match &self.model.payload {
            Payload::DecisionTree { .. } | Payload::Forest { .. } => {
                if self.model.is_classifier() {
                    Ok(self.model.classes.len())
                } else {
                    Err(unsupported("predict_proba", self.model))
                }
            }
            Payload::GradientBoostingClassifier { .. } | Payload::AdaBoostClassifier { .. } => {
                Ok(self.model.classes.len())
            }
            Payload::GradientBoostingRegressor { .. }
            | Payload::AdaBoostRegressor { .. }
            | Payload::IsolationForest { .. } => Err(unsupported("predict_proba", self.model)),
        }
    }

    /// Width of `decision_function` output per row; `Err` for kinds without
    /// one.
    fn decision_width(&self) -> Result<usize> {
        match &self.model.payload {
            Payload::GradientBoostingClassifier { .. } | Payload::AdaBoostClassifier { .. } => {
                let classes = self.model.classes.len();
                Ok(if classes == 2 { 1 } else { classes })
            }
            // GradientBoostingRegressor.decision_function returns the raw
            // identity output (same as predict).
            Payload::GradientBoostingRegressor { .. } | Payload::IsolationForest { .. } => Ok(1),
            _ => Err(unsupported("decision_function", self.model)),
        }
    }

    fn iso_parts(&self) -> Result<(&[Tree], f64)> {
        match &self.model.payload {
            Payload::IsolationForest {
                trees, denominator, ..
            } => Ok((trees.as_slice(), *denominator)),
            _ => Err(unsupported("score_samples", self.model)),
        }
    }

    /// Whether the row is well-formed for this model: exact feature count and
    /// the schema 4.3 NaN / inf acceptance matrix.
    fn validate_row(&self, row: &[f64]) -> Result<()> {
        let num_features = self.model.num_features;
        if row.len() != num_features {
            return Err(Error::InvalidInput(format!(
                "row has {} features but model expects {num_features}",
                row.len()
            )));
        }
        let kind = self.model.kind;
        for &value in row {
            if value.is_nan() {
                if !kind.accepts_nan() {
                    return Err(Error::InvalidInput(format!(
                        "Input X contains NaN: {} does not accept missing values",
                        kind.as_str()
                    )));
                }
            } else if value.is_infinite() && !kind.accepts_inf() {
                return Err(Error::InvalidInput(format!(
                    "Input X contains infinity or a value too large for dtype('float32'): {} does not accept infinite values",
                    kind.as_str()
                )));
            }
        }
        Ok(())
    }

    fn validate_rows(&self, rows: &[&[f64]]) -> Result<()> {
        for row in rows {
            self.validate_row(row)?;
        }
        Ok(())
    }

    /// Scalar `predict` returns f64 labels for classifiers, which only exists
    /// for numeric class labels.
    fn ensure_numeric_labels(&self) -> Result<()> {
        if !self.model.is_classifier() {
            return Ok(());
        }
        if let Some(label) = self
            .model
            .classes
            .iter()
            .find(|label| label.as_f64().is_none())
        {
            return Err(Error::InvalidInput(format!(
                "class labels are non-numeric (e.g. `{label}`); scalar `predict` returns f64 class labels only for numeric classes - use predict_one_label or predict_proba_one"
            )));
        }
        Ok(())
    }

    /// Validate all rows, then run `eval` per row into flat row-major `out`
    /// chunks of `width` values (sequentially or with rayon when `parallel`
    /// is enabled).
    fn fill_batch<F>(
        &self,
        rows: &[&[f64]],
        out: &mut [f64],
        width: usize,
        eval: F,
    ) -> Result<usize>
    where
        F: Fn(&[f64], &mut [f64]) + Sync,
    {
        self.validate_rows(rows)?;
        let total = rows
            .len()
            .checked_mul(width)
            .ok_or_else(|| Error::InvalidInput("batch output size overflows usize".to_string()))?;
        if out.len() < total {
            return Err(Error::InvalidInput(format!(
                "output buffer has {} values but batch produces {total}",
                out.len()
            )));
        }
        let out = &mut out[..total];
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            out.par_chunks_mut(width)
                .zip(rows.par_iter())
                .for_each(|(chunk, row)| eval(row, chunk));
        }
        #[cfg(not(feature = "parallel"))]
        {
            for (chunk, row) in out.chunks_mut(width).zip(rows.iter()) {
                eval(row, chunk);
            }
        }
        Ok(total)
    }

    /// Predicted class index for classifiers; `None` for non-classifiers.
    fn class_index(&self, row: &[f64]) -> Option<usize> {
        match &self.model.payload {
            Payload::DecisionTree { tree } => {
                if self.model.is_classifier() {
                    let leaf = tree.leaf(row);
                    Some(argmax_first(tree.leaf_values(leaf)))
                } else {
                    None
                }
            }
            Payload::Forest { trees } => {
                if self.model.is_classifier() {
                    let classes = self.model.classes.len();
                    let mut stack = [0.0f64; STACK_CLASSES];
                    let mut heap = Vec::new();
                    let proba = scratch(&mut stack, &mut heap, classes);
                    forest_proba_into(trees, row, proba);
                    Some(argmax_first(proba))
                } else {
                    None
                }
            }
            Payload::GradientBoostingClassifier {
                learning_rate,
                init_raw,
                stages,
                ..
            } => {
                let classes = self.model.classes.len();
                let index = if classes == 2 {
                    let raw = gbc_binary_raw(*learning_rate, init_raw, stages, row);
                    if raw >= 0.0 {
                        1
                    } else {
                        0
                    }
                } else {
                    let mut stack = [0.0f64; STACK_CLASSES];
                    let mut heap = Vec::new();
                    let raw = scratch(&mut stack, &mut heap, classes);
                    gbc_multi_raw_into(*learning_rate, init_raw, stages, row, raw);
                    argmax_first(raw)
                };
                Some(index)
            }
            Payload::AdaBoostClassifier { weights, trees } => {
                let classes = self.model.classes.len();
                let index = if classes == 2 {
                    let decision = ada_binary_decision(weights, trees, row);
                    // Strict d > 0 -> classes[1] else classes[0].
                    if decision > 0.0 {
                        1
                    } else {
                        0
                    }
                } else {
                    let mut stack = [0.0f64; STACK_CLASSES];
                    let mut heap = Vec::new();
                    let decision = scratch(&mut stack, &mut heap, classes);
                    ada_multi_decision_into(weights, trees, row, decision);
                    argmax_first(decision)
                };
                Some(index)
            }
            Payload::GradientBoostingRegressor { .. }
            | Payload::AdaBoostRegressor { .. }
            | Payload::IsolationForest { .. } => None,
        }
    }

    /// Scalar prediction for a validated row with numeric labels.
    fn scalar_row(&self, row: &[f64]) -> f64 {
        if let Some(index) = self.class_index(row) {
            return numeric_label(&self.model.classes[index]);
        }
        match &self.model.payload {
            Payload::DecisionTree { tree } => tree.scalar_leaf_value(tree.leaf(row)),
            Payload::Forest { trees } => forest_predict(trees, row),
            Payload::GradientBoostingRegressor {
                learning_rate,
                init_constant,
                trees,
                ..
            } => gbr_predict(*learning_rate, *init_constant, trees, row),
            Payload::AdaBoostRegressor { weights, trees } => ada_reg_predict(weights, trees, row),
            Payload::IsolationForest {
                trees,
                denominator,
                offset,
            } => {
                let decision = iso_score(trees, *denominator, row) - *offset;
                if decision < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!("classifier payloads are handled by class_index"),
        }
    }

    /// Decision values for a validated row; `out.len() == decision_width()`.
    fn decision_into(&self, row: &[f64], out: &mut [f64]) {
        match &self.model.payload {
            Payload::GradientBoostingClassifier {
                learning_rate,
                init_raw,
                stages,
                ..
            } => {
                if out.len() == 1 {
                    out[0] = gbc_binary_raw(*learning_rate, init_raw, stages, row);
                } else {
                    gbc_multi_raw_into(*learning_rate, init_raw, stages, row, out);
                }
            }
            Payload::AdaBoostClassifier { weights, trees } => {
                if out.len() == 1 {
                    out[0] = ada_binary_decision(weights, trees, row);
                } else {
                    ada_multi_decision_into(weights, trees, row, out);
                }
            }
            Payload::GradientBoostingRegressor {
                learning_rate,
                init_constant,
                trees,
                ..
            } => {
                out[0] = gbr_predict(*learning_rate, *init_constant, trees, row);
            }
            Payload::IsolationForest {
                trees,
                denominator,
                offset,
            } => {
                out[0] = iso_score(trees, *denominator, row) - *offset;
            }
            _ => unreachable!("decision_width checked that this kind has a decision function"),
        }
    }

    /// Probabilities for a validated row; `out.len() == proba_width()`.
    fn proba_into(&self, row: &[f64], out: &mut [f64]) {
        match &self.model.payload {
            Payload::DecisionTree { tree } if self.model.is_classifier() => {
                let leaf = tree.leaf(row);
                out.copy_from_slice(tree.leaf_values(leaf));
            }
            Payload::Forest { trees } if self.model.is_classifier() => {
                forest_proba_into(trees, row, out)
            }
            Payload::GradientBoostingClassifier {
                loss,
                learning_rate,
                init_raw,
                stages,
            } => gbc_proba_into(*loss, *learning_rate, init_raw, stages, row, out),
            Payload::AdaBoostClassifier { weights, trees } => {
                ada_proba_into(weights, trees, row, out)
            }
            _ => unreachable!("proba_width checked that this kind produces probabilities"),
        }
    }
}

// ---------------------------------------------------------------------------
// Tree evaluation (schema 4.1 / 4.2)
// ---------------------------------------------------------------------------

impl Tree {
    /// Walk from root 0 to a leaf, returning the leaf node index.
    ///
    /// Routing: `x32 = (f64)(f32)x`; NaN goes LEFT iff `missing_go_to_left`,
    /// otherwise LEFT iff `x32 <= threshold` (equality goes LEFT).
    #[inline]
    pub(crate) fn leaf(&self, row: &[f64]) -> usize {
        let mut index = 0usize;
        loop {
            // SAFETY: parse_tree validated every child index < nodes.len() and
            // that the structure is a single acyclic tree rooted at 0, so
            // `index` is always in bounds and the walk terminates at a leaf.
            let packed = unsafe { *self.nodes.get_unchecked(index) };
            let left = packed.left;
            let right = packed.right;
            if left == -1 && right == -1 {
                return index;
            }
            // SAFETY: parse_tree validated every internal-node split feature
            // to be < num_features (after estimator_features remapping) and
            // every public entry point validates row.len() == num_features.
            let value = unsafe { *row.get_unchecked(packed.split_index as usize) };
            let x32 = (value as f32) as f64;
            let go_left = if x32.is_nan() {
                packed.missing_go_left()
            } else {
                x32 <= packed.condition
            };
            index = if go_left {
                left as usize
            } else {
                right as usize
            };
        }
    }

    /// Row of leaf values at `leaf` (length `value_dim`).
    #[inline]
    pub(crate) fn leaf_values(&self, leaf: usize) -> &[f64] {
        debug_assert!(self.value_dim > 0);
        let start = leaf * self.value_dim;
        &self.values[start..start + self.value_dim]
    }

    /// Scalar leaf value (regression trees, `value_dim == 1`).
    #[inline]
    pub(crate) fn scalar_leaf_value(&self, leaf: usize) -> f64 {
        debug_assert_eq!(self.value_dim, 1);
        self.values[leaf]
    }
}

// ---------------------------------------------------------------------------
// Per-family math
// ---------------------------------------------------------------------------

/// Schema 4.5: sum per-tree probas in estimator order, then ONE divide.
fn forest_proba_into(trees: &[Tree], row: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for tree in trees {
        let leaf = tree.leaf(row);
        for (slot, &value) in out.iter_mut().zip(tree.leaf_values(leaf)) {
            *slot += value;
        }
    }
    let count = trees.len() as f64;
    for slot in out.iter_mut() {
        *slot /= count;
    }
}

/// Schema 4.5: sum per-tree predictions in estimator order, then divide.
fn forest_predict(trees: &[Tree], row: &[f64]) -> f64 {
    let mut sum = 0.0;
    for tree in trees {
        let leaf = tree.leaf(row);
        sum += tree.scalar_leaf_value(leaf);
    }
    sum / trees.len() as f64
}

/// Schema 4.6 binary raw score: `init_raw + sum over stages (lr * leaf_mean)`
/// (same accumulation for log_loss and exponential; the loss only changes the
/// init raw and the output link).
fn gbc_binary_raw(learning_rate: f64, init_raw: &[f64], stages: &[Vec<Tree>], row: &[f64]) -> f64 {
    let mut raw = init_raw[0];
    for stage in stages {
        let tree = &stage[0];
        let leaf = tree.leaf(row);
        raw += learning_rate * tree.scalar_leaf_value(leaf);
    }
    raw
}

/// Schema 4.6 multiclass raw scores: `raw_k = init_raw_k + sum over stages
/// (lr * leaf_mean_k)`, stage-major then class order.
fn gbc_multi_raw_into(
    learning_rate: f64,
    init_raw: &[f64],
    stages: &[Vec<Tree>],
    row: &[f64],
    out: &mut [f64],
) {
    out.copy_from_slice(init_raw);
    for stage in stages {
        for (class_index, tree) in stage.iter().enumerate() {
            let leaf = tree.leaf(row);
            out[class_index] += learning_rate * tree.scalar_leaf_value(leaf);
        }
    }
}

/// Schema 4.6 probabilities:
/// * log_loss binary: `[1 - expit(raw), expit(raw)]`;
/// * log_loss multiclass: max-shift softmax over raw;
/// * exponential binary: `[1 - expit(2 * raw), expit(2 * raw)]`.
fn gbc_proba_into(
    loss: GbcLoss,
    learning_rate: f64,
    init_raw: &[f64],
    stages: &[Vec<Tree>],
    row: &[f64],
    out: &mut [f64],
) {
    let k = out.len();
    match loss {
        GbcLoss::LogLoss if k == 2 => {
            let raw = gbc_binary_raw(learning_rate, init_raw, stages, row);
            let p1 = expit(raw);
            out[0] = 1.0 - p1;
            out[1] = p1;
        }
        GbcLoss::Exponential => {
            let raw = gbc_binary_raw(learning_rate, init_raw, stages, row);
            let p1 = expit(2.0 * raw);
            out[0] = 1.0 - p1;
            out[1] = p1;
        }
        GbcLoss::LogLoss => {
            gbc_multi_raw_into(learning_rate, init_raw, stages, row, out);
            softmax_into(out);
        }
    }
}

/// `expit(z) = 1 / (1 + exp(-z))`.
#[inline]
fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Max-shifted softmax over `values`, in place.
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

/// Schema 4.7: `raw = init_constant + sum over stages (lr * leaf_mean)`;
/// identity output, no clipping (all four losses share this path).
fn gbr_predict(learning_rate: f64, init_constant: f64, trees: &[Tree], row: &[f64]) -> f64 {
    let mut raw = init_constant;
    for tree in trees {
        let leaf = tree.leaf(row);
        raw += learning_rate * tree.scalar_leaf_value(leaf);
    }
    raw
}

/// Per-tree predicted class index for AdaBoost classifier trees: argmax-first
/// of the leaf class-proportion row (sklearn `estimator.predict`).
#[inline]
fn ada_tree_class(tree: &Tree, row: &[f64]) -> usize {
    let leaf = tree.leaf(row);
    argmax_first(tree.leaf_values(leaf))
}

/// Schema 4.8 binary decision, mirroring sklearn 1.7.2 op order exactly.
///
/// sklearn accumulates, per estimator, `+w` in the predicted class column and
/// `-1 / (K - 1) * w` in every other column; for K = 2 that is `-w`. Then
/// `pred /= norm; pred[:, 0] *= -1; return pred.sum(axis=1)`, i.e.
/// `d = (-(acc0 / norm)) + (acc1 / norm)` on the accumulated columns.
fn ada_binary_decision(weights: &[f64], trees: &[Tree], row: &[f64]) -> f64 {
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    for (tree, &weight) in trees.iter().zip(weights) {
        if ada_tree_class(tree, row) == 0 {
            acc0 += weight;
            acc1 -= weight;
        } else {
            acc1 += weight;
            acc0 -= weight;
        }
    }
    let norm: f64 = weights.iter().sum();
    let p0 = acc0 / norm;
    let p1 = acc1 / norm;
    -p0 + p1
}

/// Schema 4.8 multiclass decision: per estimator in order add `+w` to the
/// predicted class column and `-w / (K - 1)` to every other column, then
/// divide every column by `sum(weights)`.
fn ada_multi_decision_into(weights: &[f64], trees: &[Tree], row: &[f64], out: &mut [f64]) {
    let k = out.len();
    out.fill(0.0);
    let divisor = (k - 1) as f64;
    for (tree, &weight) in trees.iter().zip(weights) {
        let predicted = ada_tree_class(tree, row);
        // sklearn: `np.where(pred == classes, w, -1 / (K - 1) * w)`.
        let penalty = (-1.0 / divisor) * weight;
        for (class_index, slot) in out.iter_mut().enumerate() {
            if class_index == predicted {
                *slot += weight;
            } else {
                *slot += penalty;
            }
        }
    }
    let norm: f64 = weights.iter().sum();
    for slot in out.iter_mut() {
        *slot /= norm;
    }
}

/// Schema 4.8 probabilities: binary `softmax([-d, d] / 2)`, i.e.
/// `p1 = expit(d)` and `p0 = 1 - p1`; multiclass max-shift softmax over
/// `decision / (K - 1)`.
fn ada_proba_into(weights: &[f64], trees: &[Tree], row: &[f64], out: &mut [f64]) {
    let k = out.len();
    if k == 2 {
        let decision = ada_binary_decision(weights, trees, row);
        let p1 = expit(decision);
        out[0] = 1.0 - p1;
        out[1] = p1;
    } else {
        ada_multi_decision_into(weights, trees, row, out);
        let divisor = (k - 1) as f64;
        for slot in out.iter_mut() {
            *slot /= divisor;
        }
        softmax_into(out);
    }
}

/// Schema 4.9 weighted median: sort per-tree predictions by value (stable),
/// cumulative sum of weights in sorted order, first index with
/// `cumsum >= 0.5 * total weight` where total is the final cumulative sum
/// (sklearn `weight_cdf[:, -1]`).
fn ada_reg_predict(weights: &[f64], trees: &[Tree], row: &[f64]) -> f64 {
    let count = trees.len();
    let mut stack = [(0.0f64, 0.0f64); STACK_CLASSES];
    let mut heap: Vec<(f64, f64)> = Vec::new();
    let pairs: &mut [(f64, f64)] = if count <= STACK_CLASSES {
        &mut stack[..count]
    } else {
        heap.resize(count, (0.0, 0.0));
        heap.as_mut_slice()
    };
    for (index, (tree, &weight)) in trees.iter().zip(weights).enumerate() {
        let leaf = tree.leaf(row);
        pairs[index] = (tree.scalar_leaf_value(leaf), weight);
    }
    // Leaf values are validated finite, so total_cmp is a total order; the
    // sort is stable (value-stable tie handling).
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pairs.iter().fold(0.0, |acc, pair| acc + pair.1);
    let threshold = 0.5 * total;
    let mut cumsum = 0.0;
    for &(prediction, weight) in pairs.iter() {
        cumsum += weight;
        if cumsum >= threshold {
            return prediction;
        }
    }
    // Unreachable for validated positive finite weights (the final cumsum
    // equals `total >= 0.5 * total`); keep a safe fallback.
    pairs.last().map_or(0.0, |pair| pair.0)
}

/// Schema 4.10: per estimator (in order) walk to a leaf and read
/// `iso_depth_term`; `score_samples = -(2 ^ (-(sum_t / denominator)))`.
fn iso_score(trees: &[Tree], denominator: f64, row: &[f64]) -> f64 {
    let mut sum_t = 0.0;
    for tree in trees {
        let leaf = tree.leaf(row);
        let term = tree
            .iso_depth_term
            .as_ref()
            .expect("isolation_forest trees always carry iso_depth_term")[leaf];
        sum_t += term;
    }
    -(2.0f64.powf(-(sum_t / denominator)))
}

// ---------------------------------------------------------------------------
// Small shared helpers
// ---------------------------------------------------------------------------

/// First index holding the maximum value (argmax-first, ties keep the lowest
/// index).
#[inline]
fn argmax_first(values: &[f64]) -> usize {
    debug_assert!(!values.is_empty());
    let mut best_index = 0usize;
    let mut best_value = values[0];
    for (index, &value) in values.iter().enumerate().skip(1) {
        if value > best_value {
            best_value = value;
            best_index = index;
        }
    }
    best_index
}

#[inline]
fn numeric_label(label: &ClassLabel) -> f64 {
    label
        .as_f64()
        .expect("numeric labels are validated before evaluation")
}

#[inline]
fn scratch<'a>(
    stack: &'a mut [f64; STACK_CLASSES],
    heap: &'a mut Vec<f64>,
    len: usize,
) -> &'a mut [f64] {
    if len <= STACK_CLASSES {
        &mut stack[..len]
    } else {
        heap.resize(len, 0.0);
        heap.as_mut_slice()
    }
}

fn unsupported(method: &str, model: &Model) -> Error {
    Error::InvalidInput(format!(
        "{method} is not supported for model kind `{}`",
        model.kind.as_str()
    ))
}

fn output_slot(out: &mut [f64], width: usize) -> Result<&mut [f64]> {
    if out.len() < width {
        return Err(Error::InvalidInput(format!(
            "output buffer has {} values but model produces {width}",
            out.len()
        )));
    }
    Ok(&mut out[..width])
}
