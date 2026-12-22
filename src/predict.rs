//! Prediction engine.

use crate::model::ObjectiveKind;
use crate::{Error, Model, Result};

/// Number of values kept in the per-row stack buffer. Wider rows use the
/// heap fallback without changing their quantization.
const STACK_VALUES: usize = 128;

/// A small stack buffer with a heap fallback for wide inputs.
struct F64Buffer {
    stack: [f64; STACK_VALUES],
    heap: Option<Vec<f64>>,
    len: usize,
}

impl F64Buffer {
    fn new(len: usize) -> Self {
        let heap = if len > STACK_VALUES {
            Some(Vec::with_capacity(len))
        } else {
            None
        };
        F64Buffer {
            stack: [0.0; STACK_VALUES],
            heap,
            len,
        }
    }

    fn from_quantized_row(row: &[f64]) -> Self {
        let mut buffer = Self::new(row.len());
        match buffer.heap.as_mut() {
            Some(values) => values.extend(row.iter().map(|&value| (value as f32) as f64)),
            None => {
                for (destination, source) in buffer.stack.iter_mut().zip(row.iter()) {
                    *destination = (*source as f32) as f64;
                }
            }
        }
        buffer
    }

    fn from_slice(source: &[f64]) -> Self {
        let mut buffer = Self::new(source.len());
        match buffer.heap.as_mut() {
            Some(values) => values.extend_from_slice(source),
            None => buffer.stack[..source.len()].copy_from_slice(source),
        }
        buffer
    }

    fn as_slice(&self) -> &[f64] {
        match &self.heap {
            Some(values) => values.as_slice(),
            None => &self.stack[..self.len],
        }
    }

    fn as_mut_slice(&mut self) -> &mut [f64] {
        match self.heap.as_mut() {
            Some(values) => values.as_mut_slice(),
            None => &mut self.stack[..self.len],
        }
    }
}

/// Evaluates a [`Model`] against feature rows.
///
/// Feature values are quantized to `f32` precision before comparisons, and
/// thresholds/leaf values are similarly quantized at parse time, matching
/// libxgboost's internal `DMatrix` representation.
#[derive(Debug, Clone)]
pub struct Predictor<'m> {
    pub(crate) model: &'m Model,
}

impl<'m> Predictor<'m> {
    /// Create a predictor for `model`.
    pub fn new(model: &'m Model) -> Self {
        Predictor { model }
    }

    /// Predict a single row of `model.num_features()` values.
    ///
    /// For `reg:squarederror` this returns the raw margin (base margin plus
    /// the sum of leaf values); for `binary:logistic` it returns the
    /// probability `1 / (1 + exp(-margin))`. Multi-class `multi:softprob`
    /// models are not scalar; use [`Predictor::predict_one_multi`] instead
    /// (this method returns [`Error::InvalidInput`] for them).
    ///
    /// Returns [`Error::InvalidInput`] when `row.len()` does not match the
    /// model's feature count.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        if self.model.objective_kind == ObjectiveKind::MultiSoftprob {
            return Err(Error::InvalidInput(
                "predict_one is not supported for multi:softprob models; use predict_one_multi"
                    .to_string(),
            ));
        }
        let mut out = [0.0; 1];
        self.predict_one_into(row, &mut out)?;
        Ok(out[0])
    }

    /// Predict a single row, returning one value per output:
    ///
    /// * `reg:squarederror`: one raw margin;
    /// * `binary:logistic`: one probability;
    /// * `multi:softprob`: `num_classes()` probabilities summing to 1.
    ///
    /// Returns [`Error::InvalidInput`] when `row.len()` does not match the
    /// model's feature count.
    pub fn predict_one_multi(&self, row: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.output_len()];
        self.predict_one_into(row, &mut out)?;
        Ok(out)
    }

    /// Predict one row into a caller-provided output slice.
    ///
    /// Regression and binary objectives write one value; `multi:softprob`
    /// writes `num_classes()` values. The returned count is the number of
    /// values written. Any remaining capacity in `out` is left untouched.
    ///
    /// Returns [`Error::InvalidInput`] for a wrong row width or when `out` is
    /// too small for the objective's output shape.
    pub fn predict_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize> {
        self.validate_row(row)?;
        check_output_len(out.len(), self.output_len())?;
        Ok(self.predict_one_into_impl(row, out))
    }

    /// Predict a batch of rows; each output row is the result of
    /// [`Predictor::predict_one_multi`] in input order.
    ///
    /// Returns [`Error::InvalidInput`] if any row has the wrong width.
    pub fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        // Validate sequentially before any parallel tree walks so the first
        // bad row has exactly the same error as sequential prediction.
        self.validate_rows(rows)?;
        let width = self.output_len();
        let mut out: Vec<Vec<f64>> = rows.iter().map(|_| vec![0.0; width]).collect();

        #[cfg(not(feature = "parallel"))]
        {
            for (row, output) in rows.iter().zip(out.iter_mut()) {
                self.predict_one_into(row, output)?;
            }
        }
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            rows.par_iter()
                .zip(out.par_iter_mut())
                .try_for_each(|(row, output)| {
                    self.predict_one_into(row, output.as_mut_slice())
                        .map(|_| ())
                })?;
        }
        Ok(out)
    }

    /// Predict a batch into a flat, row-major output slice.
    ///
    /// Each input row contributes one value for regression/binary objectives
    /// or `num_classes()` values for `multi:softprob`. The returned count is
    /// the total number of values written. Row widths and output capacity are
    /// validated sequentially before any tree walk, preserving the first-bad-row
    /// error semantics even when the `parallel` feature is enabled.
    pub fn predict_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize> {
        self.validate_rows(rows)?;
        let width = self.output_len();
        let total = rows
            .len()
            .checked_mul(width)
            .ok_or_else(|| Error::InvalidInput("batch output size overflow".to_string()))?;
        check_output_len(out.len(), total)?;
        let out = &mut out[..total];

        #[cfg(not(feature = "parallel"))]
        {
            for (row, output) in rows.iter().zip(out.chunks_mut(width)) {
                self.predict_one_into(row, output)?;
            }
        }
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            rows.par_iter()
                .zip(out.par_chunks_mut(width))
                .try_for_each(|(row, output)| self.predict_one_into(row, output).map(|_| ()))?;
        }
        Ok(total)
    }

    fn output_len(&self) -> usize {
        match self.model.objective_kind {
            ObjectiveKind::MultiSoftprob => self.model.num_classes,
            ObjectiveKind::RegSquarederror | ObjectiveKind::BinaryLogistic => 1,
        }
    }

    fn validate_row(&self, row: &[f64]) -> Result<()> {
        if row.len() != self.model.num_features {
            return Err(Error::InvalidInput(format!(
                "row has {} features but model expects {}",
                row.len(),
                self.model.num_features
            )));
        }
        Ok(())
    }

    fn validate_rows(&self, rows: &[&[f64]]) -> Result<()> {
        for row in rows.iter().copied() {
            self.validate_row(row)?;
        }
        Ok(())
    }

    /// Compute one prediction after the public into-API has validated the
    /// row and output shape. This is shared by all allocating and flat batch
    /// entry points, so their floating-point operation order is identical.
    fn predict_one_into_impl(&self, row: &[f64], out: &mut [f64]) -> usize {
        let quantized = F64Buffer::from_quantized_row(row);
        let quantized_row = quantized.as_slice();

        match self.model.objective_kind {
            ObjectiveKind::RegSquarederror => {
                let margin = self.model.base_margins[0] + self.sum_trees(quantized_row);
                out[0] = margin;
                1
            }
            ObjectiveKind::BinaryLogistic => {
                let margin = self.model.base_margins[0] + self.sum_trees(quantized_row);
                out[0] = sigmoid(margin);
                1
            }
            ObjectiveKind::MultiSoftprob => {
                let mut margins = F64Buffer::from_slice(&self.model.base_margins);
                {
                    let margins_mut = margins.as_mut_slice();
                    for (i, tree) in self.model.trees.iter().enumerate() {
                        let leaf = tree.predict(quantized_row);
                        let contribution = match &self.model.tree_weights {
                            Some(weights) => weights[i] * leaf,
                            None => leaf,
                        };
                        // parse validates class_id < num_classes == margins.len()
                        margins_mut[tree.class_id()] += contribution;
                    }
                }
                softmax_into(margins.as_slice(), out);
                self.model.num_classes
            }
        }
    }

    fn sum_trees(&self, quantized_row: &[f64]) -> f64 {
        let mut sum = 0.0;
        match &self.model.tree_weights {
            // Plain gbtree / rf: sum every tree once, preserving the exact
            // floating-point accumulation order.
            None => {
                for tree in &self.model.trees {
                    sum += tree.predict(quantized_row);
                }
            }
            // dart: each tree contribution is scaled by its weight_drop entry.
            Some(weights) => {
                for (tree, weight) in self.model.trees.iter().zip(weights.iter()) {
                    sum += weight * tree.predict(quantized_row);
                }
            }
        }
        sum
    }
}

fn check_output_len(actual: usize, needed: usize) -> Result<()> {
    if actual < needed {
        return Err(Error::InvalidInput(format!(
            "output buffer too small: got {actual}, expected at least {needed}"
        )));
    }
    Ok(())
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Write softmax probabilities without allocating an intermediate `exp` Vec.
/// The three phases intentionally match the original implementation: max
/// subtraction and exp in index order, then an index-ordered sum, then divide.
fn softmax_into(margins: &[f64], out: &mut [f64]) {
    let out = &mut out[..margins.len()];
    let max = margins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (margin, value) in margins.iter().zip(out.iter_mut()) {
        *value = (*margin - max).exp();
    }
    let sum: f64 = out.iter().sum();
    for value in out.iter_mut() {
        *value /= sum;
    }
}
