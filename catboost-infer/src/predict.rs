//! Prediction engine for parsed CatBoost oblivious trees.

use crate::model::{ObjectiveKind, Tree};
use crate::{Error, Model, Result};

/// Evaluates a [`Model`] against feature rows.
///
/// Feature values are quantized to `f32` before the strict `>` border
/// comparison, matching libcatboost; leaf accumulation, scaling, bias, and
/// objective transforms are evaluated in `f64`.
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
    /// `RMSE` returns the raw scaled margin (plus bias) and `Logloss` returns
    /// the probability of the second class name from `class_params`. `MultiClass`
    /// models are not scalar; use [`Predictor::predict_one_multi`] instead (this
    /// method returns [`Error::InvalidInput`] for them).
    ///
    /// Returns [`Error::InvalidInput`] when `row.len()` does not match the
    /// model's feature count.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        if self.model.objective_kind == ObjectiveKind::MultiClass {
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
    /// * `RMSE`: one raw scaled margin plus bias;
    /// * `Logloss`: one probability (`1 / (1 + exp(-raw))`);
    /// * `MultiClass`: `num_classes()` softmax probabilities in
    ///   `class_params.class_names` order.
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
    /// Writes `num_classes()` values (`1` for `RMSE`/`Logloss`,
    /// `num_classes()` softmax probabilities for `MultiClass`) without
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
        let dim = self.model.num_classes;
        if out.len() < dim {
            return Err(Error::InvalidInput(format!(
                "output buffer has {} values but model produces {}",
                out.len(),
                dim
            )));
        }
        let out = &mut out[..dim];
        out.fill(0.0);

        for tree in &self.model.trees {
            let leaf = self.leaf_index(tree, row)?;
            if dim == 1 {
                // SAFETY: parse_tree validated leaf_values.len() == 2^depth
                // (for dim 1), depth is validated <= 63 and checked_leaf_count
                // requires depth < usize::BITS, and leaf_index only sets bits
                // 0..depth-1, so leaf < 2^depth and is in bounds.
                out[0] += unsafe { *tree.leaf_values.get_unchecked(leaf) };
            } else {
                let base = leaf * dim;
                // SAFETY: leaf < 2^depth and parse_tree validated
                // leaf_values.len() == 2^depth * dim, so base + class_index
                // <= (2^depth - 1) * dim + (dim - 1) < leaf_values.len().
                // base cannot overflow usize because the validated vector
                // length fits usize and leaf * dim < leaf_values.len().
                for (class_index, slot) in out.iter_mut().enumerate() {
                    *slot += unsafe { *tree.leaf_values.get_unchecked(base + class_index) };
                }
            }
        }

        let scale = self.model.scale;
        let bias = &self.model.bias;
        for (class_index, slot) in out.iter_mut().enumerate() {
            *slot = scale * *slot + bias.get(class_index).copied().unwrap_or(0.0);
        }

        match self.model.objective_kind {
            ObjectiveKind::Rmse => {}
            ObjectiveKind::Logloss => {
                out[0] = 1.0 / (1.0 + (-out[0]).exp());
            }
            ObjectiveKind::MultiClass => softmax_into(out),
        }
        Ok(dim)
    }

    /// Predict a batch of rows; each output row is the result of
    /// [`Predictor::predict_one_multi`] in input order (scalar models produce
    /// one element per row, multiclass models produce `num_classes()` elements).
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

    #[inline]
    fn leaf_index(&self, tree: &Tree, row: &[f64]) -> Result<usize> {
        let mut index = 0usize;
        let mut bit = 1usize;
        for split in &tree.splits {
            let feature = split.feature as usize;
            // SAFETY: parse_tree resolved every split to a flat feature index
            // that is less than num_features (flat indices are a permutation of
            // 0..num_features for numeric-only models), and every public entry
            // point validates row.len() == num_features before evaluation.
            let value = unsafe { *row.get_unchecked(feature) };
            let go_right = if value.is_nan() {
                split.nan_routes_true()
            } else {
                // libcatboost quantizes input features to f32 before comparing
                // with f32-representable borders; equality yields bit 0
                // (strict `>`).
                ((value as f32) as f64) > split.border
            };
            if go_right {
                index |= bit;
            }
            // SAFETY: parse_tree rejects depth > 63 and checked_leaf_count
            // rejects depth >= usize::BITS, so `bit` starts at 1 and shifts
            // exactly depth times without overflowing usize.
            bit <<= 1;
        }
        Ok(index)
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
