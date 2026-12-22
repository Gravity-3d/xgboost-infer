//! Prediction engine for parsed CatBoost oblivious trees.

use crate::model::{Feature, NanTreatment, ObjectiveKind, Split, Tree};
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
        self.predict_one_multi(row)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::InvalidInput("model produced no output".to_string()))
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
        if row.len() != self.model.num_features {
            return Err(Error::InvalidInput(format!(
                "row has {} features but model expects {}",
                row.len(),
                self.model.num_features
            )));
        }

        let dim = self.model.num_classes;
        let mut acc = vec![0.0; dim];
        for tree in &self.model.trees {
            let leaf = self.leaf_index(tree, row)?;
            if dim == 1 {
                let value = *tree.leaf_values.get(leaf).ok_or_else(evaluation_error)?;
                acc[0] += value;
            } else {
                let base = leaf.checked_mul(dim).ok_or_else(evaluation_error)?;
                for (class_index, slot) in acc.iter_mut().enumerate() {
                    let offset = base.checked_add(class_index).ok_or_else(evaluation_error)?;
                    let value = *tree.leaf_values.get(offset).ok_or_else(evaluation_error)?;
                    *slot += value;
                }
            }
        }

        let scale = self.model.scale;
        let raw: Vec<f64> = acc
            .iter()
            .enumerate()
            .map(|(class_index, &value)| {
                scale * value + self.model.bias.get(class_index).copied().unwrap_or(0.0)
            })
            .collect();

        match self.model.objective_kind {
            ObjectiveKind::Rmse => Ok(vec![raw[0]]),
            ObjectiveKind::Logloss => Ok(vec![1.0 / (1.0 + (-raw[0]).exp())]),
            ObjectiveKind::MultiClass => Ok(softmax(&raw)),
        }
    }

    /// Predict a batch of rows; each output row is the result of
    /// [`Predictor::predict_one_multi`] in input order (scalar models produce
    /// one element per row, multiclass models produce `num_classes()` elements).
    ///
    /// Returns [`Error::InvalidInput`] if any row has the wrong width.
    pub fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(self.predict_one_multi(row)?);
        }
        Ok(out)
    }

    fn leaf_index(&self, tree: &Tree, row: &[f64]) -> Result<usize> {
        let mut index = 0usize;
        for (level, split) in tree.splits.iter().enumerate() {
            let feature = self
                .model
                .features
                .get(split.feature)
                .ok_or_else(evaluation_error)?;
            let value = *row
                .get(feature.flat_feature_index)
                .ok_or_else(evaluation_error)?;
            if feature_bit(feature, split, value) {
                let shift = u32::try_from(level).map_err(|_| evaluation_error())?;
                let bit = 1usize.checked_shl(shift).ok_or_else(evaluation_error)?;
                index |= bit;
            }
        }
        Ok(index)
    }
}

fn evaluation_error() -> Error {
    Error::InvalidModel("tree evaluation failed; model failed validation".to_string())
}

/// Bit for one oblivious split: strict `>` after f32 quantization for numeric
/// inputs, and treatment-dependent routing for NaN.
fn feature_bit(feature: &Feature, split: &Split, value: f64) -> bool {
    if value.is_nan() {
        feature.nan_treatment == NanTreatment::True
    } else {
        // libcatboost quantizes input features to f32 before comparing with
        // f32-representable borders; equality yields bit 0 (strict `>`).
        ((value as f32) as f64) > split.border
    }
}

fn softmax(margins: &[f64]) -> Vec<f64> {
    let max = margins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = margins.iter().map(|margin| (margin - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|value| value / sum).collect()
}
