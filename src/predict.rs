//! Prediction engine.

use crate::model::ObjectiveKind;
use crate::{Error, Model, Result};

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
        let out = self.predict_one_multi(row)?;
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
        if row.len() != self.model.num_features {
            return Err(Error::InvalidInput(format!(
                "row has {} features but model expects {}",
                row.len(),
                self.model.num_features
            )));
        }

        let quantized: Vec<f64> = row.iter().map(|&v| (v as f32) as f64).collect();

        match self.model.objective_kind {
            ObjectiveKind::RegSquarederror => {
                let margin = self.model.base_margins[0] + self.sum_trees(&quantized);
                Ok(vec![margin])
            }
            ObjectiveKind::BinaryLogistic => {
                let margin = self.model.base_margins[0] + self.sum_trees(&quantized);
                Ok(vec![sigmoid(margin)])
            }
            ObjectiveKind::MultiSoftprob => {
                let mut margins = self.model.base_margins.clone();
                for (i, tree) in self.model.trees.iter().enumerate() {
                    let leaf = tree.predict(&quantized);
                    let contribution = match &self.model.tree_weights {
                        Some(weights) => weights[i] * leaf,
                        None => leaf,
                    };
                    // parse validates class_id < num_classes == margins.len()
                    margins[tree.class_id()] += contribution;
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
    let exp: Vec<f64> = margins.iter().map(|m| (m - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}
