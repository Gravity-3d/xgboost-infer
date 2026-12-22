//! Prediction engine.

use crate::Model;

/// Evaluates a [`Model`] against feature rows.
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
    pub fn predict_one(&self, _row: &[f64]) -> crate::Result<f64> {
        let _ = self.model;
        todo!("swarm build: implement tree evaluation + objective transforms")
    }
}
