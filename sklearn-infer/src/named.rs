//! Named-feature prediction API.
//!
//! Models exported with `feature_names` expose them via
//! [`Model::feature_names`]; the `*_named` predictor methods accept
//! `(name, value)` pairs in any order, resolve them against that layout, and
//! delegate to the positional prediction methods so f32 quantization,
//! missing-value routing, and input validation are identical to positional
//! prediction.
//!
//! Each model feature absent from the pairs is filled with an explicit `NaN`
//! (the sibling `named.rs` convention). For the tree / forest / isolation
//! kinds that routes through `missing_go_to_left` exactly like a positional
//! `NaN`; for kinds that reject missing values (gradient boosting, AdaBoost)
//! the delegated call returns [`Error::InvalidInput`].

use crate::{ClassLabel, Error, Predictor, Result};

impl<'m> Predictor<'m> {
    /// Resolve `(name, value)` pairs to a positional row of
    /// `model.num_features()` values, filling absent names with `NaN`.
    fn resolve_named(&self, features: &[(&str, f64)]) -> Result<Vec<f64>> {
        let names = self.model().feature_names();
        if names.is_empty() {
            return Err(Error::InvalidInput(
                "this model has no feature names; named prediction requires feature_names"
                    .to_string(),
            ));
        }
        let mut row = vec![f64::NAN; names.len()];
        let mut seen = vec![false; names.len()];
        for &(name, value) in features {
            let index = names
                .iter()
                .position(|existing| existing == name)
                .ok_or_else(|| Error::InvalidInput(format!("unknown feature name `{name}`")))?;
            if seen[index] {
                return Err(Error::InvalidInput(format!(
                    "duplicate feature name `{name}`"
                )));
            }
            seen[index] = true;
            row[index] = value;
        }
        Ok(row)
    }

    /// Predict a single row whose values are keyed by feature name.
    ///
    /// Pairs may be in any order; each model feature absent from `features`
    /// is treated as an explicit `NaN`. Returns the same value as
    /// [`Predictor::predict_one`] on the resolved positional row.
    ///
    /// Returns [`Error::InvalidInput`] when the model has no feature names, a
    /// pair references an unknown name, a name is repeated, or the delegated
    /// positional prediction rejects the resolved row (e.g. absent features
    /// become `NaN`, which gradient boosting / AdaBoost models reject).
    pub fn predict_one_named(&self, features: &[(&str, f64)]) -> Result<f64> {
        let row = self.resolve_named(features)?;
        self.predict_one(&row)
    }

    /// Predict the class label of a single named row, preserving the label
    /// exactly as stored in `classes`. Ordering, absent-name and error
    /// semantics match [`Predictor::predict_one_named`].
    pub fn predict_one_label_named(&self, features: &[(&str, f64)]) -> Result<ClassLabel> {
        let row = self.resolve_named(features)?;
        self.predict_one_label(&row)
    }

    /// Predict class probabilities of a single named row, in `classes` order.
    /// Ordering, absent-name and error semantics match
    /// [`Predictor::predict_one_named`].
    pub fn predict_proba_one_named(&self, features: &[(&str, f64)]) -> Result<Vec<f64>> {
        let row = self.resolve_named(features)?;
        self.predict_proba_one(&row)
    }

    /// Decision function of a single named row. Ordering, absent-name and
    /// error semantics match [`Predictor::predict_one_named`].
    pub fn decision_function_one_named(&self, features: &[(&str, f64)]) -> Result<Vec<f64>> {
        let row = self.resolve_named(features)?;
        self.decision_function_one(&row)
    }

    /// Anomaly score of a single named row (isolation_forest only).
    /// Ordering, absent-name and error semantics match
    /// [`Predictor::predict_one_named`].
    pub fn score_samples_one_named(&self, features: &[(&str, f64)]) -> Result<f64> {
        let row = self.resolve_named(features)?;
        self.score_samples_one(&row)
    }
}
