//! Named-feature prediction API.
//!
//! Models trained with feature names expose them via
//! [`Model::feature_names`]; [`Predictor::predict_one_named`] and
//! [`Predictor::predict_one_multi_named`] accept `(name, value)` pairs in any
//! order, resolve them against that layout, and delegate to the positional
//! prediction methods so f32 quantization and missing-value routing are
//! identical to positional prediction.

use crate::{Error, Model, Predictor, Result};

impl Model {
    /// Feature names as stored in `learner.feature_names`.
    ///
    /// Empty when the model was saved without feature names; the named
    /// prediction methods reject such models with [`Error::InvalidInput`].
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }
}

impl<'m> Predictor<'m> {
    /// Resolve `(name, value)` pairs to a positional row of
    /// `model.num_features()` values, filling absent names with `NaN`.
    fn resolve_named(&self, features: &[(&str, f64)]) -> Result<Vec<f64>> {
        let names = self.model.feature_names();
        if names.is_empty() {
            return Err(Error::InvalidInput(
                "this model has no feature names; named prediction requires learner.feature_names"
                    .to_string(),
            ));
        }
        let mut row = vec![f64::NAN; names.len()];
        let mut seen = vec![false; names.len()];
        for (name, value) in features {
            let idx = names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| Error::InvalidInput(format!("unknown feature name `{name}`")))?;
            if seen[idx] {
                return Err(Error::InvalidInput(format!(
                    "duplicate feature name `{name}`"
                )));
            }
            seen[idx] = true;
            row[idx] = *value;
        }
        Ok(row)
    }

    /// Predict a single row whose values are keyed by feature name.
    ///
    /// Pairs may be in any order; each model feature absent from `features`
    /// is treated as an explicit `NaN` (missing-value routing via the tree's
    /// `default_left` flags). For `reg:squarederror` this returns the raw
    /// margin; for `binary:logistic` the probability. Like
    /// [`Predictor::predict_one`], it returns [`Error::InvalidInput`] for
    /// `multi:softprob` models (use [`Predictor::predict_one_multi_named`]
    /// there).
    ///
    /// Returns [`Error::InvalidInput`] when the model has no feature names,
    /// a pair references an unknown name, or a name is repeated.
    pub fn predict_one_named(&self, features: &[(&str, f64)]) -> Result<f64> {
        let row = self.resolve_named(features)?;
        self.predict_one(&row)
    }

    /// Predict a single named row of a multi-output model: one value per
    /// output (`num_classes()` probabilities for `multi:softprob`).
    ///
    /// Ordering, absent-name and error semantics are the same as
    /// [`Predictor::predict_one_named`].
    pub fn predict_one_multi_named(&self, features: &[(&str, f64)]) -> Result<Vec<f64>> {
        let row = self.resolve_named(features)?;
        self.predict_one_multi(&row)
    }
}
