//! Pure-Rust scikit-learn inference.
//!
//! Loads models exported to the frozen `sklearn-infer/1` JSON schema (see
//! `schema.md`) and predicts without Python or scikit-learn at runtime.
//! Training stays in Python; this crate only evaluates the exported tree
//! ensembles.
//!
//! # Supported kinds
//!
//! * `decision_tree` - classification (class proportions) and regression.
//! * `random_forest`, `extra_trees` - classification and regression.
//! * `gradient_boosting_classifier` - `log_loss` binary / multiclass and
//!   `exponential` binary.
//! * `gradient_boosting_regressor` - `squared` / `absolute` / `huber` /
//!   `quantile` (raw identity output).
//! * `adaboost_classifier` - SAMME binary and multiclass.
//! * `adaboost_regressor` - weighted median.
//! * `isolation_forest` - `score_samples`, `decision_function`, `predict`.
//!
//! # API
//!
//! * [`Model::from_json`] / [`Model::from_file`] parse and validate a model.
//!   Structural refusals and unsupported estimators (HistGradientBoosting*,
//!   Bagging/Stacking/Voting wrappers, unknown kinds) are
//!   [`Error::InvalidModel`] with actionable guidance.
//! * [`Predictor`] exposes `predict_one` / `predict_batch` /
//!   `predict_batch_into` plus `predict_one_label`, `predict_proba_*`,
//!   `decision_function_*` and `score_samples_*` as applicable to the kind.
//!   The `*_into` variants write into caller-provided flat buffers without
//!   allocating on the hot path.
//! * Models with `feature_names` also accept `(name, value)` pairs through
//!   the `*_named` methods (unknown name -> [`Error::InvalidInput`], absent
//!   name -> `NaN`).
//! * The optional `parallel` cargo feature (OFF by default) evaluates batch
//!   rows with rayon, bit-identical to the sequential path.
//!
//! # Float fidelity and tree semantics
//!
//! Evaluation follows sections 4.1-4.10 of the schema exactly:
//!
//! * Every input cell is cast to `f32` and widened back to `f64` before
//!   routing (`x32 = (f64)(f32)x`); split thresholds stay unquantized `f64`.
//! * Routing: NaN goes LEFT iff `missing_go_to_left`, otherwise LEFT iff
//!   `x32 <= threshold` (equality goes LEFT).
//! * NaN is accepted only by trees, forests and isolation forests; infinities
//!   are accepted only by isolation forests. Everything else is
//!   [`Error::InvalidInput`].
//!
//! # Example
//!
//! A single-split decision tree classifier: `f0 <= 0.5` goes left with class
//! proportions `[0.75, 0.25]`, otherwise right with `[0.2, 0.8]`. The row
//! `[0.5]` ties on the threshold and therefore goes left.
//!
//! ```
//! use sklearn_infer::{Model, Predictor};
//!
//! let json = r#"{
//!   "format": "sklearn-infer/1",
//!   "kind": "decision_tree",
//!   "task": "classification",
//!   "n_features": 1,
//!   "feature_names": null,
//!   "classes": [0, 1],
//!   "tree": {
//!     "left": [1, -1, -1],
//!     "right": [2, -1, -1],
//!     "feature": [0, -1, -1],
//!     "threshold": [0.5, -2.0, -2.0],
//!     "missing_go_to_left": [false, false, false],
//!     "values": [[0.0, 0.0], [0.75, 0.25], [0.2, 0.8]]
//!   }
//! }"#;
//!
//! let model = Model::from_json(json)?;
//! let predictor = Predictor::new(&model);
//! assert_eq!(predictor.predict_one(&[0.5])?, 0.0);
//! assert_eq!(predictor.predict_proba_one(&[0.5])?, vec![0.75, 0.25]);
//! assert_eq!(predictor.predict_one(&[1.0])?, 1.0);
//! assert_eq!(predictor.predict_proba_one(&[1.0])?, vec![0.2, 0.8]);
//! # Ok::<(), sklearn_infer::Error>(())
//! ```
//!
//! For models on disk use [`Model::from_file`]:
//!
//! ```no_run
//! use sklearn_infer::{Model, Predictor};
//!
//! let model = Model::from_file("model.json")?;
//! let predictor = Predictor::new(&model);
//! let out = predictor.predict_one(&[0.25])?;
//! # Ok::<(), sklearn_infer::Error>(())
//! ```

#[cfg(test)]
mod tests;

pub mod error;
pub mod model;
mod named;
pub mod predict;

pub use error::{Error, Result};
pub use model::{ClassLabel, Kind, Model, Task};
pub use predict::Predictor;
