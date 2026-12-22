//! Pure-Rust LightGBM inference.
//!
//! Loads the text model dump produced by LightGBM `Booster.save_model()` /
//! `model_to_string()` and predicts without linking `lib_lightgbm` (C++) or
//! using any runtime crate dependencies. Training stays in Python/C++; this
//! crate only evaluates serialized trees.
//!
//! # Supported objectives
//!
//! * `regression` - the raw sum of tree leaf values.
//! * `binary` - the sigmoid of the summed margin.
//! * `multiclass` - per-class softmax probabilities (use
//!   [`Predictor::predict_one_multi`]; [`Predictor::predict_one`] returns
//!   [`Err`](error::Error::InvalidInput) for multiclass models).
//!
//! Other objective names are rejected at parse time with a descriptive
//! [`Error`] rather than silently guessing semantics. Early-stopped models
//! need no special handling: the saved file already contains the trees to
//! evaluate.
//!
//! # Float fidelity and tree semantics
//!
//! LightGBM text-v4 representation is evaluated end to end in `f64`; there
//! is no float32 quantization of features, thresholds, or leaf values.
//! Numerical splits use LightGBM non-strict `<=` comparison (including its
//! negative zero-bin strict-comparison exception), missing-value flags, and
//! categorical bitsets are supported. Malformed models and incorrectly shaped
//! input rows return [`Error`] instead of panicking.
//!
//! # Example
//!
//! A minimal single-tree regression model splits `f0 <= 0.5` (left leaf
//! `-1.0`, right leaf `2.0`). The row `[0.25]` falls left:
//!
//! ```
//! use lightgbm_infer::{Model, Predictor};
//!
//! let text = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nobjective=regression\n\nTree=0\nnum_leaves=2\nsplit_feature=0\nthreshold=0.5\ndecision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=-1 2\n";
//! let model = Model::from_str(text)?;
//! let predictor = Predictor::new(&model);
//! let out = predictor.predict_one(&[0.25])?;
//! assert_eq!(out, -1.0);
//! # Ok::<(), lightgbm_infer::Error>(())
//! ```
//!
//! For models on disk use [`Model::from_file`]:
//!
//! ```no_run
//! use lightgbm_infer::{Model, Predictor};
//!
//! let model = Model::from_file("model.txt")?;
//! let predictor = Predictor::new(&model);
//! let out = predictor.predict_one(&[0.25])?;
//! # Ok::<(), lightgbm_infer::Error>(())
//! ```

#[cfg(test)]
mod tests;

pub mod error;
pub mod model;
pub mod predict;

pub use error::{Error, Result};
pub use model::Model;
pub use predict::Predictor;
