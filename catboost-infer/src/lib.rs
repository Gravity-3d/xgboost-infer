//! Pure-Rust CatBoost inference.
//!
//! Loads a CatBoost model exported with
//! `model.save_model(path, format="json")` and predicts without linking
//! `libcatboost` (C++). Training stays in Python/C++; this crate only evaluates
//! serialized oblivious trees.
//!
//! # Supported objectives
//!
//! * `RMSE` - raw `scale * sum(leaf_values) + bias`.
//! * `Logloss` - `1 / (1 + exp(-raw))`, i.e. the probability of the second
//!   class name in `model_info.class_params.class_names`.
//! * `MultiClass` - per-class softmax probabilities (use
//!   [`Predictor::predict_one_multi`]; [`Predictor::predict_one`] returns
//!   [`Err`](error::Error::InvalidInput) for multiclass models).
//!
//! Other objective names are rejected at parse time with a descriptive
//! [`Error`] rather than silently guessing semantics.
//!
//! # Float fidelity and tree semantics
//!
//! Evaluation matches libcatboost 1.2.10:
//!
//! * Oblivious-tree leaf indices are built LSB-first over the `splits` array:
//!   level `i` contributes `bit << i`.
//! * Every numeric split is a strict `>` test on the input feature after it
//!   has been quantized to `f32` (`row[j] as f32` compared against an
//!   f32-representable border), so a value equal to the border yields bit 0.
//!   Infinities keep their IEEE meaning; `NaN` routes to bit 0 except for
//!   features with `nan_value_treatment == "AsTrue"`, which route to bit 1.
//! * Leaf values are accumulated per tree in array order. Multiclass leaf
//!   values are leaf-major (`leaf_values[leaf * C + c]`), then scaled, biased,
//!   and passed through a max-subtracted softmax.
//!
//! # Deferrals
//!
//! Models using categorical features (`features_info.categorical_features`),
//! one-hot or CTR splits (any `split_type` other than `FloatFeature`), or a
//! non-symmetric `trees` array (grow policies such as Depthwise/Lossguide) are
//! rejected with [`Error::InvalidModel`]. Malformed models and incorrectly
//! shaped input rows return [`Error`] instead of panicking.
//!
//! # Example
//!
//! A minimal single-tree regression model splits `f0 > 0.5` (left leaf `-1.0`,
//! right leaf `2.0`) with `scale = 1` and `bias = 0.5`. The row `[0.25]` falls
//! left: `raw = 1 * -1.0 + 0.5 = -0.5`.
//!
//! ```
//! use catboost_infer::{Model, Predictor};
//!
//! let json = r#"{
//!   "features_info": {
//!     "float_features": [
//!       {
//!         "borders": [0.5],
//!         "feature_id": "",
//!         "feature_index": 0,
//!         "flat_feature_index": 0,
//!         "has_nans": false,
//!         "nan_value_treatment": "AsIs"
//!       }
//!     ]
//!   },
//!   "model_info": {
//!     "params": { "loss_function": { "type": "RMSE" } }
//!   },
//!   "oblivious_trees": [
//!     {
//!       "leaf_values": [-1.0, 2.0],
//!       "leaf_weights": [1.0, 1.0],
//!       "splits": [
//!         {
//!           "border": 0.5,
//!           "float_feature_index": 0,
//!           "split_index": 0,
//!           "split_type": "FloatFeature"
//!         }
//!       ]
//!     }
//!   ],
//!   "scale_and_bias": [1, [0.5]]
//! }"#;
//!
//! let model = Model::from_str(json)?;
//! let predictor = Predictor::new(&model);
//! assert_eq!(predictor.predict_one(&[0.25])?, -0.5);
//! assert_eq!(predictor.predict_one(&[0.75])?, 2.5);
//! # Ok::<(), catboost_infer::Error>(())
//! ```
//!
//! For models on disk use [`Model::from_file`]:
//!
//! ```no_run
//! use catboost_infer::{Model, Predictor};
//!
//! let model = Model::from_file("model.json")?;
//! let predictor = Predictor::new(&model);
//! let out = predictor.predict_one(&[0.25])?;
//! # Ok::<(), catboost_infer::Error>(())
//! ```

#[cfg(test)]
mod tests;

pub mod error;
pub mod model;
pub mod predict;

pub use error::{Error, Result};
pub use model::Model;
pub use predict::Predictor;
