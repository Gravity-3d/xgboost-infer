//! Pure-Rust XGBoost inference.
//!
//! Loads XGBoost model dumps (`gbtree` and `dart` boosters, numerical and
//! categorical splits) in both text JSON and binary UBJSON form, exactly as
//! written by `Booster.save_model()`, and produces identical predictions
//! without linking `libxgboost` (C++). Training stays in Python/C++; this
//! crate only evaluates serialized trees. The only runtime dependencies are
//! `serde` / `serde_json`.
//!
//! # Model formats
//!
//! [`Model::from_json`] and [`Model::from_file`] read the text-JSON dump;
//! [`Model::from_ubjson`] and [`Model::from_file_ubj`] read the binary UBJSON
//! dialect (big-endian integers, length-prefixed keys, strongly typed arrays)
//! that `save_model(format='ubj')` writes. Both formats are decoded into the
//! same value tree and validated by one shared path, so the UBJSON twin of a
//! JSON dump yields bit-identical predictions.
//!
//! # Supported objectives
//!
//! * `reg:squarederror` — raw margin (the regression prediction as-is).
//! * `binary:logistic` — probability `1 / (1 + exp(-margin))`.
//! * `multi:softprob` — per-class probabilities summing to 1 (use
//!   [`Predictor::predict_one_multi`]; [`Predictor::predict_one`] returns
//!   [`Err`](error::Error::InvalidInput) for softprob models).
//!
//! Other objectives are rejected at parse time with a descriptive
//! [`Error`] rather than silently guessing semantics.
//!
//! # Boosters and splits
//!
//! Both the `gbtree` booster (including `num_parallel_tree` random forests,
//! whose trees are summed plainly) and the `dart` booster (whose trees are
//! summed scaled by `weight_drop`) are supported. Categorical splits route a
//! feature code present in the node's category set right and an unseen code
//! left; NaN follows `default_left`.
//!
//! Models saved with feature names (`learner.feature_names`, see
//! [`Model::feature_names`]) also support name-keyed prediction via
//! [`Predictor::predict_one_named`] and [`Predictor::predict_one_multi_named`].
//!
//! # Float fidelity
//!
//! XGBoost internally stores features, split thresholds, and leaf values as
//! `float32` (`libxgboost`'s `DMatrix` quantizes inputs to f32). This crate
//! applies the same contract: every quantized quantity is rounded to f32
//! exactly as `libxgboost` does, then evaluation accumulates in `f64`. Outputs
//! are `f64` and match `libxgboost`'s own f32 outputs within one float32 ULP.
//!
//! Split comparisons are strict (`feature < threshold` goes left; a feature
//! exactly equal to the threshold goes right), matching `libxgboost`. Missing
//! values route via the tree's `default_left` flags. Malformed input never
//! panics: parsing and prediction report [`Error`] instead.
//!
//! # Example
//!
//! A minimal single-tree model: node 0 splits `f0 < 0.5` (left leaf `-1.0`,
//! right leaf `2.0`, missing goes left), `base_score = 0.5`. The row
//! `[0.25, 0.0]` falls left, so the prediction is `0.5 + (-1.0) = -0.5`.
//!
//! ```
//! use xgboost_infer::{Model, Predictor};
//!
//! let json = r#"{"learner":{"learner_model_param":{"base_score":"[0.5]","num_class":"0","num_feature":"2"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"default_left":[1,0,0],"split_indices":[0,0,0],"split_conditions":[0.5,-1.0,2.0],"split_type":[0,0,0],"tree_param":{"num_nodes":"3"}}]}}},"version":[3,2,0]}"#;
//!
//! let model = Model::from_json(json)?;
//! let predictor = Predictor::new(&model);
//! let out = predictor.predict_one(&[0.25, 0.0])?;
//! assert!((out - (-0.5)).abs() < 1e-12);
//! # Ok::<(), xgboost_infer::Error>(())
//! ```
//!
//! For models on disk use [`Model::from_file`] (it reads UTF-8 text JSON);
//! binary UBJSON dumps load with [`Model::from_file_ubj`]:
//!
//! ```no_run
//! use xgboost_infer::{Model, Predictor};
//!
//! let model = Model::from_file("model.json")?;
//! let predictor = Predictor::new(&model);
//! let out = predictor.predict_one(&[0.25, 0.0])?;
//! # Ok::<(), xgboost_infer::Error>(())
//! ```

pub mod error;
/// C ABI for loading models and running inference from foreign code.
pub mod ffi;
pub mod model;
mod named;
pub mod predict;
mod tree;
mod ubj;

#[cfg(test)]
mod tests;

pub use error::{Error, Result};
pub use model::Model;
pub use predict::Predictor;
