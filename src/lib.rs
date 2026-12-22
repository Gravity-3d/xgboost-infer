//! Pure-Rust XGBoost inference.
//!
//! Loads XGBoost JSON model dumps (`gbtree` booster) and produces identical
//! predictions without linking `libxgboost` (C++). Training stays in
//! Python/C++; this crate only evaluates serialized trees.
//!
//! Supported objectives: `reg:squarederror`, `binary:logistic`,
//! `multi:softprob`.
//!
//! # Example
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
pub mod predict;
mod tree;

#[cfg(test)]
mod tests;

pub use error::{Error, Result};
pub use model::Model;
pub use predict::Predictor;
