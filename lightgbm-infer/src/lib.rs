//! Pure-Rust LightGBM inference.
//!
//! Loads the text model dump produced by LightGBM's `Booster.save_model()` /
//! `model_to_string()` and predicts with results identical to LightGBM itself -
//! with **zero `lib_lightgbm` / C++ at runtime and zero crate dependencies**.
//! Training stays in Python/C++; this crate only evaluates serialized trees.
//!
//! Supported objectives: `regression` (raw), `binary` (sigmoid),
//! `multiclass` (per-class softmax). Sibling crate: `xgboost-infer`.
//!
//! Status: scaffolding - swarm build in progress.

pub mod error;
pub mod model;
pub mod predict;

pub use error::{Error, Result};
pub use model::Model;
pub use predict::Predictor;
