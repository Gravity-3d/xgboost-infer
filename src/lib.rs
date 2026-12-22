//! Pure-Rust XGBoost inference.
//!
//! Loads XGBoost JSON model dumps and produces identical predictions
//! without linking `libxgboost` (C++). Training stays in Python/C++;
//! this crate only evaluates serialized trees.
//!
//! Status: scaffolding — swarm build in progress.

pub mod error;
pub mod model;
pub mod predict;

pub use error::{Error, Result};
pub use model::Model;
pub use predict::Predictor;
