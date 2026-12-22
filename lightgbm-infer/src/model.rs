//! LightGBM text model representation.
//!
//! Placeholder module - the swarm build replaces this stub with the real
//! text-format parser (header, Tree blocks, categorical bitsets).

/// A parsed LightGBM model.
#[derive(Debug, Clone)]
pub struct Model {
    /// Number of input features (max_feature_idx + 1).
    pub num_features: usize,
}

impl Model {
    /// Parse a model from a LightGBM `save_model` text dump.
    pub fn from_str(_s: &str) -> crate::Result<Self> {
        todo!("swarm build: implement LightGBM text parsing")
    }
}
