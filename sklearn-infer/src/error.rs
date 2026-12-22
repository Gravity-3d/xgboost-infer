//! Error types for `sklearn-infer`.

use std::fmt;

/// Result alias for `sklearn-infer` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by model loading and prediction.
#[derive(Debug)]
pub enum Error {
    /// Model JSON could not be parsed or failed validation.
    InvalidModel(String),
    /// Prediction input had the wrong shape or contained values the model
    /// kind does not accept (e.g. NaN for a gradient boosting model).
    InvalidInput(String),
    /// I/O error while reading a model file.
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidModel(m) => write!(f, "invalid model: {m}"),
            Error::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Error::Io(e) => write!(f, "io error: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
