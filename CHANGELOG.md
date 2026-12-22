# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22

### Added

- Initial release: pure-Rust, inference-only evaluation of XGBoost `gbtree`
  models from `save_model` text JSON dumps — no `libxgboost`/C++ at runtime;
  only dependencies are `serde`/`serde_json`.
- Model parser for the XGBoost JSON dump format (both scalar and vector
  `base_score` string forms; format stable since XGBoost 1.x, verified against
  3.2.0). Malformed or unsupported input yields descriptive errors — never
  panics.
- Tree evaluator with XGBoost's exact float contract: f32 quantization of
  features/thresholds/leaf values as `libxgboost`'s `DMatrix` does, strict-`<`
  splits (equality goes right), `default_left` missing-value routing, f64
  accumulation. Outputs match `libxgboost` within one float32 ULP.
- Objectives: `reg:squarederror` (raw margin), `binary:logistic` (probability),
  `multi:softprob` (class probabilities). Other objectives rejected at parse
  time.
- Prediction API: `Model::from_json`, `Model::from_file`,
  `Predictor::predict_one`, `Predictor::predict_one_multi`,
  `Predictor::predict_batch`.
- Parity test harness: fixtures generated from real XGBoost 3.2.0 with fixed
  seeds (`tests/parity/gen_fixtures.py`) — 7 models, 253 rows, tolerance 1e-6.

### Notes

- MSRV: Rust 1.74.
- License: MIT OR Apache-2.0. Not affiliated with the XGBoost project.

[0.1.0]: https://github.com/Gravity-3d/xgboost-infer/releases/tag/v0.1.0