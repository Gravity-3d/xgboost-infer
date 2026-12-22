# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-22

### Added

- Zero-allocation prediction APIs `Predictor::predict_one_into` /
  `predict_batch_into` mirroring the xgboost-infer shapes; the existing
  Vec-returning APIs delegate. Optional, default-off `parallel` cargo
  feature (rayon) parallelizes batch prediction with bit-identical
  outputs; the default build stays zero-dependency.
- Criterion benchmark suite (batch vs naive loop vs single row) and
  batch-scaling benches; see the root BENCHMARKS.md.

### Changed

- Packed split-node storage: feature, decision flags, threshold, and
  children in one struct per node (categorical bitsets remain in their
  validated side tables). Semantics unchanged (f64 end-to-end, `<=`
  splits, zero-bin magic threshold, NaN routing, bitset categories);
  multiclass batch ~30% and single row ~32% faster on the committed
  fixtures. The tiny 4-tree categorical fixture pays ~8-10% per row -
  disclosed in BENCHMARKS.md.
## [0.1.0] - 2026-12-22

### Added

- Initial release: pure-Rust, inference-only evaluation of LightGBM models
  from `Booster.save_model()` text dumps (model format `v4`) - zero runtime
  dependencies (the only dependency anywhere is a `serde_json`
  dev-dependency used by the test harness), no `lib_lightgbm`/C++.
- Objectives: `regression` (raw margin), `binary` (sigmoid),
  `multiclass` (per-class softmax over class-strided trees).
- LightGBM's exact evaluation semantics, pinned against lib_lightgbm 4.7.0:
  f64 end-to-end (no quantization), `<=` splits except the negative
  zero-bin "magic" threshold which compares strictly, decision_type-driven
  missing-value routing (NaN-aware nodes follow `default_left`, others
  treat NaN as 0.0), and native categorical bitset splits (bit set goes
  left, unseen categories right). Shrinkage is already baked into
  `leaf_value` by LightGBM and is never re-applied.
- Early stopping: saved model files already contain exactly the
  `best_iteration` trees - all trees in the file are summed.
- Prediction API mirrors the sibling `xgboost-infer` crate:
  `Model::from_file` / `Model::from_str`, `Predictor::predict_one` /
  `predict_one_multi` / `predict_batch`.
- Parity harness: 6 fixture cases / 204 rows generated from real LightGBM
  4.7.0 models with fixed seeds; every row double-verified at generation
  time by an embedded pure-python reimplementation before commit
  (`tests/parity/gen_fixtures.py`); tolerance 1e-6.

### Notes

- MSRV: Rust 1.74. License: MIT OR Apache-2.0. Not affiliated with the
  LightGBM project.
- Sibling crate: `xgboost-infer` (XGBoost JSON/UBJSON inference).
