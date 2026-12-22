# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-22

### Added

- Zero-allocation prediction APIs `Predictor::predict_one_into` /
  `predict_batch_into` mirroring the sibling crates; the Vec-returning
  APIs delegate. Optional default-off `parallel` cargo feature (rayon) for
  batch prediction; the default build keeps `serde_json` as the only
  dependency.
- Criterion benchmark suite and batch-scaling benches; see the root
  BENCHMARKS.md.

### Changed

- Packed per-level split storage: feature index, f32-representable border,
  and NaN-treatment bits in one struct per level; leaf values stay
  contiguous leaf-major. Oblivious-tree semantics unchanged (f32
  quantization at the strict `>` border, LSB-first leaf indexing, f64
  accumulation, scale/bias order); deep-tree batch ~41% and single row
  ~33% faster on the committed fixtures. Models deeper than 63 levels are
  now rejected at parse time with a descriptive error (previously rejected
  implicitly by the leaf-count invariant).
## [0.1.0] - 2026-12-22

### Added

- Initial release: pure-Rust, inference-only evaluation of CatBoost models
  from `model.save_model(path, format="json")` dumps - no `libcatboost`/C++
  at runtime; the only runtime dependency is `serde_json`.
- Oblivious (SymmetricTree) models of any depth: LSB-first leaf indexing
  over the `splits` array, one `leaf_values` array per tree.
- Objectives: `RMSE` (raw scaled margin plus bias), `Logloss` (sigmoid
  probability of the second class name), `MultiClass` (per-class softmax
  over `class_params.class_names`). Other objectives are rejected at parse
  time with a descriptive error.
- CatBoost's exact evaluation semantics, pinned against libcatboost 1.2.10:
  input features quantized to `f32` before a strict `>` border comparison
  (equality goes to the false side), borders required to be f32-representable
  and finite, leaf values accumulated in `f64`, NaN routed per feature
  `nan_value_treatment` (`AsIs`/`AsFalse` to the false side, `AsTrue` to the
  true side; infinities keep their IEEE meaning), and `scale_and_bias`
  applied after accumulation (defaults: scale 1, bias 0).
- Prediction API mirrors the sibling `xgboost-infer` and `lightgbm-infer`
  crates: `Model::from_file` / `Model::from_str` / `Model::from_json`,
  `Predictor::predict_one` / `predict_one_multi` / `predict_batch`.
- Hardening: the parser is proven total - a truncation battery over all nine
  committed fixtures, a 2000-iteration seeded mutation fuzz, and a
  guard-by-guard type-confusion matrix (`tests/hardening.rs`). Malformed
  models return `Error::InvalidModel`, malformed rows `Error::InvalidInput`,
  and unknown fields are ignored for forward compatibility.
- Parity harness: 9 fixture cases / 296 rows generated from real libcatboost
  1.2.10 models with fixed seeds (`tests/parity/gen_fixtures.py`); every row
  double-verified at generation time by an embedded pure-python hand oracle
  before commit; tolerance 1e-6.

### Notes

- MSRV: Rust 1.74. License: MIT OR Apache-2.0. Not affiliated with the
  CatBoost project or Yandex.
- Sibling crates: `xgboost-infer` (XGBoost JSON/UBJSON inference) and
  `lightgbm-infer` (LightGBM text-model inference).
