# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-22

### Added

- Zero-allocation prediction APIs: `Predictor::predict_one_into(row, out)`
  and `Predictor::predict_batch_into(rows, out)` write results into
  caller-provided buffers (row-major for batches) and return the number of
  values written; the existing `predict_one`, `predict_one_multi`, and
  `predict_batch` delegate to them with identical results and identical
  error messages for malformed rows.
- Optional `parallel` cargo feature: rayon-based batch parallelism, OFF by
  default. The default build gains no new dependencies, and per-row
  arithmetic is unchanged, so parallel and sequential outputs are
  bit-identical (tested). The rayon pool only pays off for large batches
  (measured break-even around 1000 rows; see BENCHMARKS.md).
- Benchmarks: batch-scaling benches (1-10000 rows) for all three crates,
  a Python-side external baseline using the fixture-generating library
  versions, and a standalone C-API FFI baseline (`bench-ffi/`, excluded
  from the workspace and from the published file set). Numbers and
  methodology in BENCHMARKS.md.

### Changed

- Tree evaluation storage: the seven parallel node arrays are now a single
  packed array of 24-byte nodes (children, feature index, quantized
  threshold, and split/default flags in one struct; category lists in a
  side table). Same f32 quantization, same per-row accumulation order,
  same outputs; 15-28% faster batch prediction on the committed fixtures.

### Notes

- Bit-identical by construction and by test: all 633 parity rows, the 11
  UBJSON twins, and the hardening battery are unchanged and green.
- Published file set unchanged (measurement scratch is package-excluded).
## [0.2.0] - 2026-12-22

### Added

- `dart` booster support: the `weight_drop` array is applied per tree
  (missing/empty `weight_drop` is treated as all-1.0); weights are
  quantized to `f32` exactly as `libxgboost` stores them.
  `rf`-style dumps
  (`num_parallel_tree > 1`, booster stays `gbtree`) verified - they are the
  plain sum over all trees.
- Categorical splits (`split_type == 1`): category code lists parsed from
  `categories_nodes` / `categories_segments` / `categories_sizes` /
  `categories`. In-list codes route RIGHT, unseen codes LEFT, and NaN
  follows the node's `default_left` - matching `libxgboost` exactly.
- UBJSON model loading: `Model::from_ubjson(bytes)` and
  `Model::from_file_ubj(path)` parse XGBoost's binary `save_model` dumps
  (the big-endian UBJSON dialect; fields map 1:1 to the JSON format).
  Predictions are bit-identical to the JSON loader across every committed
  fixture twin. `Model::from_file` remains text-JSON only.
- Named-feature prediction: `Model::feature_names()` plus
  `Predictor::predict_one_named` / `Predictor::predict_one_multi_named`
  accept `(name, value)` pairs in any order. Unknown names are rejected
  with `Error::InvalidInput`; a model feature with no provided value
  behaves exactly like a missing value (NaN routing via `default_left`).
- WebAssembly: `wasm32-unknown-unknown` builds verified (`WASM.md`);
  the in-memory APIs (`from_json` / `from_ubjson`) are the supported path
  on wasm (no filesystem).
- Parity floor raised to 16 cases / 633 rows (adds `binary_dart`,
  `binary_rf`, `binary_categorical`, and `.ubj` twins for every 3.2.0
  case; all verified against libxgboost 3.2.0).

### Changed

- The repository is now a Cargo workspace: the root `xgboost-infer` package
  plus the new sibling crate `lightgbm-infer` (LightGBM text-model
  inference, zero runtime dependencies). Packaging is unchanged -
  `cargo package -p xgboost-infer` still ships exactly the xgboost-infer
  files.

### Notes

- Additive release: no public API from 0.1.0 changed.
- MSRV: Rust 1.74. License: MIT OR Apache-2.0.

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
- C ABI (`src/ffi.rs`, exported by the `cdylib`/`staticlib` targets):
  `xgbi_load_model_from_json` / `xgbi_load_model_from_file` / `xgbi_free_model` /
  `xgbi_predict_row` / `xgbi_num_features` / `xgbi_num_outputs` / `xgbi_last_error`
  with `XGBI_STATUS_*` codes; panic-guarded boundaries, thread-local error strings;
  official C header shipped at `include/xgboost_infer.h`, exercised by a real
  C program (`tests/c_abi_smoke.c`) compiled with `gcc` against the staticlib
  in CI.
- Hardening: parser proven total - truncation battery + 2000-iteration seeded
  mutation fuzz (`tests/hardening.rs`); malformed models return
  `Error::InvalidModel`, including non-finite `base_score` values.
- Parity test harness: fixtures generated from real XGBoost 1.7.6 / 2.1.4 /
  3.2.0 with fixed seeds (`tests/parity/gen_fixtures.py`) — 13 models,
  521 rows, tolerance 1e-6; both `base_score` string forms (scalar legacy +
  vector) and both `default_left` routing conventions pinned by committed
  per-version fixtures.

- CI: GitHub Actions on ubuntu-latest + windows-latest running fmt, clippy
  (`-D warnings`), the full test suite, release builds, and the C link smoke
  (`runner execution begins at first push`).

### Notes

- MSRV: Rust 1.74.
- License: MIT OR Apache-2.0. Not affiliated with the XGBoost project.

[0.1.0]: https://github.com/Gravity-3d/xgboost-infer/releases/tag/v0.1.0
[0.2.0]: https://github.com/Gravity-3d/xgboost-infer/releases/tag/v0.2.0
[0.2.1]: https://github.com/Gravity-3d/xgboost-infer/releases/tag/v0.2.1