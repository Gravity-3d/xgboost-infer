# lightgbm-infer

Pure-Rust inference for LightGBM models: load the text dump produced by
`Booster.save_model()` / `model_to_string()` and predict with results
identical to LightGBM itself - with **zero `lib_lightgbm` / C++ and zero
runtime dependencies**. Training stays in Python/C++; this crate only
evaluates serialized trees.

## Supported

* LightGBM text model dumps (model format `v4`).
* Objectives: `regression` (raw margin), `binary` (sigmoid), `multiclass`
  (per-class softmax over class-strided trees).
* LightGBM's exact split semantics, pinned against lib_lightgbm 4.7.0:
  `<=` thresholds everywhere except the negative zero-bin "magic" threshold
  (compares strictly), decision_type-driven missing-value routing
  (NaN-aware nodes follow `default_left`, others treat NaN as `0.0`),
  native categorical bitset splits (bit set goes left, unseen categories
  right). Shrinkage is already baked into `leaf_value` and never re-applied.
* Early stopping: saved files already contain exactly the `best_iteration`
  trees.

## Quick start

```rust
use lightgbm_infer::{Model, Predictor};

let model = Model::from_file("model.txt")?;
let predictor = Predictor::new(&model);
let out = predictor.predict_one(&[0.25, -1.0, 0.5, 2.0, 0.0])?;
```

The API mirrors the sibling crate
[`xgboost-infer`](https://crates.io/crates/xgboost-infer) (XGBoost
JSON/UBJSON inference): `Model::from_file` / `Model::from_str`,
`Predictor::predict_one` / `predict_one_multi` / `predict_batch`.

## Parity

Six fixture models / 204 rows generated from real LightGBM 4.7.0 models
with fixed seeds (regression, NaN-trained regression, binary, multiclass,
categorical, early-stopped). Every row is double-verified at generation
time by an embedded pure-python reimplementation against `lib_lightgbm`
before commit; the Rust engine must then match within `1e-6`.
See [`tests/parity`](tests/parity).

## License

MIT OR Apache-2.0. This project is not affiliated with the LightGBM
project or its contributors.
