# catboost-infer

Pure-Rust inference for CatBoost models: load the JSON dump produced by
`model.save_model(path, format="json")` and predict with results identical to
CatBoost itself - with **zero `libcatboost` / C++ at runtime**. The only
runtime dependency is `serde_json`. Training stays in Python/C++; this crate
only evaluates serialized oblivious (SymmetricTree) trees.

## Supported

* CatBoost JSON model dumps (`model.save_model(path, format="json")`) of
  oblivious trees, any depth.
* Objectives:
  * `RMSE` - raw scaled margin (`scale * sum(leaf_values) + bias`),
  * `Logloss` - sigmoid probability `1 / (1 + exp(-raw))` of the second
    class name in `model_info.class_params.class_names`,
  * `MultiClass` - per-class softmax probabilities in
    `class_params.class_names` order.
* CatBoost's exact float semantics, pinned against libcatboost 1.2.10:
  input features are quantized to `f32` and compared with a strict `>`
  against f32-representable borders (a value equal to the border goes to the
  false side), leaf indexing is LSB-first over the `splits` array, leaf
  values are accumulated in `f64`, and `scale_and_bias` is applied at the
  end (defaults: scale 1, bias 0, when the key is absent).
* NaN semantics per feature `nan_value_treatment`: `AsIs`/`AsFalse` route a
  NaN input to the false side of the split, `AsTrue` to the true side.
  Infinities keep their IEEE meaning.

## Quick start

```rust
use catboost_infer::{Model, Predictor};

let model = Model::from_file("model.json")?;
let predictor = Predictor::new(&model);
let out = predictor.predict_one(&[0.25, -1.0, 0.5])?;
```

The API mirrors the sibling crates
[`xgboost-infer`](https://crates.io/crates/xgboost-infer) (XGBoost JSON/UBJSON
inference) and [`lightgbm-infer`](https://crates.io/crates/lightgbm-infer)
(LightGBM text-dump inference): `Model::from_file` / `Model::from_str`,
`Predictor::predict_one` / `predict_one_multi` / `predict_batch`.

## Parity

Nine fixture cases / 296 rows generated from real libcatboost 1.2.10 models
with fixed seeds: `reg`, `reg_nan`, `reg_nan_max`, `binary`, `binary_nan`,
`multiclass`, `deep`, `shallow`, and `straddle` (border-straddling inputs:
exact f32 borders, adjacent f32 values, sub-f32 f64 wiggles, -inf/inf).
Every row is double-verified at generation time by an embedded pure-python
hand oracle before commit; the Rust engine must then match libcatboost
within `1e-6`. See [`tests/parity`](tests/parity) and
[`tests/parity/gen_fixtures.py`](tests/parity/gen_fixtures.py).

## Not supported yet

* The `.cbm` binary (protobuf) model format - JSON dumps only. Note that
  libcatboost itself cannot reload its own JSON export; this crate is the
  loader for it.
* Non-symmetric grow policies `Depthwise` / `Lossguide` (their dumps use a
  top-level `trees` array instead of `oblivious_trees`) - rejected with a
  descriptive error.
* Categorical features: models with `features_info.categorical_features`,
  including `OneHotFeature` splits (hashed category values) and CTR splits -
  rejected with a descriptive error.
* `MultiClassOneVsAll` and every other objective - rejected at parse time.

## License

MIT OR Apache-2.0. This project is not affiliated with the CatBoost project,
Yandex, or its contributors.
