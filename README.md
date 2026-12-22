# xgboost-infer

[![CI](https://github.com/Gravity-3d/xgboost-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/Gravity-3d/xgboost-infer/actions/workflows/ci.yml)
[![xgboost-infer](https://img.shields.io/crates/v/xgboost-infer)](https://crates.io/crates/xgboost-infer)
[![lightgbm-infer](https://img.shields.io/crates/v/lightgbm-infer)](https://crates.io/crates/lightgbm-infer)
[![catboost-infer](https://img.shields.io/crates/v/catboost-infer)](https://crates.io/crates/catboost-infer)
[![docs.rs](https://img.shields.io/docsrs/xgboost-infer)](https://docs.rs/xgboost-infer)

Pure-Rust inference for XGBoost models: load the JSON dump produced by
`Booster.save_model()` and predict with results identical to XGBoost itself —
with **zero `libxgboost` / C++ at runtime**. The only dependencies are
`serde` and `serde_json`. Training stays in Python/C++; this crate only
evaluates serialized trees.

## Why

Deploying a trained gradient-boosted model usually drags in the full
`libxgboost` shared library (or a Python runtime), plus its build toolchain,
ABI quirks, and security surface. If you only need to *serve predictions* from
a model you already trained, that's a lot of machinery for walking a few
arrays of numbers. `xgboost-infer` evaluates the same trees in safe, pure Rust:
small binaries, no C++ linkage, no foreign dependencies, and
byte-for-behavior-verified predictions against real XGBoost output.

## Supported

* XGBoost `save_model` text JSON dumps (`.json`) and binary UBJSON dumps
  (`.ubj`) - `Model::from_ubjson` / `Model::from_file_ubj`.
* Boosters: `gbtree` (including `rf`-style `num_parallel_tree` dumps) and
  `dart` (per-tree `weight_drop` weighting).
* Numerical feature splits with missing-value handling (`default_left`).
* Categorical splits (`split_type == 1`): in-list codes go right, unseen
  codes left, NaN follows `default_left`.
* Name-keyed prediction: `predict_one_named` / `predict_one_multi_named`
  take `(name, value)` pairs in any order.
* Objectives:
  * `reg:squarederror` — raw margin,
  * `binary:logistic` — probability `1 / (1 + exp(-margin))`,
  * `multi:softprob` — per-class probabilities.
* Verified byte-for-behavior against XGBoost **1.7.6**, **2.1.4**, and
  **3.2.0**: **16 models, 633 rows**, tolerance `1e-6` — see
  [`tests/parity`](tests/parity) and the fixture generator below.

Not there yet? See [ROADMAP.md](ROADMAP.md).

## Quick start

```rust
use xgboost_infer::{Model, Predictor};

fn main() -> xgboost_infer::Result<()> {
    let json = r#"{"learner":{"learner_model_param":{"base_score":"[0.5]","num_class":"0","num_feature":"2"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"default_left":[1,0,0],"split_indices":[0,0,0],"split_conditions":[0.5,-1.0,2.0],"split_type":[0,0,0],"tree_param":{"num_nodes":"3"}}]}}},"version":[3,2,0]}"#;

    let model = Model::from_json(json)?;
    let predictor = Predictor::new(&model);
    let out = predictor.predict_one(&[0.25, 0.0])?;
    assert!((out - (-0.5)).abs() < 1e-12); // 0.5 base_score + (-1.0) leaf value
    Ok(())
}
```

Loading from a file saved by `Booster.save_model()`:

```rust
use xgboost_infer::Model;

let model = Model::from_file("model.json")?; // inside a function returning xgboost_infer::Result<()>
```

Binary UBJSON dumps (`.ubj`) load through a dedicated API:

```rust
use xgboost_infer::Model;

let bytes = std::fs::read("model.ubj")?; // inside a function returning xgboost_infer::Result<()>
let model = Model::from_ubjson(&bytes)?;
```

## Predicting

| Method | Signature | Semantics |
| --- | --- | --- |
| `predict_one` | `fn predict_one(&self, row: &[f64]) -> Result<f64>` | Single row. `reg:squarederror`: raw margin. `binary:logistic`: probability. `multi:softprob`: **returns `Err`** — use `predict_one_multi`. |
| `predict_one_multi` | `fn predict_one_multi(&self, row: &[f64]) -> Result<Vec<f64>>` | Single row. `multi:softprob`: `num_classes()` probabilities summing to 1. Also works for the other objectives (same output as `predict_one`, boxed). |
| `predict_batch` | `fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>>` | Many rows in one call, same per-row semantics as `predict_one` (so `multi:softprob` rows must go through `predict_one_multi` per row). |
| `predict_one_into` | `fn predict_one_into(&self, row: &[f64], out: &mut [f64]) -> Result<usize>` | Single row into a caller buffer, zero allocations. Returns the count written: 1 for reg/binary, `num_classes()` for softprob. |
| `predict_batch_into` | `fn predict_batch_into(&self, rows: &[&[f64]], out: &mut [f64]) -> Result<usize>` | Many rows into one flat row-major caller buffer; returns the total values written. |
| `predict_one_named` | `fn predict_one_named(&self, features: &[(&str, f64)]) -> Result<f64>` | Name-keyed single row, pairs in any order. Unknown or duplicate name -> `Err`; a model feature with no provided value behaves as missing (NaN routing). Requires a model trained with feature names. |
| `predict_one_multi_named` | `fn predict_one_multi_named(&self, features: &[(&str, f64)]) -> Result<Vec<f64>>` | Same, one value per output (`multi:softprob`). |

All rows must have the model's `num_feature` columns; wrong row width or a
malformed model is reported as `Err(xgboost_infer::Error)` — the crate never
panics on bad input.

## C API

The `cdylib`/`staticlib` crate targets export a small C ABI, with the
official header shipped at [`include/xgboost_infer.h`](include/xgboost_infer.h):

```c
#include <xgboost_infer.h>

void* model = NULL;
if (xgbi_load_model_from_file("model.json", &model) != XGBI_STATUS_OK) {
    fprintf(stderr, "%s\n", xgbi_last_error());
}

double out = 0.0; size_t out_len = 0;
xgbi_predict_row(model, features, 8, &out, 1, &out_len);
xgbi_free_model(model);
```

Every entry point is panic-guarded and NULL-checked; errors are returned
as `XGBI_STATUS_*` codes with a thread-local message via
`xgbi_last_error()`. A real C program (`tests/c_abi_smoke.c`) is compiled
with `gcc` against the staticlib and run in CI on every push.

## Float fidelity notes

* **Input quantization**: XGBoost's `DMatrix` stores features as `f32`. This
  crate quantizes input features, split thresholds, and leaf values to `f32`
  exactly as `libxgboost` does before evaluating.
* **Strict splits**: comparisons are strict `<` — a feature exactly equal to a
  threshold goes **right**, matching `libxgboost`.
* **Missing values** (`f64::NAN` / `None` semantics per the tree's
  `default_left` flags) route to the tree-specified child.
* **Accumulation**: leaf contributions are accumulated in `f64`, so outputs
  match `libxgboost`'s own `f32` outputs within one float32 ULP.

## Performance

The tree walk runs over packed 24-byte nodes and the prediction paths are
allocation-free; `predict_one_into` / `predict_batch_into` avoid per-row
`Vec` churn entirely. An optional `parallel` cargo feature (rayon, off by
default) parallelizes batch prediction - outputs stay bit-identical, but
the thread-pool floor means it only pays off for large batches (measured
break-even around 1000 rows; 3-4.6x at 10 000 rows). Measured numbers
against the `libxgboost` / `lib_lightgbm` C APIs and the official Python
APIs - on the same committed fixtures - live in
[BENCHMARKS.md](BENCHMARKS.md) (informational only; nothing in CI gates on
them).
## WebAssembly

The crate compiles for `wasm32-unknown-unknown` (verified: `cargo build
--target wasm32-unknown-unknown` exits 0). `Model::from_json` and the
`Predictor` APIs are pure computation; there is no filesystem on that
target, so load the model JSON on the JS side and pass it to `from_json`
(`Model::from_file` is unusable there). No wasm-bindgen/JS glue is
provided - consumers add their own bindings. Verified commands and their
limits: see [WASM.md](WASM.md).

## Not supported yet

See [ROADMAP.md](ROADMAP.md): vector-leaf models (`size_leaf_vector > 1`),
the `gblinear` booster, other objectives. Training is not planned.

## The infer family

This repository is a small Cargo workspace covering the big-three GBDT
libraries plus scikit-learn tree ensembles with one pure-Rust,
inference-only API shape (each crate consumes its own dump/export
format; `sklearn-infer` uses its pinned exporter schema
`sklearn-infer/1`, not a scikit-learn native dump):

* `xgboost-infer` (this crate) - XGBoost `save_model` JSON and UBJSON dumps.
* [`lightgbm-infer`](lightgbm-infer) - LightGBM text dumps (`.txt`), zero
  runtime dependencies, the same API shape.
* [`catboost-infer`](catboost-infer) - CatBoost JSON export dumps (oblivious
  trees), the same API shape.
* [`sklearn-infer`](sklearn-infer) - scikit-learn tree ensembles
  (DecisionTree, RandomForest, ExtraTrees, IsolationForest, gradient
  boosting and AdaBoost) via the custom `export_model.py` JSON exporter
  (schema `sklearn-infer/1`); HistGradientBoosting is refused by design
  (no pinnable exact dump contract). Inference-only, like its siblings.

The three GBDT crates share the same API surface, including the
zero-allocation *_into APIs and the optional parallel feature;
`sklearn-infer` mirrors that shape (`predict_one`/`predict_batch`/
`*_into`, `decision_function`, named-feature prediction) for its kinds.

## Regenerating parity fixtures

Parity tests compare against fixtures generated from real XGBoost with fixed
seeds, so they are reproducible:

```bash
pip install xgboost  # committed fixtures: 3.2.0; tagged runs add 1.7.6 / 2.1.4
python tests/parity/gen_fixtures.py            # all cases, your installed version
python tests/parity/gen_fixtures.py --cases binary_d4 --tag _xgboost17 --manifest append
```

## Compatibility

* XGBoost dump format: text JSON via `save_model("*.json")`.
* Verified against committed fixtures generated by XGBoost **1.7.6**,
  **2.1.4**, and **3.2.0** (per-version `xgboost_version` in each
  `meta.json`).
* Both `base_score` string forms are handled and pinned: legacy scalar
  (`"5E-1"`, 1.7.x) and vector (`"[5.249792E-1]"`, 2.x/3.x).
* Both missing-value routing conventions are handled and pinned: 1.7.x
  dumps default `default_left = 1` on every split; 2.x/3.x default 0.
  Adversarial rows (exact `f32` thresholds, `f32`/`f64` straddles, NaN
  patterns) are part of every fixture.

## License

MIT OR Apache-2.0. This project is not affiliated with the XGBoost project or
its contributors. "XGBoost" is a trademark of its respective owners.