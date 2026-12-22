# xgboost-infer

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
small binaries, no C++ linkage, no FFI at all, and byte-for-byte-verified
predictions against real XGBoost output.

## Supported

* XGBoost `save_model` text JSON dumps (`.json`), `gbtree` booster.
* Numerical feature splits with missing-value handling (`default_left`).
* Objectives:
  * `reg:squarederror` — raw margin,
  * `binary:logistic` — probability `1 / (1 + exp(-margin))`,
  * `multi:softprob` — per-class probabilities.
* Verified byte-for-behavior against XGBoost 3.2.0: **7 models, 253 rows**,
  tolerance `1e-6` — see [`tests/parity`](tests/parity) and the fixture
  generator below.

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

## Predicting

| Method | Signature | Semantics |
| --- | --- | --- |
| `predict_one` | `fn predict_one(&self, row: &[f64]) -> Result<f64>` | Single row. `reg:squarederror`: raw margin. `binary:logistic`: probability. `multi:softprob`: **returns `Err`** — use `predict_one_multi`. |
| `predict_one_multi` | `fn predict_one_multi(&self, row: &[f64]) -> Result<Vec<f64>>` | Single row. `multi:softprob`: `num_classes()` probabilities summing to 1. Also works for the other objectives (same output as `predict_one`, boxed). |
| `predict_batch` | `fn predict_batch(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>>` | Many rows in one call, same per-row semantics as `predict_one` (so `multi:softprob` rows must go through `predict_one_multi` per row). |

All rows must have the model's `num_feature` columns; wrong row width or a
malformed model is reported as `Err(xgboost_infer::Error)` — the crate never
panics on bad input.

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

## Not supported yet

See [ROADMAP.md](ROADMAP.md): categorical splits, UBJSON/binary model dumps,
`dart`/`rf` boosters, feature-name-based columns, WASM targets. Training is
not planned. LightGBM model support is planned as a separate crate
(fast-follow).

## Regenerating parity fixtures

Parity tests compare against fixtures generated from real XGBoost with fixed
seeds, so they are reproducible:

```bash
pip install xgboost  # generates against XGBoost 3.2.0
python tests/parity/gen_fixtures.py
```

## Compatibility

* XGBoost dump format: text JSON via `save_model("*.json")`.
* Verified against XGBoost **3.2.0**. The JSON dump format has been stable
  since 1.x; the vector-form `base_score` (`"[0.5]"`) appears around 2.0 and
  scalar-form (`"0.5"`) is also handled — the parser accepts both string forms.

## License

MIT OR Apache-2.0. This project is not affiliated with the XGBoost project or
its contributors. "XGBoost" is a trademark of its respective owners.