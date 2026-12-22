# xgboost-infer

Pure-Rust **XGBoost inference-only** engine: load an XGBoost JSON model dump
and predict with identical results — with **zero `libxgboost` C++ dependency**
at runtime.

Training stays in Python/C++. This crate only evaluates serialized `gbtree`
models: parse the JSON dump, walk the trees, apply the objective transform
(logistic / softprob / regression), and return predictions.

## Why

The existing Rust `xgboost` crates are FFI bindings that force you to ship
and link the C++ `libxgboost`. For edge, serverless, WASM, or embedded
deployment (and for eliminating a C++ dependency from your audit surface),
a pure-Rust predictor that consumes the *native JSON dump* is simpler and
safer.

## Status

Scaffolding. Swarm build in progress (milestones: JSON parser → evaluator →
objectives → parity harness vs Python XGBoost → C ABI → LightGBM fast-follow).

## License

MIT OR Apache-2.0. Not affiliated with the XGBoost project.
