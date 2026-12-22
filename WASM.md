# WebAssembly support status

Honest status of `xgboost-infer` on `wasm32-unknown-unknown`, verified on
Windows (x86_64-pc-windows-msvc host) on 2026-12-22.

## What was verified

Commands run from the crate root, with exit codes:

| Command | Exit code | Result |
| --- | --- | --- |
| `rustup target add wasm32-unknown-unknown` | 0 | rust-std component installed |
| `cargo build --target wasm32-unknown-unknown` | 0 | `Finished `dev` profile [unoptimized + debuginfo] target(s) in 17.84s` |

That is all that was verified. In particular: **no runtime execution on a
WASM host was tested** (no wasm-bindgen test harness, no browser/Node run),
the `--release` profile was not probed, and no other WASM target (e.g.
`wasm32-wasip1`, `emscripten`) was probed.

## What compiles

* The library builds as an **rlib** for `wasm32-unknown-unknown`. The only
  runtime dependencies, `serde` / `serde_json`, compile on that target.
* `Model::from_json` and the whole `Predictor` surface (`predict_one`,
  `predict_one_multi`, `predict_batch`, and the named-feature methods
  `predict_one_named` / `predict_one_multi_named`) are pure computation over
  an in-memory `&str` / slices: no I/O, no threads, no time. They are usable
  from any host that can call into the rlib.
* The `cdylib` / `staticlib` entries in `crate-type` are irrelevant on
  `wasm32-unknown-unknown`; that target produces only the rlib.

## What does NOT work

* **`Model::from_file` (and any `std::fs` path) is unusable at runtime on
  `wasm32-unknown-unknown`**: the target has no filesystem. Load the model
  JSON bytes on the JavaScript/host side (fetch, `includeStr!`, your own
  loader) and hand the text to `Model::from_json`.
* The C ABI in `src/ffi.rs` is likewise out of scope for this target (it
  targets native C consumers via `cdylib`/`staticlib`).

## No JS glue provided (intentional)

This crate deliberately adds **no** `wasm-bindgen` dependency and ships no
generated JS bindings, keeping the dependency surface at `serde` +
`serde_json`. Consumers who want ergonomic JS access should add their own
binding layer (e.g. a thin `wasm-bindgen` wrapper crate over the rlib, or
hand-written extern calls). Until someone wires that up, "compiles on
wasm32-unknown-unknown" means exactly the table above - not a tested,
usable browser artifact.