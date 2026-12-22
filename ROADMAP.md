# Roadmap

Directions for `xgboost-infer` after the 0.1 inference core. This is a
direction sketch, not a commitment.

## v1.1

* **Categorical splits** — `split_type` categorical trees (feature-value sets,
  missing/category routing).
* **UBJSON model loading** — parse XGBoost's binary/UBJSON dumps in addition
  to text JSON.
* **`dart` and `rf` boosters** — evaluation beyond `gbtree`.
* **Feature-name-based columns** — predict by name instead of column index,
  using the model's feature names.
* **WASM target notes** — document/support `wasm32` builds for browser and
  edge inference.

## Fast-follow

* **LightGBM model support** — as a **separate crate** (different dump format,
  different semantics; kept out of this crate on purpose).

## Not planned

* **Training** — this crate is inference-only by design. Train in Python/C++
  (XGBoost), ship the dump here.