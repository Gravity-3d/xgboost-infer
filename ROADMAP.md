# Roadmap

Directions for `xgboost-infer`, `lightgbm-infer`, and `catboost-infer` after
the 0.1 inference cores. This is a direction sketch, not a commitment.

## Shipped in xgboost-infer 0.2.0 (was v1.1)

* **Categorical splits** - `split_type` categorical trees (feature-value sets,
  missing/category routing).
* **UBJSON model loading** - parse XGBoost's binary/UBJSON dumps in addition
  to text JSON.
* **`dart` and `rf` boosters** - evaluation beyond `gbtree`.
* **Feature-name-based columns** - predict by name instead of column index,
  using the model's feature names.
* **WASM target notes** - document/support `wasm32` builds for browser and
  edge inference.

## Shipped (was Fast-follow)

* **LightGBM model support** - as a **separate crate** (`lightgbm-infer`
  0.1.0; different dump format, different semantics; kept out of the
  xgboost crate on purpose).
* **CatBoost model support** - as a **separate crate** (`catboost-infer`
  0.1.0; JSON export of oblivious/SymmetricTree models; `RMSE` / `Logloss` /
  `MultiClass`; one-hot/CTR categorical splits and non-symmetric grow
  policies cleanly rejected for now) - completing the GBDT trio.

## Ideas

* **More boosters/objectives** - `gblinear`, ranking objectives, regression
  variants, on either crate, as fixtures and contracts get pinned.
* **Vector-leaf models** - `size_leaf_vector > 1` (currently rejected with a
  descriptive error).
* **Binary LightGBM model files** - LightGBM's own serialized format, if a
  contract can be pinned.
* **CatBoost categorical + binary support** - one-hot and CTR splits (hashed
  category values) and the `.cbm` protobuf format, on `catboost-infer`, if
  positional contracts can be pinned.

## Not planned

* **Training** - these crates are inference-only by design. Train in
  Python/C++ (XGBoost / LightGBM), ship the dump here.
