# sklearn-infer - export schema & contracts (FROZEN, wave 7)

Frozen by cap-prime-w7c-1 (2026-12-22). Changes require captain approval.
Scope: pure-Rust inference for scikit-learn 1.7.2 estimators. Training never
happens in Rust. Family siblings: xgboost-infer (repo root crate),
lightgbm-infer, catboost-infer - copy their conventions.

## 1. Model envelope (model.json)

Top-level object:

    {
      "format": "sklearn-infer/1",
      "kind": "<one of section 2>",
      "n_features": <int>,
      "feature_names": ["<str>", ...] | null,
      ... per-kind payload (section 2) ...
    }

- "feature_names": the fitted estimator feature_names_in_ when present
  (DataFrame fit), else null. Positional order == training column order.
- Classifiers also carry "classes": [class labels in sklearn classes_ order],
  JSON numbers or strings, preserved exactly.
- "task": "classification" | "regression" on decision_tree / random_forest /
  extra_trees (others are implied).

## 2. Kinds and payloads

| kind | payload fields |
|---|---|
| decision_tree | task, classes?, tree: TREE |
| random_forest | task, classes?, trees: [TREE x n_estimators] (estimator order) |
| extra_trees | task, classes?, trees: [TREE x n_estimators] |
| gradient_boosting_classifier | classes, loss ("log_loss"|"exponential"), learning_rate, init_prior: [float x K], trees: [[TREE x K'] x n_stages] (stage-major; binary stages have exactly 1 tree) |
| gradient_boosting_regressor | loss ("squared_error"|"absolute_error"|"huber"|"quantile"), learning_rate, init_constant: float, trees: [TREE x n_stages] |
| adaboost_classifier | classes, weights: [float x n_estimators], trees: [TREE x n_estimators] |
| adaboost_regressor | weights: [float x n_estimators], trees: [TREE x n_estimators] |
| isolation_forest | trees: [TREE x n_estimators], estimator_features: [[int x k] per tree] | null, denominator: float, offset: float |

Structural guarantees enforced by the exporter (Rust re-checks, InvalidModel):
- n_outputs == 1 everywhere; classifiers have n_classes >= 2.
- RF/ET/AdaBoost: every per-tree classes_ equals the ensemble classes_ BY
  VALUE (sklearn 1.7.2 forests fit trees on the weighted full y; dtypes may
  differ, e.g. tree classes_ float64 vs forest classes_ int64 - compare
  values, not dtypes).
- GBC init_ is sklearn default DummyClassifier; GBR init_ is default
  DummyRegressor (exporter reads class_prior_ / constant_ and never ships the
  estimator itself).
- exponential loss is binary-only (sklearn raises at fit for multiclass).

## 3. TREE object (from tree_.__getstate__())

All arrays have equal length n_nodes; nodes in sklearn internal preorder
(root = 0). sklearn marks leaves with left_child == right_child == -1 and
feature == -2 (TREE_UNDEFINED); the exporter normalizes to the same marker.

    {
      "left":  [<int> x n],   // left child node index, -1 on leaf
      "right": [<int> x n],
      "feature": [<int> x n], // split feature index, -1 on leaf;
                              // isolation_forest: subtree-LOCAL index,
                              // remapped via estimator_features
      "threshold": [<float> x n],  // f64, unquantized (never f32-rounded)
      "missing_go_to_left": [<bool> x n],
      "values": [[<float> x row] x n],
      "iso_depth_term": [<float> x n]   // isolation_forest trees ONLY
    }

- "values": classification trees -> row length K, leaf rows are the class
  proportions (value / row sum), interior rows exported as-is; regression
  trees -> row length 1, leaf rows are the leaf mean.
- "iso_depth_term": t = depth_1based(node) + c(n_node_samples(node)) - 1.0,
  with depth_1based(root) = 1 and
  c(n) = 0.0 for n <= 1; 1.0 for n == 2; else
  2.0 * (ln(n - 1) + 0.5772156649015329) - 2.0 * (n - 1) / n
  (mirrors sklearn _average_path_length exactly, np.log / np.euler_gamma).

## 4. Inference semantics (FROZEN PINS; verified vs sklearn 1.7.2)

4.1 Input cast, universal for every kind: x32 = (f64)(f32)x per input cell
    (sklearn validates trees with dtype float32; the comparison then happens
    in f64 against the unquantized f64 threshold).

4.2 Routing (decision_tree / random_forest / extra_trees / isolation_forest):
    if isnan(x32): go LEFT iff missing_go_to_left else RIGHT;
    else go LEFT iff x32 <= threshold (equality -> LEFT), else RIGHT.

4.3 NaN and inf acceptance matrix (mirrors sklearn 1.7.2 exactly):
    - NaN: DT/RF/ET/IsoForest accept (route per 4.2). GBC, GBR, AdaBoost
      classifiers and AdaBoost regressor REJECT (sklearn raises
      ValueError "does not accept missing values") -> crate InvalidInput.
    - inf (both signs): DT/RF/ET/GBC/GBR/AdaBoost REJECT (sklearn check_array
      raises) -> crate InvalidInput. IsoForest ACCEPTS (ensure_all_finite=False):
      route per 4.2 (+inf goes right, -inf goes left).

4.4 decision_tree: classification - predict_proba = leaf value row
    (proportions) as-is; predict = argmax-first over that row. regression -
    predict = leaf mean.

4.5 random_forest / extra_trees: classification - proba = (sum of per-tree
    probas in estimator order) / n_estimators, ONE divide at the end;
    predict = argmax-first of the averaged proba. regression - predict =
    (sum of per-tree predictions) / n_estimators.

4.6 gradient_boosting_classifier: raw = init_raw + sum over stages
    (stage-major, then class k: raw[i,k] += lr * leaf_mean[i] per element).
    init_raw from init_prior p_k:
    - log_loss binary: logit(clip(p1, eps, 1 - eps)) scalar, eps = 2^-23 =
      1.1920928955078125e-07;
    - log_loss multiclass: raw_k = ln(clip(p_k)) - mean_k(ln(clip(p_k)));
    - exponential (binary only): 0.5 * logit(clip(p1)).
    Proba: log_loss binary [1 - expit(raw), expit(raw)] (class0 = 1 - p1);
    log_loss multiclass max-shift softmax over raw; exponential binary
    [1 - expit(2*raw), expit(2*raw)].
    Predict: binary raw >= 0 -> classes[1] else classes[0]; multiclass
    argmax-first over raw.

4.7 gradient_boosting_regressor: predict = raw = init_constant + sum over
    stages (raw[i] += lr * leaf_mean[i]); identity output, NO clipping.
    NaN -> InvalidInput.

4.8 adaboost_classifier (sklearn 1.7.2 is SAMME-only; the algorithm
    parameter is deprecated and has no effect): per estimator in order, add
    +w to the predicted class column and -w/(K-1) to every other column;
    decision = accumulated / sum(w) elementwise (each tree contributes zero total across columns). BINARY scalar (mirror sklearn op order
    exactly): d = (-acc0/norm) + (acc1/norm) where norm = sum(w), acc_c =
    the accumulated zero-sum column (+w predicted class, -w/(K-1) elsewhere): binary acc0 = A0 - A1, acc1 = A1 - A0 with A_c = sum of weights of trees predicting class c, equivalently d = 2*(A1 - A0)/norm in [-2, 2]; the negation applies to
    the already-divided column (sklearn: pred /= norm; pred[:,0] *= -1;
    pred.sum(axis=1)). Predict binary: strict d > 0 -> classes[1] else
    classes[0]; multiclass argmax-first over decision. Proba: binary
    softmax([-d, d] / 2) (i.e. p1 = expit(d)); multiclass softmax over
    d / (K - 1).

4.9 adaboost_regressor: predict = weighted median of per-tree predictions:
    sort by prediction value (stable), stable cumulative sum of weights in
    sorted order, first index with cumsum >= 0.5 * total weight; ties are
    resolved value-stable (first in the stable sort).

4.10 isolation_forest: per estimator, remap feature indices via
    estimator_features (when non-null), walk to leaf, t =
    iso_depth_term[leaf]; sum_t = sum over estimators (estimator order);
    score_samples = -(2 ^ (-(sum_t / denominator)))  [NEGATED paper score];
    decision_function = score_samples - offset; predict = -1 iff
    decision < 0 else +1. denominator = n_estimators * c(max_samples_).
    offset = fitted offset_ (contamination="auto" -> sklearn stores -0.5;
    a numeric contamination -> sklearn stores its fitted percentile).

4.11 Refusals at export AND InvalidModel in Rust (with actionable guidance):
    HistGradientBoosting* (dense histogram booster; suggest exporting a
    supported kind), any kind outside section 2, single-class classifiers,
    n_outputs > 1, custom / non-Dummy init_ (including init="zero"),
    Bagging / Stacking / Voting wrappers, algorithm="SAMME.R" (defensive;
    1.7.2 is SAMME-only), multiclass + exponential loss, per-tree classes_
    mismatch, tree arrays of unequal length or malformed indices.

## 5. Rust API conventions (copy the siblings exactly)

- src layout + error.rs: copy catboost-infer/src/{error.rs, lib.rs, model.rs,
  predict.rs} structure; Error { InvalidModel(String), InvalidInput(String),
  Io(std::io::Error) }.
- Packed-node evaluation: mirror root src/tree.rs PackedNode
  #[repr(C)] 24-byte array-of-structs style (condition f64 + left/right i32 +
  split_index u32 + flags u8). sklearn thresholds stay f64 unquantized;
  multi-class leaf values live in a side table (row-major f64), as do
  iso_depth_term arrays - keep the routing array hot and compact.
- predict_batch / predict_batch_into flat-buffer APIs, zero-alloc into
  variants (wave-6 pattern across all three crates).
- Named API: copy root src/named.rs resolve pattern - unknown feature name
  -> InvalidInput, absent name -> NaN.
- cargo feature "parallel" (rayon), default-off.
- serde_json with float_roundtrip feature MANDATORY (catboost-infer
  Cargo.toml pattern; f64 thresholds must round-trip exactly).
- Model::from_json(&str) / from_file(path).

## 6. Fixture contract (sklearn-infer/tests/parity/)

- gen_fixtures.py (captain-owned, mirrors catboost-infer/tests/parity/
  gen_fixtures.py): trains sklearn 1.7.2 models (fixed seeds), exports each
  via the shipped export_model.py, computes expected outputs from sklearn
  itself, and verifies EVERY row against a pure-python hand oracle
  (probe3_oracle.py logic) before writing.
- Per case dir fixtures/<case>/: model.json (this schema), X.csv (no header,
  comma-separated, "nan"/"inf"/"-inf" tokens), expected.csv (no header,
  columns in meta.json "columns" order, full-precision floats), meta.json.
- manifest.json at fixtures root: flat JSON array of per-case meta objects
  (catboost manifest shape) with fields: case, sklearn_version ("1.7.2"),
  kind, task (classification|regression for tree/forest/boosting/adaboost kinds; null for isolation_forest), num_features, num_classes, rows, num_trees, tolerance (1e-06),
  checks, columns, expect_error.
- "checks" (subset): "predict", "predict_proba", "decision_function",
  "score_samples". Column names: "predict", "proba_<k>", "decision_<k>"
  (binary single "decision_0"), iso "score" and "decision".
- Column layout per kind, frozen:
  DT/RF/ET cls + adaboost cls multiclass: predict, proba_0..K-1
  DT/RF/ET reg, adaboost reg, GBR: predict
  GBC binary + exponential, adaboost binary: predict, decision_0, proba_0, proba_1
  GBC multiclass: predict, decision_0..K-1, proba_0..K-1
  isolation_forest: predict, score, decision
- Parity comparator: ABSOLUTE tolerance, (a - b).abs() <= tol, tol = 1e-6
  (catboost tests/parity.rs close() pattern). Rust parse_token handles
  nan/inf tokens exactly like catboost-infer/tests/parity.rs.
- expect_error cases: meta.json "expect_error": {"error": "InvalidInput"},
  X.csv present, NO expected.csv; the harness asserts Err(InvalidInput).
- If fixtures/ is absent (early development), tests/parity.rs SKIPS (prints
  a notice, passes) instead of failing.

## 7. Export tool (sklearn-infer/export_model.py, separate coder)

Standalone CLI + importable module: pickle-load a user model, validate,
emit this schema as stable sorted JSON. Exposes SklearnExportError,
export_model_dict(model) -> dict, validate_export_dict(d), write_json(d,
path), main(argv). gen_fixtures.py imports it (dogfood guarantee: fixtures
are always in the shipped exporter format).