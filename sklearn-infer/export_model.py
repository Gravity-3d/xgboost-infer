#!/usr/bin/env python3
"""sklearn-infer model exporter.

Converts a pickled scikit-learn 1.7.2 estimator into the frozen
``sklearn-infer/1`` JSON schema (``schema.md`` sections 1-3) consumed by the
pure-Rust ``sklearn-infer`` crate.

Standalone CLI::

    python export_model.py <model.pkl> -o <model.json> [--indent N]

Importable interface (``tests/parity/gen_fixtures.py`` dogfoods exactly this):

    SklearnExportError            - every refusal raises this, never a traceback
    export_model_dict(model)      - sklearn estimator -> schema-conformant dict
    validate_export_dict(d)       - strict structural validation, raises SklearnExportError
    write_json(d, path)           - canonical stable JSON (sorted keys, compact, trailing \\n)
    main(argv=None)               - CLI entry point, returns 0/1/2

The exporter validates and refuses anything it cannot represent exactly
(schema section 4.11): HistGradientBoosting*, unknown estimators (including
Bagging/Stacking/Voting wrappers), single-class classifiers, multi-output
models, custom/non-Dummy init_ (including ``init="zero"``),
``algorithm="SAMME.R"``, multiclass + exponential loss, and structural
mismatches. Predictions must be byte-for-byte reproducible in Rust, so the
exporter never guesses: it either exports the model faithfully or refuses.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.tree import ExtraTreeClassifier, ExtraTreeRegressor

FORMAT = "sklearn-infer/1"

#: schema section 2 kinds, in the order of the schema table.
SUPPORTED_KINDS = (
    "decision_tree",
    "random_forest",
    "extra_trees",
    "gradient_boosting_classifier",
    "gradient_boosting_regressor",
    "adaboost_classifier",
    "adaboost_regressor",
    "isolation_forest",
)

_KIND_LIST = ", ".join(SUPPORTED_KINDS)

# GBR losses: sklearn 1.7.2 native strings, exported VERBATIM (schema section 2
# amendment, wave 7 commit c160a8e: the tokens ARE sklearn's loss names -
# sklearn 1.7.2 rejects the old short forms "squared"/"absolute").
_GBR_LOSSES = ("squared_error", "absolute_error", "huber", "quantile")

# np.euler_gamma, written out (schema section 3 pins the literal).
_EULER_GAMMA = 0.5772156649015329


class SklearnExportError(Exception):
    """A model cannot be exported faithfully (schema section 4.11 refusals)."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _is_int(x):
    """JSON integer (bool excluded - bool is an int subclass in python)."""
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    """JSON number (bool excluded)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite_num(x, where):
    if not _is_num(x):
        raise SklearnExportError(f"{where}: expected a number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v):
        raise SklearnExportError(f"{where}: value must be finite, got {x!r}")
    return v


def _avg_path_length_c(n):
    """c(n) exactly as sklearn ``_average_path_length`` / schema section 3."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + _EULER_GAMMA) - 2.0 * (n - 1) / n


def _require_dict(d, key, where):
    if not isinstance(d, dict):
        raise SklearnExportError(f"{where}: expected an object, got {type(d).__name__}")
    if key not in d:
        raise SklearnExportError(f"{where}: missing required key {key!r}")
    return d[key]


def _check_single_output(tree, where):
    n_out = getattr(tree, "n_outputs", 1)
    if n_out != 1:
        raise SklearnExportError(
            f"{where}: multi-output models are not supported (n_outputs={n_out}); "
            "export one model per output column"
        )


def _feature_names(model):
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return None
    names = [str(s) for s in names]
    n = int(model.n_features_in_)
    if len(names) != n:
        raise SklearnExportError(
            f"feature_names_in_ has {len(names)} entries but n_features_in_ is {n}"
        )
    return names


def _classes(model, where):
    classes = model.classes_.tolist()
    if len(classes) < 2:
        raise SklearnExportError(
            f"{where}: single-class classifier (classes_={classes!r}); "
            "classification needs at least 2 classes"
        )
    if any(isinstance(c, bool) for c in classes):
        raise SklearnExportError(
            f"{where}: boolean class labels {classes!r} are not JSON numbers or strings; "
            "cast y to int (e.g. y.astype(int)) and refit"
        )
    if any(isinstance(c, str) for c in classes) and not all(isinstance(c, str) for c in classes):
        raise SklearnExportError(f"{where}: mixed string/numeric class labels {classes!r}")
    return classes


def _per_tree_classes_match(model, where):
    """RF/ET/AdaBoost: every tree classes_ equals the ensemble classes_ BY VALUE."""
    ensemble = model.classes_.tolist()
    for i, est in enumerate(model.estimators_):
        tree_classes = est.classes_.tolist()
        if tree_classes != ensemble:
            raise SklearnExportError(
                f"{where}: tree {i} classes_ {tree_classes!r} != ensemble classes_ "
                f"{ensemble!r} (sklearn forests always fit trees on the full label set; "
                "a mismatch means the model was modified after fit)"
            )


# ---------------------------------------------------------------------------
# TREE export (schema section 3)
# ---------------------------------------------------------------------------

def _export_tree(tree, *, classification):
    """Export one sklearn ``Tree`` to the schema TREE object.

    classification=True  -> values rows are K-wide class proportions
                            (leaf rows re-normalized to row / row sum,
                            interior rows as sklearn stores them)
    classification=False -> values rows are 1-wide raw leaf means, as-is
    """
    _check_single_output(tree, "tree")
    state = tree.__getstate__()
    nodes = state["nodes"]
    values = state["values"]
    n_nodes = int(len(nodes))
    if len(values) != n_nodes:
        raise SklearnExportError(
            f"tree corrupt: values has {len(values)} rows but {n_nodes} nodes"
        )

    left = [int(x) for x in nodes["left_child"]]
    right = [int(x) for x in nodes["right_child"]]
    feature = [-1 if int(x) == -2 else int(x) for x in nodes["feature"]]  # -2 -> -1
    threshold = [float(x) for x in nodes["threshold"]]
    missing_go_to_left = [bool(x) for x in nodes["missing_go_to_left"]]

    for i in range(n_nodes):
        if not math.isfinite(threshold[i]):
            raise SklearnExportError(
                f"node {i}: non-finite threshold {threshold[i]!r}; the model was fit on "
                "infinite feature values and cannot be stored as JSON"
            )
        if left[i] == -1:  # leaf (sklearn marks left == right == -1)
            if right[i] != -1:
                raise SklearnExportError(
                    f"node {i}: corrupt leaf marker (left=-1, right={right[i]})"
                )
        else:
            if not (0 <= left[i] < n_nodes) or not (0 <= right[i] < n_nodes) or left[i] == right[i]:
                raise SklearnExportError(
                    f"node {i}: corrupt child indices (left={left[i]}, right={right[i]})"
                )

    out_rows = []
    for i in range(n_nodes):
        row = [float(v) for v in values[i][0]]  # values[i] has shape (1, K)
        if classification and left[i] == -1:
            s = math.fsum(row)
            if s > 0.0:
                row = [v / s for v in row]
        out_rows.append(row)

    out = {
        "left": left,
        "right": right,
        "feature": feature,
        "threshold": threshold,
        "missing_go_to_left": missing_go_to_left,
        "values": out_rows,
    }
    return out, [int(x) for x in nodes["n_node_samples"]], left, right, feature


def _export_iso_tree(tree):
    """IsoForest tree: regression-style values + the folded per-node depth term."""
    out, n_samples, left, right, _feature = _export_tree(tree, classification=False)
    n_nodes = len(out["left"])
    depth = [0.0] * n_nodes
    depth[0] = 1.0  # depth_1based(root) = 1
    seen = [False] * n_nodes
    seen[0] = True
    stack = [0]
    while stack:
        i = stack.pop()
        for child in (left[i], right[i]):
            if child == -1:
                continue
            if seen[child]:  # impossible in a tree; guards against cycles
                raise SklearnExportError(f"node {i}: cycle in child indices at node {child}")
            seen[child] = True
            depth[child] = depth[i] + 1.0
            stack.append(child)
    if not all(seen):
        orphan = seen.index(False)
        raise SklearnExportError(f"node {orphan}: not reachable from the root")
    out["iso_depth_term"] = [
        depth[i] + _avg_path_length_c(n_samples[i]) - 1.0 for i in range(n_nodes)
    ]
    return out


# ---------------------------------------------------------------------------
# per-kind export handlers
# ---------------------------------------------------------------------------

def _n_features(model, where):
    n = getattr(model, "n_features_in_", None)
    if n is None:
        raise SklearnExportError(f"{where}: model is not fitted (no n_features_in_)")
    n = int(n)
    if n < 1:
        raise SklearnExportError(f"{where}: invalid n_features_in_={n}")
    return n


def _export_decision_tree(model):
    classification = hasattr(model, "classes_")
    kind = "decision_tree"
    n_features = _n_features(model, kind)
    payload = {"task": "classification" if classification else "regression"}
    if classification:
        payload["classes"] = _classes(model, kind)
    _check_single_output(model.tree_, kind)
    tree, _, _, _, feature = _export_tree(model.tree_, classification=classification)
    _check_feature_range(feature, n_features, kind)
    payload["tree"] = tree
    return _envelope(kind, n_features, model, payload)


def _export_forest(model, kind):
    classification = hasattr(model, "classes_")
    n_features = _n_features(model, kind)
    n_out = getattr(model, "n_outputs_", 1)
    if n_out != 1:
        raise SklearnExportError(
            f"{kind}: multi-output models are not supported (n_outputs={n_out}); "
            "export one model per output column"
        )
    payload = {"task": "classification" if classification else "regression"}
    if classification:
        payload["classes"] = _classes(model, kind)
        _per_tree_classes_match(model, kind)
    trees = []
    for i, est in enumerate(model.estimators_):
        tree, _, _, _, feature = _export_tree(est.tree_, classification=classification)
        _check_feature_range(feature, n_features, f"{kind} tree {i}")
        trees.append(tree)
    payload["trees"] = trees
    return _envelope(kind, n_features, model, payload)


def _export_gbc(model):
    kind = "gradient_boosting_classifier"
    n_features = _n_features(model, kind)
    classes = _classes(model, kind)
    k = len(classes)
    loss = getattr(model, "loss", None)
    if loss not in ("log_loss", "exponential"):
        raise SklearnExportError(
            f"{kind}: unsupported loss {loss!r} (expected 'log_loss' or 'exponential')"
        )
    if loss == "exponential" and k > 2:
        raise SklearnExportError(
            f"{kind}: loss='exponential' is binary-only but the model has {k} classes "
            "(sklearn refuses to fit this; the model was modified after fit)"
        )
    init = getattr(model, "init_", None)
    if not isinstance(init, DummyClassifier):
        raise SklearnExportError(
            f"{kind}: init_ is {init!r} ({type(init).__name__}); only the default "
            "DummyClassifier init is supported. Refit with the default init - the "
            "constructor arg init='zero' and custom warm-start estimators are refused "
            "because their raw-prediction offset is not representable in this schema"
        )
    init_prior = [float(x) for x in init.class_prior_]
    if len(init_prior) != k:
        raise SklearnExportError(
            f"{kind}: init_ class_prior_ has {len(init_prior)} entries but there are {k} classes"
        )
    stages = []
    for s, stage in enumerate(model.estimators_):
        k_prime = len(stage)
        expected = 1 if k == 2 else k
        if k_prime != expected:
            raise SklearnExportError(
                f"{kind}: stage {s} has {k_prime} trees, expected {expected} "
                "(binary stages carry exactly 1 tree, multiclass stages K trees)"
            )
        trees = []
        for est in stage:
            _check_single_output(est.tree_, f"{kind} stage {s}")
            tree, _, _, _, feature = _export_tree(est.tree_, classification=False)
            _check_feature_range(feature, n_features, f"{kind} stage {s}")
            trees.append(tree)
        stages.append(trees)
    payload = {
        "classes": classes,
        "loss": loss,
        "learning_rate": float(model.learning_rate),
        "init_prior": init_prior,
        "trees": stages,
    }
    return _envelope(kind, n_features, model, payload)


def _export_gbr(model):
    kind = "gradient_boosting_regressor"
    n_features = _n_features(model, kind)
    loss = getattr(model, "loss", None)
    if loss not in _GBR_LOSSES:
        raise SklearnExportError(
            f"{kind}: unsupported loss {loss!r} (expected one of {sorted(_GBR_LOSSES)})"
        )
    init = getattr(model, "init_", None)
    if not isinstance(init, DummyRegressor):
        raise SklearnExportError(
            f"{kind}: init_ is {init!r} ({type(init).__name__}); only the default "
            "DummyRegressor init is supported. Refit with the default init - the "
            "constructor arg init='zero' and custom warm-start estimators are refused "
            "because their constant offset is not representable in this schema"
        )
    init_constant = float(init.constant_[0][0])
    trees = []
    for s, stage in enumerate(model.estimators_):
        if len(stage) != 1:
            raise SklearnExportError(
                f"{kind}: stage {s} has {len(stage)} trees, expected 1"
            )
        est = stage[0]
        _check_single_output(est.tree_, f"{kind} stage {s}")
        tree, _, _, _, feature = _export_tree(est.tree_, classification=False)
        _check_feature_range(feature, n_features, f"{kind} stage {s}")
        trees.append(tree)
    payload = {
        "loss": loss,
        "learning_rate": float(model.learning_rate),
        "init_constant": init_constant,
        "trees": trees,
    }
    return _envelope(kind, n_features, model, payload)


def _export_adaboost(model, kind):
    n_features = _n_features(model, kind)
    if getattr(model, "algorithm", None) == "SAMME.R":
        raise SklearnExportError(
            f"{kind}: algorithm='SAMME.R' is not supported (scikit-learn 1.7.2 is "
            "SAMME-only; refit with the default algorithm)"
        )
    classification = kind == "adaboost_classifier"
    payload = {}
    if classification:
        payload["classes"] = _classes(model, kind)
        _per_tree_classes_match(model, kind)
    weights = [float(w) for w in model.estimator_weights_]
    trees = []
    for i, est in enumerate(model.estimators_):
        _check_single_output(est.tree_, f"{kind} tree {i}")
        tree, _, _, _, feature = _export_tree(est.tree_, classification=classification)
        _check_feature_range(feature, n_features, f"{kind} tree {i}")
        trees.append(tree)
    if len(weights) > len(trees):
        # sklearn early-stops on a perfect fit and pads estimator_weights_ with
        # trailing zeros; zero weights contribute nothing (schema 4.8/4.9), so
        # truncating them is exactly faithful. Non-zero orphans are a mismatch.
        extra = weights[len(trees):]
        if any(w != 0.0 for w in extra):
            raise SklearnExportError(
                f"{kind}: {len(weights)} estimator_weights_ for {len(trees)} trees and the "
                f"excess weights are non-zero {extra!r}; model was modified after fit"
            )
        weights = weights[: len(trees)]
    if len(weights) != len(trees):
        raise SklearnExportError(
            f"{kind}: {len(weights)} estimator_weights_ for {len(trees)} trees"
        )
    if all(w == 0.0 for w in weights):
        raise SklearnExportError(
            f"{kind}: all estimator weights are zero; the ensemble cannot predict"
        )
    payload["weights"] = weights
    payload["trees"] = trees
    return _envelope(kind, n_features, model, payload)


def _check_feature_range(feature, n_features, where):
    for f in feature:
        if f != -1 and not (0 <= f < n_features):
            raise SklearnExportError(
                f"{where}: feature index {f} out of range [0, {n_features})"
            )


def _export_isolation_forest(model):
    kind = "isolation_forest"
    n_features = _n_features(model, kind)
    n_estimators = len(model.estimators_)
    if n_estimators < 1:
        raise SklearnExportError(f"{kind}: model has no trees")
    features_per_tree = [
        [int(j) for j in feats] for feats in model.estimators_features_
    ]
    max_features = getattr(model, "max_features", 1.0)
    if isinstance(max_features, bool) or not isinstance(max_features, (int, float)):
        raise SklearnExportError(
            f"{kind}: invalid max_features {max_features!r} (use a float fraction "
            "or an integer feature count)"
        )
    if max_features < 0:
        raise SklearnExportError(f"{kind}: invalid max_features {max_features!r} (negative)")
    # Frozen pin: remap whenever the trees saw feature SUBSETS. A float
    # max_features selects subsets iff < 1.0; an integer count iff < n_features.
    if isinstance(max_features, int):
        remap = max_features < n_features
    else:
        remap = max_features < 1.0
    if remap:
        estimator_features = features_per_tree
        for i, subset in enumerate(estimator_features):
            if not subset:
                raise SklearnExportError(f"{kind} tree {i}: empty feature subset")
            for j in subset:
                if not 0 <= j < n_features:
                    raise SklearnExportError(
                        f"{kind} tree {i}: feature index {j} out of range [0, {n_features})"
                    )
            if len(set(subset)) != len(subset):
                raise SklearnExportError(f"{kind} tree {i}: duplicate feature indices {subset}")
    else:
        # Every tree saw all features (max_features >= n_features), so the
        # local indices are already global and no remap is shipped.
        if any(subset != list(range(n_features)) for subset in features_per_tree):
            raise SklearnExportError(
                f"{kind}: trees were fit on feature subsets that do not match "
                f"max_features={max_features!r}; model was modified after fit"
            )
        estimator_features = None
    trees = []
    for i, est in enumerate(model.estimators_):
        tree = _export_iso_tree(est.tree_)
        hi = (
            len(estimator_features[i])
            if estimator_features is not None
            else n_features
        )
        _check_feature_range(tree["feature"], hi, f"{kind} tree {i}")
        trees.append(tree)
    max_samples_ = getattr(model, "max_samples_", None)
    if max_samples_ is None:
        raise SklearnExportError(f"{kind}: model is not fitted (no max_samples_)")
    payload = {
        "trees": trees,
        "estimator_features": estimator_features,
        "denominator": float(n_estimators) * _avg_path_length_c(int(max_samples_)),
        "offset": float(model.offset_),
    }
    return _envelope(kind, n_features, model, payload)


def _envelope(kind, n_features, model, payload):
    env = {
        "format": FORMAT,
        "kind": kind,
        "n_features": n_features,
        "feature_names": _feature_names(model),
    }
    env.update(payload)
    return env


# (class, handler) dispatch - ExtraTree* are DecisionTree* subclasses and are
# exported as single decision_tree models, which they are.
_DISPATCH = (
    (RandomForestClassifier, lambda m: _export_forest(m, "random_forest")),
    (RandomForestRegressor, lambda m: _export_forest(m, "random_forest")),
    (ExtraTreesClassifier, lambda m: _export_forest(m, "extra_trees")),
    (ExtraTreesRegressor, lambda m: _export_forest(m, "extra_trees")),
    (GradientBoostingClassifier, _export_gbc),
    (GradientBoostingRegressor, _export_gbr),
    (AdaBoostClassifier, lambda m: _export_adaboost(m, "adaboost_classifier")),
    (AdaBoostRegressor, lambda m: _export_adaboost(m, "adaboost_regressor")),
    (IsolationForest, _export_isolation_forest),
    (DecisionTreeClassifier, _export_decision_tree),
    (DecisionTreeRegressor, _export_decision_tree),
)


# ---------------------------------------------------------------------------
# public interface
# ---------------------------------------------------------------------------

def export_model_dict(model):
    """Export a fitted scikit-learn estimator to a schema-conformant dict."""
    if model is None or isinstance(model, (str, bytes, int, float, bool, dict, list, tuple)):
        raise SklearnExportError(
            f"not a scikit-learn estimator: got {type(model).__name__}; "
            "pickle the fitted estimator (e.g. pickle.dump(model, fh)) first"
        )
    if isinstance(model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)):
        raise SklearnExportError(
            f"HistGradientBoosting* is a dense histogram booster and is not supported. "
            f"Supported kinds: {_KIND_LIST}. "
            "Export a supported kind instead (e.g. GradientBoosting*, RandomForest*, "
            "HistGradientBoosting has no equivalent here)"
        )
    for cls, handler in _DISPATCH:
        if isinstance(model, cls):
            return handler(model)
    raise SklearnExportError(
        f"unsupported estimator type {type(model).__module__}.{type(model).__name__}. "
        f"Supported kinds: {_KIND_LIST}. Bagging/Stacking/Voting wrappers and other "
        "meta-estimators are not supported; export the underlying fitted estimators "
        "individually instead"
    )


# --- validation (schema sections 1-3, closed-world) -------------------------

_TREE_KEYS = {
    "left",
    "right",
    "feature",
    "threshold",
    "missing_go_to_left",
    "values",
    "iso_depth_term",  # isolation_forest only, enforced below
}
_TASK_KINDS = {"decision_tree", "random_forest", "extra_trees"}

_ENVELOPE_KEYS = {
    "format",
    "kind",
    "n_features",
    "feature_names",
    "task",
    "classes",
    "tree",
    "trees",
    "loss",
    "learning_rate",
    "init_prior",
    "init_constant",
    "weights",
    "estimator_features",
    "denominator",
    "offset",
}


def _validate_classes(classes, where):
    if not isinstance(classes, list):
        raise SklearnExportError(f"{where}: 'classes' must be a list, got {type(classes).__name__}")
    if len(classes) < 2:
        raise SklearnExportError(
            f"{where}: classifiers need at least 2 classes, got {classes!r}"
        )
    all_str = all(isinstance(c, str) for c in classes)
    all_num = all(_is_num(c) for c in classes)
    if not (all_str or all_num):
        raise SklearnExportError(
            f"{where}: class labels must be JSON numbers or strings, got {classes!r}"
        )


def _validate_tree(tree, feat_hi, width, allow_iso, where):
    if not isinstance(tree, dict):
        raise SklearnExportError(f"{where}: tree must be an object, got {type(tree).__name__}")
    unknown = set(tree) - _TREE_KEYS
    if unknown:
        raise SklearnExportError(f"{where}: unknown tree key(s) {sorted(unknown)}")
    arrays = {}
    for key in ("left", "right", "feature", "threshold", "missing_go_to_left", "values"):
        arrays[key] = _require_dict(tree, key, where)
    left = arrays["left"]
    if not isinstance(left, list) or not left:
        raise SklearnExportError(f"{where}: 'left' must be a non-empty list")
    n = len(left)
    for key in ("right", "feature", "threshold", "missing_go_to_left", "values"):
        arr = arrays[key]
        if not isinstance(arr, list) or len(arr) != n:
            actual = len(arr) if isinstance(arr, list) else type(arr).__name__
            raise SklearnExportError(
                f"{where}: array {key!r} has length {actual}, expected {n} "
                "(all tree arrays must have equal length)"
            )
    right = arrays["right"]
    feature = arrays["feature"]
    for i, (l, r, f) in enumerate(zip(left, right, feature)):
        if not (_is_int(l) and _is_int(r)):
            raise SklearnExportError(f"{where}: node {i}: left/right must be integers")
        if not (_is_int(f)):
            raise SklearnExportError(f"{where}: node {i}: 'feature' must be an integer")
        if l == -1:  # leaf
            if r != -1:
                raise SklearnExportError(
                    f"{where}: node {i}: leaf must have right == -1, got {r}"
                )
            if f != -1:
                raise SklearnExportError(
                    f"{where}: node {i}: leaf must have feature == -1, got {f}"
                )
        else:
            if not (0 <= l < n) or not (0 <= r < n):
                raise SklearnExportError(
                    f"{where}: node {i}: child index out of range (left={l}, right={r}, nodes={n})"
                )
            if l == r:
                raise SklearnExportError(f"{where}: node {i}: left == right == {l}")
            if l <= i or r <= i:
                raise SklearnExportError(
                    f"{where}: node {i}: child index must exceed the parent index "
                    f"(preorder; left={l}, right={r})"
                )
            if not (0 <= f < feat_hi):
                raise SklearnExportError(
                    f"{where}: node {i}: feature index {f} out of range [0, {feat_hi})"
                )
    for i, t in enumerate(arrays["threshold"]):
        _finite_num(t, f"{where} node {i} threshold")
    for i, b in enumerate(arrays["missing_go_to_left"]):
        if not isinstance(b, bool):
            raise SklearnExportError(
                f"{where}: node {i}: missing_go_to_left must be true/false, got {b!r}"
            )
    values = arrays["values"]
    for i, row in enumerate(values):
        if not isinstance(row, list) or len(row) != width:
            actual = len(row) if isinstance(row, list) else type(row).__name__
            raise SklearnExportError(
                f"{where}: node {i}: values row has width {actual}, expected {width}"
            )
        for j, v in enumerate(row):
            _finite_num(v, f"{where} node {i} values[{j}]")
    # every node reachable from the root, no cycles (preorder: children > parent)
    seen = [False] * n
    seen[0] = True
    stack = [0]
    while stack:
        i = stack.pop()
        for child in (left[i], right[i]):
            if child == -1:
                continue
            if seen[child]:
                raise SklearnExportError(
                    f"{where}: node {i}: node {child} has more than one parent (corrupt tree)"
                )
            seen[child] = True
            stack.append(child)
    if not all(seen):
        orphan = seen.index(False)
        raise SklearnExportError(f"{where}: node {orphan} is not reachable from the root")
    has_iso = "iso_depth_term" in tree
    if allow_iso:
        if not has_iso:
            raise SklearnExportError(f"{where}: isolation_forest trees require 'iso_depth_term'")
        terms = tree["iso_depth_term"]
        if not isinstance(terms, list) or len(terms) != n:
            actual = len(terms) if isinstance(terms, list) else type(terms).__name__
            raise SklearnExportError(
                f"{where}: 'iso_depth_term' has length {actual}, expected {n}"
            )
        for i, t in enumerate(terms):
            _finite_num(t, f"{where} node {i} iso_depth_term")
    elif has_iso:
        raise SklearnExportError(
            f"{where}: 'iso_depth_term' is only valid for isolation_forest trees"
        )


def _unknown_envelope_keys(d, kind):
    unknown = set(d) - _ENVELOPE_KEYS
    if unknown:
        raise SklearnExportError(
            f"unknown envelope key(s) {sorted(unknown)} for kind {kind!r}"
        )
    if "task" in d and kind not in _TASK_KINDS:
        raise SklearnExportError(
            f"'task' is only defined for decision_tree/random_forest/extra_trees, "
            f"not for kind {kind!r}"
        )


def validate_export_dict(d):
    """Validate a schema dict strictly; raise SklearnExportError on any deviation."""
    if not isinstance(d, dict):
        raise SklearnExportError(f"model must be a JSON object, got {type(d).__name__}")
    fmt = _require_dict(d, "format", "model")
    if fmt != FORMAT:
        raise SklearnExportError(
            f"model: unsupported format {fmt!r} (expected {FORMAT!r})"
        )
    kind = _require_dict(d, "kind", "model")
    if kind not in SUPPORTED_KINDS:
        raise SklearnExportError(
            f"model: unknown kind {kind!r}; supported kinds: {_KIND_LIST}"
        )
    n_features = _require_dict(d, "n_features", "model")
    if not _is_int(n_features) or n_features < 1:
        raise SklearnExportError(
            f"model: 'n_features' must be a positive integer, got {n_features!r}"
        )
    names = _require_dict(d, "feature_names", "model")
    if names is not None:
        if not isinstance(names, list) or any(not isinstance(s, str) for s in names):
            raise SklearnExportError(
                "model: 'feature_names' must be null or a list of strings"
            )
        if len(names) != n_features:
            raise SklearnExportError(
                f"model: 'feature_names' has {len(names)} entries, expected {n_features}"
            )

    _unknown_envelope_keys(d, kind)
    is_cls = (kind in _TASK_KINDS and d.get("task") == "classification") or kind in (
        "gradient_boosting_classifier",
        "adaboost_classifier",
    )

    if kind in _TASK_KINDS:
        task = _require_dict(d, "task", f"{kind}")
        if task not in ("classification", "regression"):
            raise SklearnExportError(
                f"{kind}: 'task' must be 'classification' or 'regression', got {task!r}"
            )
    if is_cls:
        _validate_classes(_require_dict(d, "classes", kind), kind)
    elif "classes" in d:
        raise SklearnExportError(
            f"{kind}: 'classes' is only valid for classification models"
        )

    width = len(d["classes"]) if ("classes" in d and isinstance(d["classes"], list)) else 1

    if kind == "decision_tree":
        tree = _require_dict(d, "tree", kind)
        _validate_tree(tree, n_features, width, allow_iso=False, where=kind)
        return

    if kind in ("random_forest", "extra_trees"):
        trees = _require_dict(d, "trees", kind)
        if not isinstance(trees, list) or not trees:
            raise SklearnExportError(f"{kind}: 'trees' must be a non-empty list")
        for i, tree in enumerate(trees):
            _validate_tree(tree, n_features, width, allow_iso=False, where=f"{kind} tree {i}")
        return

    if kind == "gradient_boosting_classifier":
        classes = d["classes"]
        k = len(classes)
        loss = _require_dict(d, "loss", kind)
        if loss not in ("log_loss", "exponential"):
            raise SklearnExportError(
                f"{kind}: 'loss' must be 'log_loss' or 'exponential', got {loss!r}"
            )
        if loss == "exponential" and k > 2:
            raise SklearnExportError(
                f"{kind}: loss='exponential' is binary-only but there are {k} classes"
            )
        lr = _require_dict(d, "learning_rate", kind)
        _finite_num(lr, f"{kind} learning_rate")
        init_prior = _require_dict(d, "init_prior", kind)
        if not isinstance(init_prior, list) or len(init_prior) != k:
            actual = len(init_prior) if isinstance(init_prior, list) else type(init_prior).__name__
            raise SklearnExportError(
                f"{kind}: 'init_prior' must have one entry per class ({k}), got {actual}"
            )
        for i, p in enumerate(init_prior):
            _finite_num(p, f"{kind} init_prior[{i}]")
        stages = _require_dict(d, "trees", kind)
        if not isinstance(stages, list) or not stages:
            raise SklearnExportError(f"{kind}: 'trees' must be a non-empty list of stages")
        expected = 1 if k == 2 else k
        for s, stage in enumerate(stages):
            if not isinstance(stage, list) or len(stage) != expected:
                actual = len(stage) if isinstance(stage, list) else type(stage).__name__
                raise SklearnExportError(
                    f"{kind}: stage {s} must have exactly {expected} tree(s), got {actual}"
                )
            for t_i, tree in enumerate(stage):
                _validate_tree(
                    tree, n_features, 1, allow_iso=False,
                    where=f"{kind} stage {s} tree {t_i}",
                )
        return

    if kind == "gradient_boosting_regressor":
        loss = _require_dict(d, "loss", kind)
        if loss not in _GBR_LOSSES:
            raise SklearnExportError(
                f"{kind}: 'loss' must be one of {', '.join(map(repr, _GBR_LOSSES))}, got {loss!r}"
            )
        lr = _require_dict(d, "learning_rate", kind)
        _finite_num(lr, f"{kind} learning_rate")
        init_constant = _require_dict(d, "init_constant", kind)
        _finite_num(init_constant, f"{kind} init_constant")
        trees = _require_dict(d, "trees", kind)
        if not isinstance(trees, list) or not trees:
            raise SklearnExportError(f"{kind}: 'trees' must be a non-empty list")
        for i, tree in enumerate(trees):
            _validate_tree(tree, n_features, 1, allow_iso=False, where=f"{kind} tree {i}")
        return

    if kind in ("adaboost_classifier", "adaboost_regressor"):
        weights = _require_dict(d, "weights", kind)
        if not isinstance(weights, list) or not weights:
            raise SklearnExportError(f"{kind}: 'weights' must be a non-empty list")
        for i, w in enumerate(weights):
            _finite_num(w, f"{kind} weights[{i}]")
        trees = _require_dict(d, "trees", kind)
        if not isinstance(trees, list) or not trees:
            raise SklearnExportError(f"{kind}: 'trees' must be a non-empty list")
        if len(weights) != len(trees):
            raise SklearnExportError(
                f"{kind}: {len(weights)} weights for {len(trees)} trees (must match)"
            )
        for i, tree in enumerate(trees):
            _validate_tree(tree, n_features, width, allow_iso=False, where=f"{kind} tree {i}")
        return

    if kind == "isolation_forest":
        trees = _require_dict(d, "trees", kind)
        if not isinstance(trees, list) or not trees:
            raise SklearnExportError(f"{kind}: 'trees' must be a non-empty list")
        est_features = _require_dict(d, "estimator_features", kind)
        if est_features is not None:
            if not isinstance(est_features, list) or len(est_features) != len(trees):
                raise SklearnExportError(
                    f"{kind}: 'estimator_features' must be null or one list per tree "
                    f"({len(trees)} trees)"
                )
            for i, subset in enumerate(est_features):
                if not isinstance(subset, list) or not subset:
                    raise SklearnExportError(f"{kind} tree {i}: feature subset must be a non-empty list")
                for j in subset:
                    if not _is_int(j) or not 0 <= j < n_features:
                        raise SklearnExportError(
                            f"{kind} tree {i}: feature index {j!r} out of range [0, {n_features})"
                        )
        denominator = _require_dict(d, "denominator", kind)
        denominator = _finite_num(denominator, f"{kind} denominator")
        if denominator <= 0:
            raise SklearnExportError(f"{kind}: 'denominator' must be positive, got {denominator}")
        offset = _require_dict(d, "offset", kind)
        _finite_num(offset, f"{kind} offset")
        for i, tree in enumerate(trees):
            feat_hi = len(est_features[i]) if est_features is not None else n_features
            _validate_tree(tree, feat_hi, 1, allow_iso=True, where=f"{kind} tree {i}")
        return

    raise SklearnExportError(f"model: unhandled kind {kind!r}")  # unreachable


def write_json(d, path, indent=None):
    """Serialize to canonical stable JSON: sorted keys, trailing newline."""
    validate_export_dict(d)
    if indent is None:
        text = json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)
    else:
        text = json.dumps(
            d, sort_keys=True, indent=indent, separators=(",", ": "), allow_nan=False
        )
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")


def _load_pickle(path):
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except OSError:
        raise  # missing/unreadable file: a clean OS error is the right report
    except Exception as e:
        raise SklearnExportError(
            f"could not unpickle {path!r}: {type(e).__name__}: {e}. Make sure the file "
            "is a pickle of a fitted scikit-learn estimator and that the module that "
            "defined it is importable"
        ) from None


def main(argv=None):
    """CLI entry point: export a pickled sklearn model to model.json."""
    ap = argparse.ArgumentParser(
        prog="export_model.py",
        description="Export a pickled scikit-learn 1.7.2 estimator to the "
        "sklearn-infer/1 JSON schema for pure-Rust inference.",
    )
    ap.add_argument("model", help="path to a pickled, fitted scikit-learn estimator")
    ap.add_argument("-o", "--output", required=True, help="output model.json path")
    ap.add_argument(
        "--indent", type=int, default=None, metavar="N",
        help="pretty-print the JSON with N-space indent (default: compact)",
    )
    args = ap.parse_args(argv)
    try:
        model = _load_pickle(args.model)
        d = export_model_dict(model)
        validate_export_dict(d)
        write_json(d, args.output, indent=args.indent)
    except (SklearnExportError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(
        f"wrote {args.output} (kind={d['kind']}, n_features={d['n_features']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
