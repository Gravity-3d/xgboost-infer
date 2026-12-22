#!/usr/bin/env python3
"""Hardening battery for sklearn-infer/export_model.py.

Self-contained: run with any python that has scikit-learn 1.7.2 + numpy +
pandas (the pinned venv). Exercises three fronts:

  A. every supported kind trains, exports, and satisfies schema.md 1-3
     (envelope / payload / TREE invariant spot-checks, plus two semantic
     spot-checks: DT routing parity against sklearn, iso_depth_term recompute)
  B. attacks - corrupt pickles, wrong objects, sabotaged models - must all be
     refused with a CLEAN error (SklearnExportError, or sklearn's own
     ValueError/OSError when the refusal happens at fit/pickle time), never an
     unhandled traceback
  C. mutation fuzz-lite on validate_export_dict: ~50 deterministic mutations
     of valid exports must each be rejected with a precise message

Exit code 0 iff every check is green. Prints PASS/FAIL per check and a final
tally.
"""

import copy
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import traceback
import warnings

import numpy as np

warnings.simplefilter("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_SKLEARN_INFER = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _SKLEARN_INFER)

import export_model as em  # noqa: E402

from sklearn.cluster import KMeans  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #

_PASSED = []
_FAILED = []


def check(name, fn):
    try:
        fn()
    except AssertionError as e:
        _FAILED.append((name, f"assertion: {e}"))
        print(f"  FAIL {name}: {e}")
    except Exception as e:
        _FAILED.append((name, f"unhandled {type(e).__name__}: {e} (traceback class)"))
        print(f"  FAIL {name}: unhandled {type(e).__name__}: {e}")
        traceback.print_exc()
    else:
        _PASSED.append(name)
        print(f"  pass {name}")


def expect_export_error(name, fn, allowed=(em.SklearnExportError,), note=""):
    """The attack must be refused cleanly. sklearn fit-time ValueErrors count
    as clean (the exporter never sees the model); anything else is a bug."""
    try:
        fn()
    except allowed as e:
        _PASSED.append(name)
        suffix = f" [{note}]" if note else ""
        print(f"  pass {name} ({type(e).__name__}: {str(e)[:70]}){suffix}")
    except Exception as e:
        _FAILED.append((name, f"unhandled {type(e).__name__}: {e} (traceback class)"))
        print(f"  FAIL {name}: unhandled {type(e).__name__}: {e}")
        traceback.print_exc()
    else:
        _FAILED.append((name, "no error raised"))
        print(f"  FAIL {name}: no error raised")


def assert_valid(d, note=""):
    try:
        em.validate_export_dict(d)
    except em.SklearnExportError as e:
        raise AssertionError(f"valid export rejected ({note}): {e}")


def expect_invalid(name, d):
    """One mutation: validate_export_dict must reject it with a message."""
    try:
        em.validate_export_dict(d)
    except em.SklearnExportError as e:
        if not str(e):
            _FAILED.append((name, "empty error message"))
            print(f"  FAIL {name}: empty error message")
        else:
            _PASSED.append(name)
            print(f"  pass {name} -> {str(e)[:70]}")
    except Exception as e:
        _FAILED.append((name, f"unhandled {type(e).__name__}: {e}"))
        print(f"  FAIL {name}: unhandled {type(e).__name__}: {e}")
    else:
        _FAILED.append((name, "mutation NOT rejected"))
        print(f"  FAIL {name}: mutation NOT rejected")


def expect_cli_rc1(name, model_path, out_path):
    """main() must return 1 cleanly (no exception = no traceback) for a bad
    input file, and must be recorded like any other refusal."""
    try:
        rc = em.main([model_path, "-o", out_path])
    except Exception as e:
        _FAILED.append((name, f"CLI raised {type(e).__name__}: {e} (traceback class)"))
        print(f"  FAIL {name}: CLI raised {type(e).__name__}: {e}")
        traceback.print_exc()
        return
    if rc == 1:
        _PASSED.append(name)
        print(f"  pass {name} (clean rc=1)")
    else:
        _FAILED.append((name, f"rc {rc} != 1"))
        print(f"  FAIL {name}: rc {rc} != 1")


# --------------------------------------------------------------------------- #
# shared training data (fixed seeds; deterministic)
# --------------------------------------------------------------------------- #

RNG = np.random.default_rng(7)
X = RNG.normal(size=(140, 4))
Y3 = np.digitize(X[:, 0] + X[:, 1], [-0.8, 0.8])  # 3 classes
YB = (X[:, 0] > 0).astype(int)                    # binary (perfectly separable!)
YR = X[:, 0] * 1.5 - X[:, 1] + 0.1 * RNG.normal(size=140)
XPROBE = RNG.normal(size=(6, 4))

import pandas as pd  # noqa: E402

DF = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(4)])


def trained_models():
    return {
        "dt_cls": DecisionTreeClassifier(max_depth=3, random_state=0).fit(DF, Y3),
        "dt_reg": DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, YR),
        "rf_cls": RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0).fit(X, Y3),
        "rf_reg": RandomForestRegressor(n_estimators=4, max_depth=3, random_state=0).fit(X, YR),
        "et_cls": ExtraTreesClassifier(n_estimators=4, max_depth=3, random_state=0).fit(X, Y3),
        "et_reg": ExtraTreesRegressor(n_estimators=4, max_depth=3, random_state=0).fit(X, YR),
        "gbc_bin": GradientBoostingClassifier(n_estimators=5, random_state=0).fit(X, YB),
        "gbc_multi": GradientBoostingClassifier(n_estimators=4, random_state=0).fit(X, Y3),
        "gbc_exp": GradientBoostingClassifier(n_estimators=4, loss="exponential", random_state=0).fit(X, YB),
        "gbr_squared": GradientBoostingRegressor(n_estimators=5, random_state=0).fit(X, YR),
        "gbr_absolute": GradientBoostingRegressor(n_estimators=4, loss="absolute_error", random_state=0).fit(X, YR),
        "gbr_huber": GradientBoostingRegressor(n_estimators=4, loss="huber", random_state=0).fit(X, YR),
        "gbr_quantile": GradientBoostingRegressor(n_estimators=4, loss="quantile", alpha=0.3, random_state=0).fit(X, YR),
        "ada_bin": AdaBoostClassifier(n_estimators=6, random_state=0).fit(X, YB),
        "ada_multi": AdaBoostClassifier(n_estimators=5, random_state=0).fit(X, Y3),
        "ada_reg": AdaBoostRegressor(n_estimators=6, random_state=0).fit(X, YR),
        "iso_default": IsolationForest(n_estimators=6, random_state=0).fit(X),
        "iso_remap": IsolationForest(n_estimators=6, max_features=0.5, random_state=0).fit(X),
        "iso_int_remap": IsolationForest(n_estimators=5, max_features=2, random_state=0).fit(X),
        "iso_int_full": IsolationForest(n_estimators=4, max_features=4, random_state=0).fit(X),
        "iso_contam": IsolationForest(n_estimators=5, contamination=0.05, random_state=0).fit(X),
    }


MODELS = trained_models()
D = {}  # case name -> exported dict

TREE_ARRAYS = ("left", "right", "feature", "threshold", "missing_go_to_left", "values")


def tree_invariants(t, width, feat_hi, iso, note):
    lens = {k: len(t[k]) for k in TREE_ARRAYS}
    assert len(set(lens.values())) == 1, f"{note}: tree arrays not equal length {lens}"
    n = lens["left"]
    assert n >= 1, f"{note}: empty tree"
    for i in range(n):
        l, r, f = t["left"][i], t["right"][i], t["feature"][i]
        assert isinstance(l, int) and not isinstance(l, bool), f"{note}: node {i} left type"
        assert isinstance(r, int) and not isinstance(r, bool), f"{note}: node {i} right type"
        assert isinstance(f, int) and not isinstance(f, bool), f"{note}: node {i} feature type"
        if l == -1:
            assert r == -1 and f == -1, f"{note}: node {i} leaf markers ({l},{r},{f})"
        else:
            assert 0 <= l < n and 0 <= r < n and l != r, f"{note}: node {i} children ({l},{r})"
            assert l > i and r > i, f"{note}: node {i} not preorder ({l},{r})"
            assert 0 <= f < feat_hi, f"{note}: node {i} feature {f} vs hi {feat_hi}"
        assert isinstance(t["missing_go_to_left"][i], bool), f"{note}: node {i} mgl not bool"
        assert len(t["values"][i]) == width, f"{note}: node {i} row width {len(t['values'][i])} != {width}"
        for v in t["values"][i]:
            assert math.isfinite(v), f"{note}: node {i} non-finite value {v}"
        assert math.isfinite(t["threshold"][i]), f"{note}: node {i} non-finite threshold"
    if iso:
        assert "iso_depth_term" in t, f"{note}: missing iso_depth_term"
        assert len(t["iso_depth_term"]) == n, f"{note}: iso_depth_term length"
        assert all(math.isfinite(v) for v in t["iso_depth_term"]), f"{note}: iso term finite"
    else:
        assert "iso_depth_term" not in t, f"{note}: iso_depth_term on non-iso tree"


# --------------------------------------------------------------------------- #
# A. exports of every supported kind
# --------------------------------------------------------------------------- #

def export_case(name):
    model = MODELS[name]
    d = em.export_model_dict(model)
    em.validate_export_dict(d)
    D[name] = d
    return d


def check_dt_cls():
    d = export_case("dt_cls")
    assert d["format"] == "sklearn-infer/1" and d["kind"] == "decision_tree"
    assert set(d) == {"format", "kind", "n_features", "feature_names", "task", "classes", "tree"}
    assert d["task"] == "classification" and d["classes"] == [0, 1, 2]
    assert d["n_features"] == 4
    assert d["feature_names"] == [f"feat_{i}" for i in range(4)], "DataFrame names lost"
    tree_invariants(d["tree"], 3, 4, False, "dt_cls")
    leaf_rows = [r for i, r in enumerate(d["tree"]["values"]) if d["tree"]["left"][i] == -1]
    assert all(abs(sum(r) - 1.0) < 1e-12 for r in leaf_rows), "leaf rows must be proportions"


def check_dt_reg():
    d = export_case("dt_reg")
    assert set(d) == {"format", "kind", "n_features", "feature_names", "task", "tree"}
    assert d["task"] == "regression" and d["feature_names"] is None and "classes" not in d
    tree_invariants(d["tree"], 1, 4, False, "dt_reg")


def check_forest(name, kind, cls):
    d = export_case(name)
    expected = {"format", "kind", "n_features", "feature_names", "task", "trees"}
    if cls:
        expected |= {"classes"}
    assert set(d) == expected, f"{name}: envelope keys {sorted(set(d) ^ expected)}"
    assert d["task"] == ("classification" if cls else "regression")
    assert len(d["trees"]) == len(MODELS[name].estimators_), f"{name}: tree count"
    width = len(d["classes"]) if cls else 1
    for i, t in enumerate(d["trees"]):
        tree_invariants(t, width, 4, False, f"{name} tree {i}")
    if cls:
        assert d["classes"] == [0, 1, 2]


def check_gbc_bin():
    d = export_case("gbc_bin")
    assert set(d) == {"format", "kind", "n_features", "feature_names", "classes",
                      "loss", "learning_rate", "init_prior", "trees"}
    assert d["loss"] == "log_loss" and d["classes"] == [0, 1]
    assert d["init_prior"] == [float(x) for x in MODELS["gbc_bin"].init_.class_prior_]
    assert d["learning_rate"] == float(MODELS["gbc_bin"].learning_rate)
    assert len(d["trees"]) == 5, "stage count must equal n_estimators"
    assert all(len(s) == 1 for s in d["trees"]), "binary stages carry exactly 1 tree"
    for s in d["trees"]:
        tree_invariants(s[0], 1, 4, False, "gbc_bin")


def check_gbc_multi():
    d = export_case("gbc_multi")
    assert d["classes"] == [0, 1, 2] and d["loss"] == "log_loss"
    assert all(len(s) == 3 for s in d["trees"]), "multiclass stages carry K trees"
    for s in d["trees"]:
        for t in s:
            tree_invariants(t, 1, 4, False, "gbc_multi")


def check_gbc_exp():
    d = export_case("gbc_exp")
    assert d["loss"] == "exponential" and d["classes"] == [0, 1]


def check_gbr(name, token):
    d = export_case(name)
    assert set(d) == {"format", "kind", "n_features", "feature_names",
                      "loss", "learning_rate", "init_constant", "trees"}
    assert d["loss"] == token, f"loss token {d['loss']} != {token}"
    assert d["init_constant"] == float(MODELS[name].init_.constant_[0][0])
    assert len(d["trees"]) == len(MODELS[name].estimators_)
    for t in d["trees"]:
        tree_invariants(t, 1, 4, False, name)


def check_ada_bin():
    d = export_case("ada_bin")
    assert set(d) == {"format", "kind", "n_features", "feature_names", "classes", "weights", "trees"}
    assert d["classes"] == [0, 1]
    # perfect fit: sklearn early-stops, weights padded with zeros; exporter
    # must ship only the surviving trees with matching weight count
    assert len(d["trees"]) < 6, "early-stopped fit should not export phantom trees"
    assert len(d["weights"]) == len(d["trees"]), "weights/trees length"
    assert all(len(r) == 2 for t in d["trees"] for r in t["values"])
    for t in d["trees"]:
        tree_invariants(t, 2, 4, False, "ada_bin")


def check_ada_multi():
    d = export_case("ada_multi")
    assert d["classes"] == [0, 1, 2]
    assert len(d["weights"]) == len(d["trees"]) == 5
    for t in d["trees"]:
        tree_invariants(t, 3, 4, False, "ada_multi")


def check_ada_reg():
    d = export_case("ada_reg")
    assert set(d) == {"format", "kind", "n_features", "feature_names", "weights", "trees"}
    assert len(d["weights"]) == len(d["trees"]) == 6
    for t in d["trees"]:
        tree_invariants(t, 1, 4, False, "ada_reg")


def check_iso_default():
    d = export_case("iso_default")
    assert set(d) == {"format", "kind", "n_features", "feature_names", "trees",
                      "estimator_features", "denominator", "offset"}
    assert d["estimator_features"] is None, "default iso must not remap"
    assert d["offset"] == -0.5, "contamination='auto' offset must be -0.5"
    assert abs(d["denominator"] - 6 * em._avg_path_length_c(140)) < 1e-12, "denominator"
    for i, t in enumerate(d["trees"]):
        tree_invariants(t, 1, 4, True, f"iso_default tree {i}")


def check_iso_remap():
    d = export_case("iso_remap")
    assert d["estimator_features"] is not None, "max_features=0.5 must remap"
    assert len(d["estimator_features"]) == len(d["trees"])
    for i, t in enumerate(d["trees"]):
        subset = d["estimator_features"][i]
        assert len(subset) == 2 and len(set(subset)) == 2
        tree_invariants(t, 1, len(subset), True, f"iso_remap tree {i}")


def check_iso_int_remap():
    d = export_case("iso_int_remap")
    assert d["estimator_features"] is not None, "int max_features=2 < 4 must remap"
    assert len(d["estimator_features"]) == len(d["trees"])
    for i, t in enumerate(d["trees"]):
        subset = d["estimator_features"][i]
        assert len(subset) == 2 and len(set(subset)) == 2, f"subset {subset}"
        tree_invariants(t, 1, len(subset), True, f"iso_int_remap tree {i}")


def check_iso_int_full():
    d = export_case("iso_int_full")
    assert d["estimator_features"] is None, "int max_features == n_features must not remap"
    for i, t in enumerate(d["trees"]):
        tree_invariants(t, 1, 4, True, f"iso_int_full tree {i}")


def check_iso_contam():
    d = export_case("iso_contam")
    assert d["offset"] == float(MODELS["iso_contam"].offset_) and d["offset"] != -0.5


def check_string_classes():
    ys = np.array(["a", "b", "c"])[Y3]
    dts = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, ys)
    d = em.export_model_dict(dts)
    assert d["classes"] == ["a", "b", "c"], f"string classes mangled: {d['classes']}"
    em.validate_export_dict(d)


def section_a():
    print("[A] exports of every supported kind")
    check("dt_cls (DataFrame names, K=3)", check_dt_cls)
    check("dt_reg", check_dt_reg)
    check("rf_cls", lambda: check_forest("rf_cls", "random_forest", True))
    check("rf_reg", lambda: check_forest("rf_reg", "random_forest", False))
    check("et_cls", lambda: check_forest("et_cls", "extra_trees", True))
    check("et_reg", lambda: check_forest("et_reg", "extra_trees", False))
    check("gbc_bin (log_loss, 1 tree/stage)", check_gbc_bin)
    check("gbc_multi (K trees/stage)", check_gbc_multi)
    check("gbc_exp (binary exponential)", check_gbc_exp)
    check("gbr_squared (native loss name)", lambda: check_gbr("gbr_squared", "squared_error"))
    check("gbr_absolute (native loss name)", lambda: check_gbr("gbr_absolute", "absolute_error"))
    check("gbr_huber", lambda: check_gbr("gbr_huber", "huber"))
    check("gbr_quantile", lambda: check_gbr("gbr_quantile", "quantile"))
    check("ada_bin (perfect-fit early stop)", check_ada_bin)
    check("ada_multi", check_ada_multi)
    check("ada_reg", check_ada_reg)
    check("iso_default (no remap, offset -0.5)", check_iso_default)
    check("iso_remap (max_features=0.5)", check_iso_remap)
    check("iso_int_remap (max_features=2 int)", check_iso_int_remap)
    check("iso_int_full (max_features == n_features)", check_iso_int_full)
    check("iso_contam (fitted percentile offset)", check_iso_contam)
    check("string class labels preserved", check_string_classes)


# --------------------------------------------------------------------------- #
# A2. semantic spot-checks
# --------------------------------------------------------------------------- #

def check_dt_routing():
    """Hand-oracle one tree: f32 cast, NaN via missing_go_to_left, equality
    LEFT; leaf proportions must match sklearn predict_proba exactly."""
    model, d = MODELS["dt_cls"], D["dt_cls"]
    t = d["tree"]
    left, right = t["left"], t["right"]
    feat, thr, mgl, values = t["feature"], t["threshold"], t["missing_go_to_left"], t["values"]
    pp = model.predict_proba(XPROBE)
    worst = 0.0
    for ri, row in enumerate(XPROBE):
        node = 0
        while left[node] != -1:
            v32 = float(np.float32(float(row[feat[node]])))
            if math.isnan(v32):
                node = left[node] if mgl[node] else right[node]
            else:
                node = left[node] if v32 <= thr[node] else right[node]
        leaf = np.asarray(values[node], dtype=float)
        leaf = leaf / leaf.sum()
        worst = max(worst, float(np.max(np.abs(leaf - pp[ri]))))
    assert worst <= 1e-12, f"DT routing differs from sklearn (worst {worst:.3e})"


def check_iso_term_recompute():
    """Recompute t = depth + c(n_node_samples) - 1 for every iso leaf and
    compare against the exported fold."""
    model, d = MODELS["iso_default"], D["iso_default"]
    for ti in range(len(d["trees"])):
        t = d["trees"][ti]
        nodes = model.estimators_[ti].tree_.__getstate__()["nodes"]
        left, right = t["left"], t["right"]
        for leaf in [i for i in range(len(left)) if left[i] == -1]:
            depth, j = 1, leaf
            while j != 0:
                j = next(k for k in range(len(left)) if left[k] == j or right[k] == j)
                depth += 1
            n = int(nodes["n_node_samples"][leaf])
            expect = depth + em._avg_path_length_c(n) - 1.0
            got = t["iso_depth_term"][leaf]
            assert abs(got - expect) < 1e-12, f"tree {ti} leaf {leaf}: {got} != {expect}"


def check_roundtrip():
    tmp = tempfile.mkdtemp(prefix="sklearn-infer-hardening-")
    try:
        p = os.path.join(tmp, "m.json")
        em.write_json(D["rf_cls"], p)
        raw = open(p, "rb").read()
        assert raw.endswith(b"\n") and not raw[:-1].endswith(b"\n"), "exactly one trailing newline"
        assert b", " not in raw and b": " not in raw, "not compact separators"
        assert b"NaN" not in raw and b"Infinity" not in raw, "NaN/inf leaked into JSON"
        d = json.loads(raw)
        em.validate_export_dict(d)
        assert d == D["rf_cls"], "JSON round-trip loses data"
        em.write_json(D["rf_cls"], p)
        assert open(p, "rb").read() == raw, "write_json not deterministic"
        p2 = os.path.join(tmp, "s.json")
        ys = np.array(["a", "b", "c"])[Y3]
        dts = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, ys)
        em.write_json(em.export_model_dict(dts), p2)
        ds2 = json.loads(open(p2, encoding="utf-8").read())
        assert ds2["classes"] == ["a", "b", "c"], "string classes mangled"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_cli():
    tmp = tempfile.mkdtemp(prefix="sklearn-infer-hardening-")
    try:
        pkl = os.path.join(tmp, "rf.pkl")
        with open(pkl, "wb") as fh:
            pickle.dump(MODELS["rf_cls"], fh)
        out = os.path.join(tmp, "out.json")
        rc = em.main([pkl, "-o", out])
        assert rc == 0, f"CLI rc {rc}"
        d = json.loads(open(out, encoding="utf-8").read())
        assert d == D["rf_cls"], "CLI output differs from module output"
        out2 = os.path.join(tmp, "out_pretty.json")
        rc = em.main([pkl, "-o", out2, "--indent", "2"])
        assert rc == 0, f"CLI --indent rc {rc}"
        assert json.loads(open(out2, encoding="utf-8").read()) == d, "--indent changes content"
        assert len(open(out2, encoding="utf-8").read()) > len(open(out, encoding="utf-8").read())
        bad = os.path.join(tmp, "bad.pkl")
        with open(bad, "wb") as fh:
            fh.write(b"\x80\x04\x95 definitely not a pickle tail")
        out3 = os.path.join(tmp, "never.json")
        rc = em.main([bad, "-o", out3])
        assert rc == 1, f"CLI bad-pickle rc {rc}"
        assert not os.path.exists(out3), "error path must not write output"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def section_a2():
    print("[A2] semantic spot-checks")
    check("DT routing == sklearn predict_proba (f32, NaN, equality-LEFT)", check_dt_routing)
    check("iso_depth_term recompute for every iso leaf", check_iso_term_recompute)
    check("write_json round-trip + determinism + string classes", check_roundtrip)
    check("CLI happy path, --indent, error rc=1 without output file", check_cli)


# --------------------------------------------------------------------------- #
# B. attacks
# --------------------------------------------------------------------------- #

def section_b():
    print("[B] attacks - every refusal must be clean")
    tmp = tempfile.mkdtemp(prefix="sklearn-infer-hardening-")
    counter = [0]

    def write_bytes(data):
        counter[0] += 1
        p = os.path.join(tmp, f"atk_{counter[0]}.pkl")
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def via_load(path):
        em._load_pickle(path)

    good = os.path.join(tmp, "good.pkl")
    with open(good, "wb") as fh:
        pickle.dump(MODELS["rf_cls"], fh)
    with open(good, "rb") as fh:
        blob = fh.read()

    RAW_OK = (em.SklearnExportError, ValueError, EOFError, OSError)

    expect_export_error("truncated pickle via _load_pickle",
                        lambda: via_load(write_bytes(blob[: len(blob) // 2])), allowed=RAW_OK)
    expect_cli_rc1("truncated pickle via CLI (rc=1)",
                   write_bytes(blob[: len(blob) // 3]), os.path.join(tmp, "n1.json"))
    expect_export_error("random corrupt bytes",
                        lambda: via_load(write_bytes(b"\x80\x04\x95" + b"\xde\xad\xbe\xef" * 32)),
                        allowed=RAW_OK)
    expect_export_error("empty file", lambda: via_load(write_bytes(b"")), allowed=RAW_OK)
    expect_export_error("garbage text",
                        lambda: via_load(write_bytes(b"this is not a pickle at all")), allowed=RAW_OK)
    expect_export_error("missing file (clean OSError)",
                        lambda: via_load(os.path.join(tmp, "no-such-file.pkl")), allowed=(OSError,))
    expect_cli_rc1("missing file via CLI (rc=1)",
                   os.path.join(tmp, "no-such-file.pkl"), os.path.join(tmp, "n2.json"))

    for name, obj in [
        ("pickled dict", {"a": 1}),
        ("pickled string", "hello"),
        ("pickled list", [1, 2, 3]),
        ("pickled None", None),
        ("sklearn KMeans", KMeans(n_clusters=2, n_init=1, random_state=0).fit(X)),
        ("sklearn LinearRegression", LinearRegression().fit(X, YR)),
        ("BaggingClassifier", BaggingClassifier(n_estimators=3, random_state=0).fit(X, Y3)),
        ("VotingClassifier", VotingClassifier(
            estimators=[("a", DecisionTreeClassifier(max_depth=2)),
                        ("b", DecisionTreeClassifier(max_depth=1))],
            voting="soft").fit(X, Y3)),
        ("StackingClassifier", StackingClassifier(
            estimators=[("a", DecisionTreeClassifier(max_depth=2)),
                        ("b", DecisionTreeClassifier(max_depth=1))],
            cv=2).fit(X, Y3)),
        ("HistGradientBoostingClassifier", HistGradientBoostingClassifier(max_iter=3, random_state=0).fit(X, YB)),
        ("HistGradientBoostingRegressor", HistGradientBoostingRegressor(max_iter=3, random_state=0).fit(X, YR)),
        ("unfitted RandomForest", RandomForestClassifier(n_estimators=2)),
    ]:
        expect_export_error(f"wrong object: {name}", lambda obj=obj: em.export_model_dict(obj))

    def attack(name, thunk, allowed=(em.SklearnExportError,)):
        expect_export_error(name, thunk, allowed=allowed)

    attack("dt multi-output (2-col y)",
           lambda: em.export_model_dict(DecisionTreeRegressor(random_state=0).fit(X, np.column_stack([YR, -YR]))))
    attack("rf cls multi-output (2-col y)",
           lambda: em.export_model_dict(RandomForestClassifier(n_estimators=2, random_state=0).fit(X, np.column_stack([YB, 1 - YB]))))
    attack("rf reg multi-output (2-col y)",
           lambda: em.export_model_dict(RandomForestRegressor(n_estimators=2, random_state=0).fit(X, np.column_stack([YR, -YR]))))
    attack("dt single-class y",
           lambda: em.export_model_dict(DecisionTreeClassifier(random_state=0).fit(X[:60], np.ones(60, dtype=int))))
    attack("rf single-class y",
           lambda: em.export_model_dict(RandomForestClassifier(n_estimators=2, random_state=0).fit(X[:60], np.ones(60, dtype=int))))

    # custom / non-Dummy init_: constructor init="zero" FITS in 1.7.2 and
    # leaves init_ as the string "zero"
    attack("gbc init='zero' (constructor)",
           lambda: em.export_model_dict(GradientBoostingClassifier(n_estimators=3, init="zero", random_state=0).fit(X, YB)))
    attack("gbr init='zero' (constructor)",
           lambda: em.export_model_dict(GradientBoostingRegressor(n_estimators=3, init="zero", random_state=0).fit(X, YR)))
    gbc = GradientBoostingClassifier(n_estimators=3, random_state=0).fit(X, YB)
    gbc_sab = copy.copy(gbc)
    gbc_sab.init_ = "zero"
    attack("gbc init_ sabotaged to string", lambda: em.export_model_dict(gbc_sab))
    gbc_sab2 = copy.copy(gbc)
    gbc_sab2.init_ = LinearRegression().fit(X, YR)
    attack("gbc init_ sabotaged to custom estimator", lambda: em.export_model_dict(gbc_sab2))
    gbr = GradientBoostingRegressor(n_estimators=3, random_state=0).fit(X, YR)
    gbr_sab = copy.copy(gbr)
    gbr_sab.init_ = object()
    attack("gbr init_ sabotaged to plain object", lambda: em.export_model_dict(gbr_sab))

    # multiclass + exponential: sklearn refuses at fit (clean ValueError) and
    # the exporter refuses a post-fit lie
    attack("gbc exponential multiclass (sklearn fit refusal)",
           lambda: GradientBoostingClassifier(loss="exponential", n_estimators=2, random_state=0).fit(X, Y3),
           allowed=(ValueError,))
    gm_sab = copy.copy(MODELS["gbc_multi"])
    gm_sab.loss = "exponential"
    attack("gbc exponential multiclass (post-fit lie)", lambda: em.export_model_dict(gm_sab))

    # SAMME.R: sklearn 1.7.2 refuses at fit; exporter refuses a post-fit lie
    attack("ada algorithm='SAMME.R' (sklearn fit refusal)",
           lambda: AdaBoostClassifier(n_estimators=2, algorithm="SAMME.R", random_state=0).fit(X, YB),
           allowed=(ValueError,))
    ab_sab = copy.copy(MODELS["ada_multi"])
    ab_sab.algorithm = "SAMME.R"
    attack("ada algorithm post-fit lie", lambda: em.export_model_dict(ab_sab))

    # per-tree classes_ sabotage on a forest (value mismatch, not just dtype)
    rf_sab = copy.copy(MODELS["rf_cls"])
    rf_sab.estimators_ = list(rf_sab.estimators_)
    rf_sab.estimators_[0].classes_ = np.array([5, 6])
    attack("rf per-tree classes_ sabotage", lambda: em.export_model_dict(rf_sab))

    # GBC stage tree-count sabotage (binary stage grows a second tree)
    gb_stage = copy.copy(MODELS["gbc_bin"])
    gb_stage.estimators_ = [list(s) for s in gb_stage.estimators_]
    gb_stage.estimators_[0].append(gb_stage.estimators_[0][0])
    attack("gbc binary stage given 2 trees", lambda: em.export_model_dict(gb_stage))

    # AdaBoost all-zero weights (predict would divide by zero)
    abz = copy.copy(MODELS["ada_bin"])
    abz.estimator_weights_ = np.zeros_like(abz.estimator_weights_)
    attack("ada all-zero weights", lambda: em.export_model_dict(abz))

    # IsoForest structural sabotage: max_features type is invalid
    iso_bad_mf = IsolationForest(n_estimators=3, random_state=0).fit(X)
    iso_bad_mf.max_features = "most"
    attack("iso max_features invalid type", lambda: em.export_model_dict(iso_bad_mf))

    # IsoForest export guard: a tree carrying a non-finite threshold cannot be
    # JSON (allow_nan=False) - hit the guard directly with a minimal fake tree.
    class _FakeTree:
        def __init__(self, state):
            self._state = state
            self.n_outputs = 1

        def __getstate__(self):
            return self._state

    nodes_dtype = [
        ("left_child", "i8"), ("right_child", "i8"), ("feature", "i8"),
        ("threshold", "f8"), ("impurity", "f8"), ("n_node_samples", "i8"),
        ("weighted_n_node_samples", "f8"), ("missing_go_to_left", "u1"),
    ]

    def fake_state(threshold0):
        nodes = np.zeros(3, dtype=nodes_dtype)
        nodes["left_child"] = [1, -1, -1]
        nodes["right_child"] = [2, -1, -1]
        nodes["feature"] = [0, -2, -2]
        nodes["threshold"] = [threshold0, -2.0, -2.0]
        nodes["n_node_samples"] = [10, 4, 6]
        nodes["weighted_n_node_samples"] = [10.0, 4.0, 6.0]
        values = np.zeros((3, 1, 1))
        return {"max_depth": 1, "node_count": 3, "nodes": nodes, "values": values}

    def fake_iso_tree(threshold0):
        t = _FakeTree(fake_state(threshold0))
        out = em._export_iso_tree(t)
        assert "iso_depth_term" in out, "iso export lost iso_depth_term"

    attack("iso fake tree with inf threshold (JSON guard)",
           lambda: fake_iso_tree(float("inf")))
    attack("fake tree with NaN threshold (JSON guard)",
           lambda: em._export_tree(_FakeTree(fake_state(float("nan"))), classification=False))

    shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #
# C. mutation fuzz-lite on validate_export_dict
# --------------------------------------------------------------------------- #

def apply(name, d, fn):
    """Apply mutation fn(d); on failure record and return None."""
    try:
        fn(d)
    except Exception as e:
        _FAILED.append((name, f"mutation could not be applied: {e}"))
        print(f"  FAIL {name}: mutation application error {e}")
        return False
    return True


def run_group(base, muts):
    for name, fn in muts:
        d = copy.deepcopy(base)
        if apply(name, d, fn):
            expect_invalid(name, d)


def envelope_muts(prefix):
    m = []

    def mut(name, fn):
        m.append((f"{prefix}: {name}", fn))

    mut("drop format", lambda d: d.pop("format"))
    mut("wrong format", lambda d: d.__setitem__("format", "catboost/3"))
    mut("drop kind", lambda d: d.pop("kind"))
    mut("unknown kind", lambda d: d.__setitem__("kind", "kmeans"))
    mut("drop n_features", lambda d: d.pop("n_features"))
    mut("n_features=0", lambda d: d.__setitem__("n_features", 0))
    mut("n_features str", lambda d: d.__setitem__("n_features", "4"))
    mut("n_features float", lambda d: d.__setitem__("n_features", 4.0))
    mut("n_features bool", lambda d: d.__setitem__("n_features", True))
    mut("drop feature_names", lambda d: d.pop("feature_names"))
    mut("feature_names wrong length", lambda d: d.__setitem__("feature_names", ["a", "b", "c"]))
    mut("feature_names non-str", lambda d: d.__setitem__("feature_names", [1, 2, 3, 4]))
    mut("feature_names wrong type", lambda d: d.__setitem__("feature_names", "abcd"))
    mut("unknown envelope key", lambda d: d.__setitem__("bogus_extra", 1))
    return m


def classes_muts(prefix):
    m = []

    def mut(name, fn):
        m.append((f"{prefix}: {name}", fn))

    mut("drop classes", lambda d: d.pop("classes"))
    mut("single-class classes", lambda d: d.__setitem__("classes", ["a"]))
    mut("bool label", lambda d: d.__setitem__("classes", [1, True]))
    mut("mixed labels", lambda d: d.__setitem__("classes", ["a", 1]))
    mut("classes not list", lambda d: d.__setitem__("classes", "01"))
    return m


def gbc_payload_muts(d, prefix):
    m = []

    def mut(name, fn):
        m.append((f"{prefix}: {name}", fn))

    mut("drop loss", lambda d: d.pop("loss"))
    mut("unknown loss", lambda d: d.__setitem__("loss", "mse"))
    mut("drop learning_rate", lambda d: d.pop("learning_rate"))
    mut("learning_rate str", lambda d: d.__setitem__("learning_rate", "0.1"))
    mut("drop init_prior", lambda d: d.pop("init_prior"))
    mut("init_prior wrong length", lambda d: d.__setitem__("init_prior", [0.5]))
    mut("init_prior NaN", lambda d: d.__setitem__("init_prior", [0.5, float("nan")]))
    mut("drop trees", lambda d: d.pop("trees"))
    mut("trees empty", lambda d: d.__setitem__("trees", []))
    mut("trees not list", lambda d: d.__setitem__("trees", {"a": 1}))
    mut("stage0 empty", lambda d: d["trees"].__setitem__(0, []))
    mut("binary stage given 2 trees", lambda d: d["trees"][0].append(d["trees"][0][0]))
    return m


def tree_muts(prefix, get_tree, width, feat_hi, iso):
    """Tree mutations expressed against the ENVELOPE dict via get_tree(d)."""
    m = []

    def mut(name, fn):
        def wrapped(d):
            return fn(get_tree(d))
        m.append((f"{prefix}: {name}", wrapped))

    mut("drop left", lambda t: t.pop("left"))
    mut("drop right", lambda t: t.pop("right"))
    mut("drop feature", lambda t: t.pop("feature"))
    mut("drop threshold", lambda t: t.pop("threshold"))
    mut("drop missing_go_to_left", lambda t: t.pop("missing_go_to_left"))
    mut("drop values", lambda t: t.pop("values"))
    mut("threshold truncated", lambda t: t["threshold"].pop())
    mut("values truncated", lambda t: t["values"].pop())
    mut("left truncated", lambda t: t["left"].pop())
    mut("left child out of range", lambda t: t["left"].__setitem__(0, 999))
    mut("left float", lambda t: t["left"].__setitem__(0, 1.0))
    mut("left bool", lambda t: t["left"].__setitem__(0, True))
    mut("feature out of range", lambda t: t["feature"].__setitem__(0, feat_hi))
    mut("feature -2 unnormalized", lambda t: t["feature"].__setitem__(0, -2))

    def leaf_feature(t):
        i = next(i for i, l in enumerate(t["left"]) if l == -1)
        t["feature"][i] = 0

    def leaf_right(t):
        i = next(i for i, l in enumerate(t["left"]) if l == -1)
        t["right"][i] = 1 if t["right"][i] != 1 else 2

    mut("leaf feature not -1", leaf_feature)
    mut("leaf right not -1", leaf_right)

    def inner_muts(t):
        i = next(i for i, l in enumerate(t["left"]) if l != -1)
        t["right"][i] = t["left"][i]  # left == right

    def cycle_muts(t):
        i = next(i for i, l in enumerate(t["left"]) if l != -1)
        t["left"][i] = 0  # child <= parent (cycle under preorder)

    mut("left == right", inner_muts)
    mut("child <= parent (cycle)", cycle_muts)
    mut("mgl int not bool", lambda t: t["missing_go_to_left"].__setitem__(0, 0))
    mut("values row wrong width",
        lambda t: t["values"][0].append(0.5) if len(t["values"][0]) == width else t["values"][0].pop())
    mut("values row not list", lambda t: t["values"].__setitem__(0, 0.5))
    mut("values NaN", lambda t: t["values"][0].__setitem__(0, float("nan")))
    mut("values inf", lambda t: t["values"][0].__setitem__(0, float("inf")))
    mut("threshold NaN", lambda t: t["threshold"].__setitem__(0, float("nan")))
    mut("threshold str", lambda t: t["threshold"].__setitem__(0, "0.5"))
    mut("unknown tree key", lambda t: t.__setitem__("bogus", 1))
    if iso:
        mut("drop iso_depth_term", lambda t: t.pop("iso_depth_term"))
        mut("iso_depth_term truncated", lambda t: t["iso_depth_term"].pop())
        mut("iso_depth_term NaN", lambda t: t["iso_depth_term"].__setitem__(0, float("nan")))
    else:
        mut("iso_depth_term on non-iso tree",
            lambda t: t.__setitem__("iso_depth_term", [0.0] * len(t["left"])))
    return m


def iso_payload_muts(prefix):
    m = []

    def mut(name, fn):
        m.append((f"{prefix}: {name}", fn))

    mut("estimator_features global idx out of range",
        lambda d: d.__setitem__("estimator_features", [[0, 1, 99]] * len(d["trees"])))
    mut("estimator_features wrong count",
        lambda d: d.__setitem__("estimator_features", [[0, 1, 2, 3]] * (len(d["trees"]) - 1)))
    mut("estimator_features empty subset",
        lambda d: d.__setitem__("estimator_features", [[]] * len(d["trees"])))
    mut("estimator_features wrong type", lambda d: d.__setitem__("estimator_features", "nope"))
    mut("estimator_features duplicate indices",
        lambda d: d.__setitem__("estimator_features", [[0, 0]] * len(d["trees"])))
    mut("denominator zero", lambda d: d.__setitem__("denominator", 0))
    mut("denominator negative", lambda d: d.__setitem__("denominator", -1.0))
    mut("denominator str", lambda d: d.__setitem__("denominator", "x"))
    mut("drop denominator", lambda d: d.pop("denominator"))
    mut("offset NaN", lambda d: d.__setitem__("offset", float("nan")))
    mut("drop offset", lambda d: d.pop("offset"))
    mut("trees empty", lambda d: d.__setitem__("trees", []))
    mut("drop estimator_features key", lambda d: d.pop("estimator_features"))
    return m


def ada_payload_muts(prefix):
    m = []

    def mut(name, fn):
        m.append((f"{prefix}: {name}", fn))

    mut("drop weights", lambda d: d.pop("weights"))
    mut("weights wrong count", lambda d: d["weights"].pop())
    mut("weights NaN", lambda d: d["weights"].__setitem__(0, float("nan")))
    mut("weights not list", lambda d: d.__setitem__("weights", 1.0))
    mut("weights empty", lambda d: d.__setitem__("weights", []))
    return m


def gbr_payload_muts(prefix):
    m = []

    def mut(name, fn):
        m.append((f"{prefix}: {name}", fn))

    mut("drop loss", lambda d: d.pop("loss"))
    mut("unknown loss (pre-amendment short token)", lambda d: d.__setitem__("loss", "squared"))
    mut("unknown loss (absolute)", lambda d: d.__setitem__("loss", "absolute"))
    mut("drop init_constant", lambda d: d.pop("init_constant"))
    mut("init_constant str", lambda d: d.__setitem__("init_constant", "0.5"))
    mut("init_constant NaN", lambda d: d.__setitem__("init_constant", float("nan")))
    mut("drop learning_rate", lambda d: d.pop("learning_rate"))
    mut("trees empty", lambda d: d.__setitem__("trees", []))
    return m


def section_c():
    print("[C] mutation fuzz-lite on validate_export_dict")

    # GBC binary: envelope, classes, payload, inner tree
    base = copy.deepcopy(D["gbc_bin"])
    run_group(base, envelope_muts("gbc") + classes_muts("gbc") + gbc_payload_muts(base, "gbc"))
    run_group(base, tree_muts("gbc tree", lambda d: d["trees"][0][0], width=1, feat_hi=4, iso=False))

    # iso: envelope + payload + iso tree (incl. iso_depth_term rules)
    base_iso = copy.deepcopy(D["iso_default"])
    run_group(base_iso, envelope_muts("iso") + iso_payload_muts("iso"))
    run_group(base_iso, tree_muts("iso tree", lambda d: d["trees"][0], width=1, feat_hi=4, iso=True))

    # DT classification: task rules + values width
    base_dt = copy.deepcopy(D["dt_cls"])
    run_group(base_dt, tree_muts("dt tree", lambda d: d["tree"], width=3, feat_hi=4, iso=False))
    dt_muts = [
        ("dt: bad task", lambda d: d.__setitem__("task", "multihead")),
        ("dt: drop task", lambda d: d.pop("task")),
        ("dt: drop tree", lambda d: d.pop("tree")),
        ("dt: tree not dict", lambda d: d.__setitem__("tree", [1])),
        ("dt: values row width mismatch", lambda d: d["tree"]["values"][0].append(0.5)),
    ]
    run_group(base_dt, dt_muts)

    # DT regressor must reject classes
    base_dtr = copy.deepcopy(D["dt_reg"])
    run_group(base_dtr, [("dt_reg: classes on regressor", lambda d: d.__setitem__("classes", [0, 1])),
                         ("dt_reg: task missing", lambda d: d.pop("task"))])

    # AdaBoost regressor weights
    base_ada = copy.deepcopy(D["ada_reg"])
    run_group(base_ada, ada_payload_muts("ada"))

    # GBR payload
    base_gbr = copy.deepcopy(D["gbr_squared"])
    run_group(base_gbr, gbr_payload_muts("gbr"))


# --------------------------------------------------------------------------- #

def main():
    print(f"sklearn-infer hardening battery (export_model at {_SKLEARN_INFER})")
    section_a()
    section_a2()
    section_b()
    section_c()
    total = len(_PASSED) + len(_FAILED)
    print(f"\nHARDENING: {len(_PASSED)}/{total} checks green")
    if _FAILED:
        print("FAILED CHECKS:")
        for name, why in _FAILED:
            print(f"  - {name}: {why}")
        return 1
    print("ALL GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
