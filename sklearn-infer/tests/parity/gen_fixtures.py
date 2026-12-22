"""Parity fixture generator for sklearn-infer (wave 7).

Trains tiny scikit-learn 1.7.2 models (fixed seeds), exports each via the
SHIPPED exporter (``sklearn-infer/export_model.py`` - dogfood guarantee:
fixtures are always in the shipped exporter format), computes expected
outputs from sklearn itself, verifies EVERY row against the pure-python
reference engine (``probe3_oracle.ref_outputs``, schema.md section 4), and
writes per case:

  model.json    - the exported sklearn-infer/1 model (the crate input format)
  X.csv         - prediction rows (comma separated, nan/inf/-inf tokens)
  expected.csv  - sklearn outputs, full precision (absent for error cases)
  meta.json     - shapes, tolerance, checks, columns, expect_error

plus a flat ``manifest.json`` (one meta object per case) at the fixtures
root.

HARD GATE (do not weaken): ref_outputs on the exported dict must reproduce
sklearn EXACTLY for discrete columns (class labels, +-1) and within 1e-9 for
float columns. On mismatch the generator prints the case and first differing
row and stops.

Straddle rows (dt_cls, dt_reg, rf_cls, gbc_bin): after training on f64 data,
internal-node thresholds th with float(np.float32(th)) != th are located; a
parent map rebuilds a path to each such node, the row is reach-verified, and
the target feature is set to th / nextafter(th,+-inf). At least one row per
straddle case must flip a naive-f64 walk (cast walks to a different leaf);
the generator asserts this - these rows are what make the f32-cast contract
testable.

Usage:
  python gen_fixtures.py            # writes ./fixtures next to this script
"""
import json
import math
import os
import sys
import warnings

import numpy as np

warnings.simplefilter("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_SKLEARN_INFER = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _SKLEARN_INFER)
sys.path.insert(0, _HERE)

from export_model import SklearnExportError, export_model_dict, validate_export_dict  # noqa: E402
from probe3_oracle import cast32, ref_outputs  # noqa: E402

from sklearn.ensemble import (  # noqa: E402
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "fixtures")
SKLEARN_VERSION = "1.7.2"

CASES = []


# ----------------------------- csv helpers -----------------------------

def fmt(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return ("-" if v < 0 else "") + "inf"
    return repr(v)


def write_csv(path, rows):
    with open(path, "w", newline="\n") as fh:
        for r in rows:
            fh.write(",".join(v if isinstance(v, str) else fmt(v) for v in r) + "\n")


# ----------------------------- hard gate -----------------------------

def _close_1e9(got, want):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        return False, got, want
    return bool(np.max(np.abs(got - want)) <= 1e-9), got, want


def gate(case, d, rows, model, checks):
    """ref_outputs(d, rows) must match sklearn: discrete exact, floats 1e-9."""
    ref = ref_outputs(d, [list(r) for r in rows])
    X = np.asarray(rows, dtype=np.float64)
    first_bad = []

    def fail(col, i, got, want):
        first_bad.append(f"{case}/{col} row {i}: ref={got!r} sklearn={want!r}")

    if "predict" in checks:
        want = model.predict(X)
        got = ref["predict"]
        for i, (g, w) in enumerate(zip(got, np.asarray(want).tolist() if np.ndim(want) else want)):
            if isinstance(w, (int, np.integer)) or isinstance(g, (int, np.integer, str)):
                if g != w:
                    fail("predict", i, g, w)
                    break
            else:
                ok, _, _ = _close_1e9(float(g), float(w))
                if not ok:
                    fail("predict", i, g, w)
                    break
    if "predict_proba" in checks:
        want = model.predict_proba(X)
        ok, got, wnt = _close_1e9(ref["predict_proba"], want)
        if not ok:
            i = int(np.argmax(np.max(np.abs(np.asarray(got) - np.asarray(wnt)), axis=1)))
            fail("predict_proba", i, got[i].tolist(), wnt[i].tolist())
    if "decision_function" in checks:
        want = model.decision_function(X)
        ok, got, wnt = _close_1e9(ref["decision_function"], want)
        if not ok:
            g = np.asarray(got).reshape(len(rows), -1)
            w = np.asarray(wnt).reshape(len(rows), -1)
            i = int(np.argmax(np.max(np.abs(g - w), axis=1)))
            fail("decision_function", i, g[i].tolist(), w[i].tolist())
    if "score_samples" in checks:
        want = model.score_samples(X)
        ok, got, wnt = _close_1e9(ref["score_samples"], want)
        if not ok:
            i = int(np.argmax(np.abs(np.asarray(got) - np.asarray(wnt))))
            fail("score_samples", i, float(got[i]), float(wnt[i]))
    if first_bad:
        print("\nHARD GATE FAILED:")
        for b in first_bad:
            print("  " + b)
        raise SystemExit(1)
    return ref


def sklearn_rejects(case, model, rows):
    """Error cases: sklearn itself must refuse every row (clean ValueError)."""
    X = np.asarray(rows, dtype=np.float64)
    for i, row in enumerate(X):
        try:
            model.predict(row.reshape(1, -1))
        except ValueError:
            continue
        except Exception as e:
            print(f"\nGATE FAILED: {case} row {i}: sklearn raised {type(e).__name__} not ValueError")
            raise SystemExit(1)
        print(f"\nGATE FAILED: {case} row {i}: sklearn accepted an error row")
        raise SystemExit(1)


# ----------------------- straddle row engineering -----------------------

def straddle_rows(tree, base_rows, max_nodes=4):
    """Rows reaching internal nodes whose threshold is not f32-representable,
    with the split feature at th / nextafter(th,+-inf).

    Returns (rows, n_discriminating) where a row is discriminating when a
    naive-f64 walk lands on a different leaf than the f32-cast walk.
    """
    left, right = tree["left"], tree["right"]
    feature, threshold, mgl = tree["feature"], tree["threshold"], tree["missing_go_to_left"]
    n = len(left)
    parent = {}
    for i in range(n):
        if left[i] != -1:
            parent[left[i]] = i
            parent[right[i]] = i

    def build_to(target, base):
        chain = []
        cur = target
        while cur in parent:
            p = parent[cur]
            chain.append((p, left[p] == cur))
            cur = p
        chain.reverse()
        r = list(base)
        for p, go_left in chain:
            f = feature[p]
            th = threshold[p]
            r[f] = th - 0.001 if go_left else th + 0.001
        return r

    def reached(r, stop_at):
        node = 0
        while left[node] != -1:
            if node == stop_at:
                return True
            x32 = cast32(r[feature[node]])
            if math.isnan(x32):
                node = left[node] if mgl[node] else right[node]
            elif x32 <= threshold[node]:
                node = left[node]
            else:
                node = right[node]
        return node == stop_at

    def naive_leaf(r):
        node = 0
        while left[node] != -1:
            node = left[node] if r[feature[node]] <= threshold[node] else right[node]
        return node

    def cast_leaf(r):
        node = 0
        while left[node] != -1:
            x32 = cast32(r[feature[node]])
            node = left[node] if x32 <= threshold[node] else right[node]
        return node

    out = []
    discriminating = 0
    for i in range(n):
        if left[i] == -1:
            continue
        th = threshold[i]
        if float(np.float32(th)) == th:
            continue
        fi = feature[i]
        for tgt in (th, np.nextafter(th, np.inf), np.nextafter(th, -np.inf)):
            for base in base_rows[:6]:
                r = build_to(i, base)
                r[fi] = float(tgt)
                if not reached(r, i):
                    continue
                out.append(r)
                if cast_leaf(r) != naive_leaf(r):
                    discriminating += 1
                break
        if len(out) >= max_nodes * 3:
            break
    return out, discriminating


def train_with_straddle(make_model, base_rows, n_features, seeds=(1, 2, 3, 4, 5, 6)):
    """Train until the straddle recipe yields >=1 naive-f64-flipping row."""
    for seed in seeds:
        model = make_model(seed)
        d = export_model_dict(model)
        if "tree" in d:
            trees = [d["tree"]]
        elif d["kind"] == "gradient_boosting_classifier":
            trees = [t for stage in d["trees"] for t in stage]  # flatten stages
        else:
            trees = list(d["trees"])
        rows, disc = [], 0
        for t in trees:
            r, dc = straddle_rows(t, base_rows)
            rows.extend(r)
            disc += dc
        if disc >= 1 and rows:
            return model, d, rows, disc
    raise SystemExit(
        f"straddle: no naive-f64-flipping row found across seeds {seeds} "
        f"(features={n_features}); not weakening the gate - investigate"
    )


# ----------------------------- case emit -----------------------------

def emit(case, model, task, checks, columns, X_rows, *, num_classes, expect_error=None,
         num_trees=None, gate_ref=True, note=None):
    d = export_model_dict(model)
    validate_export_dict(d)
    rows = [list(map(float, r)) for r in X_rows]
    ref = None
    if gate_ref and not expect_error:
        ref = gate(case, d, rows, model, checks)
    if expect_error:
        sklearn_rejects(case, model, rows)

    cdir = os.path.join(OUT, case)
    os.makedirs(cdir, exist_ok=True)
    with open(os.path.join(cdir, "model.json"), "w", newline="\n") as fh:
        json.dump(d, fh, sort_keys=True, separators=(",", ":"), allow_nan=False)
        fh.write("\n")
    write_csv(os.path.join(cdir, "X.csv"), rows)
    if ref is not None:
        out_rows = []
        for i in range(len(rows)):
            r = []
            for col in columns:
                if col == "predict":
                    r.append(ref["predict"][i])
                elif col.startswith("proba_"):
                    r.append(np.asarray(ref["predict_proba"])[i][int(col.split("_")[1])])
                elif col.startswith("decision_"):
                    dec = np.asarray(ref["decision_function"])
                    if dec.ndim == 1:
                        r.append(dec[i])
                    else:
                        r.append(dec[i][int(col.split("_")[1])])
                elif col == "score":
                    r.append(np.asarray(ref["score_samples"])[i])
                elif col == "decision":
                    r.append(np.asarray(ref["decision_function"])[i])
                else:
                    raise SystemExit(f"{case}: unknown column {col}")
            out_rows.append(r)
        write_csv(os.path.join(cdir, "expected.csv"), out_rows)

    if num_trees is None:
        if "tree" in d:
            num_trees = 1
        elif case.startswith("gbc"):
            num_trees = sum(len(s) for s in d["trees"])
        else:
            num_trees = len(d["trees"])
    meta = {
        "case": case,
        "sklearn_version": SKLEARN_VERSION,
        "kind": d["kind"],
        "task": task,
        "num_features": int(d["n_features"]),
        "num_classes": num_classes,
        "rows": len(rows),
        "num_trees": num_trees,
        "tolerance": 1e-06,
        "checks": checks,
        "columns": columns,
        "expect_error": expect_error,
    }
    if note:
        meta["note"] = note
    with open(os.path.join(cdir, "meta.json"), "w", newline="\n") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    CASES.append(meta)
    worst = ""
    if ref is not None and "predict_proba" in checks:
        w = np.max(np.abs(np.asarray(ref["predict_proba"]) - model.predict_proba(np.asarray(rows, dtype=np.float64))))
        worst = f" proba_maxdiff={w:.2e}"
    print(f"  {case:16s} rows={len(rows):3d} trees={meta['num_trees']:3d} "
          f"kind={d['kind']}{worst}")


def predict_rows(n_features, n, seed, base=None, scale=None):
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(n, n_features))
    if base is not None:
        rows = rows * (scale if scale else 1.0)
    return rows


# ----------------------------- case matrix -----------------------------

def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"sklearn {SKLEARN_VERSION}")

    NF = 4
    rng = np.random.default_rng(11)
    X = rng.normal(size=(220, NF))
    Y3 = np.digitize(X[:, 0] + X[:, 1], [-0.8, 0.8])          # 3 classes
    YB = (X[:, 0] + 0.7 * X[:, 1] > 0.3).astype(int)          # binary, NOT separable
    YSEP = (X[:, 0] > 0).astype(int)                          # binary, separable
    YR = X[:, 0] * 1.5 - X[:, 1] + 0.1 * rng.normal(size=220)
    BASE = [list(r) for r in np.random.default_rng(101).normal(size=(48, NF))]

    def cls_columns(k):
        return ["predict"] + [f"proba_{i}" for i in range(k)]

    # ---- dt_cls: K=3 + straddle ----
    dt_cls, dt_cls_d, srows, disc = train_with_straddle(
        lambda s: DecisionTreeClassifier(max_depth=6, random_state=s).fit(X, Y3), BASE, NF)
    assert disc >= 1, "dt_cls straddle not discriminating"
    emit("dt_cls", dt_cls, "classification", ["predict", "predict_proba"],
         cls_columns(3), BASE + srows, num_classes=3)

    # ---- dt_names: DataFrame fit -> feature_names_in_ exported non-null ----
    NAMES = [f"feat_{i}" for i in range(NF)]
    dt_names = DecisionTreeClassifier(max_depth=4, random_state=24).fit(
        pd.DataFrame(X, columns=NAMES), Y3)
    d_names = export_model_dict(dt_names)
    validate_export_dict(d_names)
    assert d_names["feature_names"] == NAMES, "dt_names: feature_names must be exported"
    emit("dt_names", dt_names, "classification", ["predict", "predict_proba"],
         cls_columns(3), BASE[:24], num_classes=3,
         note="DataFrame fit: feature_names non-null in model.json")

    # ---- dt_reg + straddle ----
    dt_reg, _, srows, disc = train_with_straddle(
        lambda s: DecisionTreeRegressor(max_depth=6, random_state=s).fit(X, YR), BASE, NF)
    assert disc >= 1, "dt_reg straddle not discriminating"
    emit("dt_reg", dt_reg, "regression", ["predict"], ["predict"], BASE + srows,
         num_classes=1)

    # ---- rf_cls + straddle (any tree) ----
    rf_cls, _, srows, disc = train_with_straddle(
        lambda s: RandomForestClassifier(n_estimators=6, max_depth=5, random_state=s).fit(X, Y3),
        BASE, NF)
    assert disc >= 1, "rf_cls straddle not discriminating"
    emit("rf_cls", rf_cls, "classification", ["predict", "predict_proba"],
         cls_columns(3), BASE + srows, num_classes=3)

    # ---- rf_reg ----
    rf_reg = RandomForestRegressor(n_estimators=6, max_depth=5, random_state=3).fit(X, YR)
    emit("rf_reg", rf_reg, "regression", ["predict"], ["predict"], BASE, num_classes=1)

    # ---- et_cls / et_reg ----
    et_cls = ExtraTreesClassifier(n_estimators=6, max_depth=5, random_state=4).fit(X, Y3)
    emit("et_cls", et_cls, "classification", ["predict", "predict_proba"],
         cls_columns(3), BASE, num_classes=3)
    et_reg = ExtraTreesRegressor(n_estimators=6, max_depth=5, random_state=5).fit(X, YR)
    emit("et_reg", et_reg, "regression", ["predict"], ["predict"], BASE, num_classes=1)

    # ---- gbc_bin (log_loss) + straddle ----
    gbc_bin, _, srows, disc = train_with_straddle(
        lambda s: GradientBoostingClassifier(n_estimators=8, max_depth=3, random_state=s).fit(X, YB),
        BASE, NF)
    assert disc >= 1, "gbc_bin straddle not discriminating"
    emit("gbc_bin", gbc_bin, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict", "decision_0", "proba_0", "proba_1"], BASE + srows, num_classes=2)

    # ---- gbc_multi (K=3) ----
    gbc_multi = GradientBoostingClassifier(n_estimators=6, max_depth=3, random_state=7).fit(X, Y3)
    emit("gbc_multi", gbc_multi, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict"] + [f"decision_{i}" for i in range(3)] + [f"proba_{i}" for i in range(3)],
         BASE, num_classes=3)

    # ---- gbc_exp (binary exponential) ----
    gbc_exp = GradientBoostingClassifier(n_estimators=8, loss="exponential", max_depth=3,
                                         random_state=8).fit(X, YB)
    emit("gbc_exp", gbc_exp, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict", "decision_0", "proba_0", "proba_1"], BASE, num_classes=2)

    # ---- gbr losses ----
    for case, loss, kw in [
        ("gbr_squared", "squared_error", {}),
        ("gbr_absolute", "absolute_error", {}),
        ("gbr_huber", "huber", {}),
        ("gbr_quantile", "quantile", {"alpha": 0.3}),
    ]:
        m = GradientBoostingRegressor(n_estimators=8, loss=loss, max_depth=3,
                                      random_state=9, **kw).fit(X, YR)
        emit(case, m, "regression", ["predict"], ["predict"], BASE, num_classes=1)

    # ---- ada_bin (hard y: no early stop) / ada_multi / ada_reg ----
    ada_bin = AdaBoostClassifier(n_estimators=8, random_state=10).fit(X, YB)
    emit("ada_bin", ada_bin, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict", "decision_0", "proba_0", "proba_1"], BASE, num_classes=2)
    ada_multi = AdaBoostClassifier(n_estimators=8, random_state=11).fit(X, Y3)
    emit("ada_multi", ada_multi, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict"] + [f"decision_{i}" for i in range(3)] + [f"proba_{i}" for i in range(3)],
         BASE, num_classes=3)
    ada_reg = AdaBoostRegressor(n_estimators=8, random_state=12).fit(X, YR)
    emit("ada_reg", ada_reg, "regression", ["predict"], ["predict"], BASE, num_classes=1)

    # ---- ada_earlystop: separable y, n_estimators=15 -> sklearn pads
    # estimator_weights_ with trailing zeros; the exporter truncates them and
    # the gate proves the truncation inert against sklearn.
    ada_es = AdaBoostClassifier(n_estimators=15, random_state=13).fit(X, YSEP)
    assert len(ada_es.estimators_) < 15, "expected an early-stopped fit"
    emit("ada_earlystop", ada_es, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict", "decision_0", "proba_0", "proba_1"], BASE, num_classes=2)

    # ---- isolation forest family ----
    iso_default = IsolationForest(n_estimators=8, random_state=14).fit(X)
    emit("iso_default", iso_default, None,
         ["predict", "score_samples", "decision_function"],
         ["predict", "score", "decision"], BASE, num_classes=1)

    iso_remap = IsolationForest(n_estimators=8, max_features=0.5, random_state=15).fit(X)
    d_remap = export_model_dict(iso_remap)
    assert d_remap["estimator_features"] is not None, "iso_remap must ship remap lists"
    emit("iso_remap", iso_remap, None,
         ["predict", "score_samples", "decision_function"],
         ["predict", "score", "decision"], BASE, num_classes=1)

    # iso_remap_int: integer max_features=2 < n_features=4 must also remap
    iso_int = IsolationForest(n_estimators=8, max_features=2, random_state=16).fit(X)
    d_int = export_model_dict(iso_int)
    assert d_int["estimator_features"] is not None, "int max_features must ship remap lists"
    emit("iso_remap_int", iso_int, None,
         ["predict", "score_samples", "decision_function"],
         ["predict", "score", "decision"], BASE, num_classes=1)

    iso_contam = IsolationForest(n_estimators=8, contamination=0.05, random_state=17).fit(X)
    emit("iso_contam", iso_contam, None,
         ["predict", "score_samples", "decision_function"],
         ["predict", "score", "decision"], BASE, num_classes=1)

    # iso_nan: predict rows with NaN cells (accepted; route by missing_go_to_left)
    nan_rows = [list(r) for r in BASE[:16]]
    for i, r in enumerate(nan_rows):
        r[i % NF] = math.nan
    emit("iso_nan", iso_default, None,
         ["predict", "score_samples", "decision_function"],
         ["predict", "score", "decision"], nan_rows, num_classes=1)

    # iso_inf: +inf and -inf rows (accepted; +inf right, -inf left)
    inf_rows = [list(r) for r in BASE[16:26]]
    for i, r in enumerate(inf_rows):
        if i % 2 == 0:
            r[i % NF] = math.inf
        else:
            r[(i + 1) % NF] = -math.inf
    emit("iso_inf", iso_default, None,
         ["predict", "score_samples", "decision_function"],
         ["predict", "score", "decision"], inf_rows, num_classes=1)

    # ---- dt_cls_nan: train WITH NaN, predict NaN rows ----
    Xnan = X.copy()
    Xnan[7, 2] = np.nan
    Xnan[40, 1] = np.nan
    Xnan[99, 3] = np.nan
    y3n = np.digitize(np.nan_to_num(Xnan[:, 0]) + np.nan_to_num(Xnan[:, 1]), [-0.8, 0.8])
    dt_nan = DecisionTreeClassifier(max_depth=6, random_state=18).fit(Xnan, y3n)
    nan_pred = [list(r) for r in BASE[:32]]
    for i, r in enumerate(nan_pred):
        if i % 3 == 0:
            r[2] = math.nan
        if i % 3 == 1:
            r[1] = math.nan
    emit("dt_cls_nan", dt_nan, "classification", ["predict", "predict_proba"],
         cls_columns(3), nan_pred, num_classes=3)

    # ---- dt_deep: deep tree on ~300 rows ----
    Xd = np.random.default_rng(19).normal(size=(300, NF))
    yd = np.digitize(Xd[:, 0] * 2.0 + Xd[:, 1] - Xd[:, 2] + 0.4 * Xd[:, 3],
                     np.linspace(-3.0, 3.0, 7))
    dt_deep = DecisionTreeClassifier(max_depth=None, min_samples_leaf=1,
                                     random_state=20).fit(Xd, yd)
    deep_rows = [list(r) for r in np.random.default_rng(102).normal(size=(60, NF))]
    emit("dt_deep", dt_deep, "classification", ["predict", "predict_proba"],
         cls_columns(len(dt_deep.classes_)), deep_rows, num_classes=len(dt_deep.classes_))

    # ---- rf_wide: 24 features ----
    NFW = 24
    Xw = np.random.default_rng(21).normal(size=(200, NFW))
    yw = np.digitize(Xw[:, 0] + Xw[:, 1] * 0.5, [-1.0, 1.0])
    rf_wide = RandomForestClassifier(n_estimators=6, max_depth=5, random_state=22).fit(Xw, yw)
    wide_rows = [list(r) for r in np.random.default_rng(103).normal(size=(56, NFW))]
    emit("rf_wide", rf_wide, "classification", ["predict", "predict_proba"],
         cls_columns(3), wide_rows, num_classes=3)

    # ---- error cases (X.csv present, NO expected.csv, InvalidInput in Rust) ----
    dt_err = DecisionTreeClassifier(max_depth=3, random_state=23).fit(X, Y3)
    inf_rows = [[0.5, -0.5, math.inf, 0.25], [0.5, -0.5, -math.inf, 0.25]]
    emit("dt_inf", dt_err, "classification", ["predict", "predict_proba"],
         cls_columns(3), inf_rows, num_classes=3, expect_error={"error": "InvalidInput"})

    nan_err = [[0.5, math.nan, -0.5, 0.25], [math.nan, 0.5, -0.5, 0.25]]
    emit("gbc_nan", gbc_bin, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict", "decision_0", "proba_0", "proba_1"], nan_err, num_classes=2,
         expect_error={"error": "InvalidInput"})
    emit("ada_nan", ada_bin, "classification",
         ["predict", "decision_function", "predict_proba"],
         ["predict", "decision_0", "proba_0", "proba_1"], nan_err, num_classes=2,
         expect_error={"error": "InvalidInput"})

    with open(os.path.join(OUT, "manifest.json"), "w", newline="\n") as fh:
        json.dump(CASES, fh, indent=2)
        fh.write("\n")
    total_rows = sum(c["rows"] for c in CASES)
    print(f"manifest: {len(CASES)} cases, {total_rows} rows")
    assert len(CASES) >= 20 and total_rows > 600
    print("GEN FIXTURES DONE - every row oracle-verified against sklearn "
          f"{SKLEARN_VERSION} (discrete exact, floats <= 1e-9)")


if __name__ == "__main__":
    main()
