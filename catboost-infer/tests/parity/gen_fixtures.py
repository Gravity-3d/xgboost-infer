"""Parity fixture generator for catboost-infer (captain-owned test tooling).

Trains tiny CatBoost models (libcatboost 1.2.10, fixed seeds) and commits,
per case:
  model.json    - model.save_model(format="json") dump (the crate input format)
  X.csv         - prediction rows (comma separated, "nan" for missing)
  expected.csv  - predictions of the trained model (full precision)
  meta.json     - objective, shapes, tolerance

Covers: regression (plain / NaN-trained AsFalse / NaN-trained AsTrue),
binary Logloss (plain / NaN-trained), MultiClass softmax, deep + shallow
oblivious trees, and exact-border straddle rows (value == border, adjacent
f32 values, sub-f32 f64 wiggles - pins the strict `>` comparison and the
f32 input quantization).

A pure-python re-implementation of the frozen prediction contract (the
"hand oracle") verifies every generated row against libcatboost before the
fixture is committed. NOTE: libcatboost can save but not reload its JSON
export, so expected.csv comes from the in-memory trained model; per case the
equivalent .cbm is saved, reloaded, and asserted to give identical
predictions (evidence the JSON dump carries the same information).

Usage:
  python gen_fixtures.py            # writes ./fixtures next to this script
"""
import json, math, os, struct
import numpy as np
from catboost import CatBoostRegressor, CatBoostClassifier, __version__ as CB_VER

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
FLT_MAX = 3.4028234663852886e+38

# ---------------- frozen prediction contract (hand oracle) ----------------

def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]

def load_dump(d):
    """Extract the fields the frozen contract needs from a CatBoost JSON dump."""
    ff = d["features_info"]["float_features"]
    trees = d["oblivious_trees"]
    loss = d["model_info"]["params"]["loss_function"]["type"]
    cp = d["model_info"].get("class_params") or {}
    class_names = cp.get("class_names")
    sb = d.get("scale_and_bias") or [1.0, [0.0]]
    scale = float(sb[0]); bias = list(sb[1])
    return ff, trees, loss, class_names, scale, bias

def oracle_predict(d, row):
    """Hand re-implementation of the pinned libcatboost 1.2.10 contract.

    - leaf index: LSB-first over the splits array: bit_i at level i
    - bit = 1 iff f32(value) > border (strict; equal -> 0)
    - NaN: bit 0, except nan_value_treatment 'AsTrue' -> bit 1
    - multiclass leaf_values are leaf-major: lv[leaf*dim + c]
    - raw = scale * sum_of_leaf_values + bias[c]
    - RMSE: raw; Logloss: sigmoid(raw); MultiClass: softmax(raw)
    """
    ff, trees, loss, class_names, scale, bias = load_dump(d)
    treatment = {f["feature_index"]: f["nan_value_treatment"] for f in ff}
    dim = len(class_names) if loss == "MultiClass" else 1
    acc = [0.0] * dim
    for t in trees:
        idx = 0
        for lvl, s in enumerate(t["splits"]):
            v = row[s["float_feature_index"]]
            if isinstance(v, float) and math.isnan(v):
                bit = 1 if treatment[s["float_feature_index"]] == "AsTrue" else 0
            else:
                vv = v if math.isinf(v) else f32(v)
                bit = 1 if vv > s["border"] else 0
            idx |= bit << lvl
        lv = t["leaf_values"]
        if dim == 1:
            acc[0] += lv[idx]
        else:
            for c in range(dim):
                acc[c] += lv[idx * dim + c]
    raw = [scale * acc[c] + float(bias[c] if c < len(bias) else 0.0) for c in range(dim)]
    if loss == "Logloss":
        return [1.0 / (1.0 + math.exp(-raw[0]))]
    if loss == "MultiClass":
        mx = max(raw)
        ex = [math.exp(v - mx) for v in raw]
        tot = sum(ex)
        return [e / tot for e in ex]
    return raw

# ---------------- dump sanity (contract guards) ----------------

def check_dump(d, case):
    ff, trees, loss, class_names, scale, bias = load_dump(d)
    for f in ff:
        for b in f["borders"]:
            assert f32(b) == b, f"{case}: border {b!r} not f32-representable"
    for t in trees:
        for s in t["splits"]:
            assert s["split_type"] == "FloatFeature", f"{case}: non-float split {s}"
        depth = len(t["splits"])
        dim = len(class_names) if loss == "MultiClass" else 1
        assert len(t["leaf_values"]) == (1 << depth) * dim, \
            f"{case}: leaf_values len {len(t['leaf_values'])} != {1 << depth} * {dim}"

# ---------------- csv helpers ----------------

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
            fh.write(",".join(fmt(v) for v in r) + "\n")

# ---------------- case builders ----------------

def reg_xy(rng, n, nan_col=None, nan_frac=0.0):
    X = rng.normal(size=(n, 3))
    if nan_col is not None and nan_frac:
        X[:, nan_col] = np.where(rng.random(n) < nan_frac, np.nan, X[:, nan_col])
    y = (1.5 * np.nan_to_num(X[:, 0]) - np.nan_to_num(X[:, 1]) + 0.5 * np.nan_to_num(X[:, 2])
        + rng.normal(scale=0.1, size=n))
    return X, y

def predict_rows(model, dump, X, objective, tol=1e-9):
    """libcatboost predictions + full hand-oracle verification of every row."""
    if objective == "MultiClass":
        exp = model.predict_proba(X)
    elif objective == "Logloss":
        exp = model.predict_proba(X)[:, 1:2]
    else:
        exp = model.predict(X)
    exp = np.asarray(exp, dtype=float).reshape(len(X), -1)
    worst = 0.0
    for i, row in enumerate(X):
        g = oracle_predict(dump, [float(v) for v in row])
        for c, gv in enumerate(g):
            worst = max(worst, abs(gv - float(exp[i][c])))
    assert worst <= tol, f"oracle mismatch {worst}"
    return exp, worst

CASES = []

def emit(case, model, dump, X, objective, num_classes, extra_meta=None):
    check_dump(dump, case)
    os.makedirs(os.path.join(OUT, case), exist_ok=True)
    exp, worst = predict_rows(model, dump, X, objective)
    # .cbm equivalence evidence: binary dump reloads and must predict identically
    cbm = os.path.join(OUT, case, "model.cbm.tmp")
    model.save_model(cbm)
    re = CatBoostRegressor() if objective == "RMSE" else CatBoostClassifier()
    re.load_model(cbm)
    if objective == "MultiClass":
        re_exp = re.predict_proba(X)
    elif objective == "Logloss":
        re_exp = re.predict_proba(X)[:, 1:2]
    else:
        re_exp = np.asarray(re.predict(X), dtype=float).reshape(len(X), -1)
    assert float(np.max(np.abs(re_exp - exp))) == 0.0, f"{case}: cbm reload differs"
    os.remove(cbm)

    cdir = os.path.join(OUT, case)
    with open(os.path.join(cdir, "model.json"), "w", newline="\n") as fh:
        json.dump(dump, fh, indent=1)
    write_csv(os.path.join(cdir, "X.csv"), X)
    write_csv(os.path.join(cdir, "expected.csv"), np.asarray(exp, dtype=float))
    meta = {
        "case": case,
        "catboost_version": CB_VER,
        "objective": objective,
        "num_features": int(np.asarray(X).shape[1]),
        "num_classes": num_classes,
        "rows": int(len(X)),
        "num_trees": len(dump["oblivious_trees"]),
        "tolerance": 1e-06,
    }
    if extra_meta:
        meta.update(extra_meta)
    with open(os.path.join(cdir, "meta.json"), "w", newline="\n") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
    CASES.append(meta)
    print(f"  {case:14s} rows={len(X):3d} trees={meta['num_trees']:2d} oracle_maxdiff={worst:.3e}")

def train_reg(rng_seed, data_seed, iters, depth, nan_col=None, nan_frac=0.0, nan_mode=None, pred_seed=0,
              n_train=80, n_pred=32, nan_pred=None, extra_pred_rows=None):
    rng = np.random.default_rng(rng_seed)
    X, y = reg_xy(np.random.default_rng(data_seed), n_train, nan_col, nan_frac)
    kw = dict(iterations=iters, depth=depth, learning_rate=0.3, random_seed=rng_seed,
              verbose=False, allow_writing_files=False)
    if nan_mode:
        kw["nan_mode"] = nan_mode
    m = CatBoostRegressor(**kw)
    m.fit(X, y)
    p = os.path.join(OUT, f"_tmp_{rng_seed}_{data_seed}.json")
    m.save_model(p, format="json")
    dump = json.load(open(p))
    os.remove(p)
    prng = np.random.default_rng(pred_seed if pred_seed else 10000 + rng_seed)
    Xp = prng.normal(size=(n_pred, 3))
    if nan_pred:
        for col, idxs in nan_pred.items():
            for i in idxs:
                Xp[i, col] = np.nan
    if extra_pred_rows is not None:
        Xp = np.vstack([Xp, np.asarray(extra_pred_rows, dtype=float)])
    return m, dump, Xp

def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"catboost {CB_VER}")

    # reg: plain numeric regression
    m, d, X = train_reg(42, 11, iters=10, depth=3, pred_seed=101)
    emit("reg", m, d, X, "RMSE", 1)

    # reg_nan: NaN-trained feature (nan_value_treatment AsFalse) + NaN rows on
    # the NaN-trained feature AND on an AsIs feature (accepted, bit 0)
    m, d, X = train_reg(42, 12, iters=8, depth=3, nan_col=2, nan_frac=0.25, pred_seed=102,
                        n_pred=38, nan_pred={2: list(range(0, 10)), 0: [36, 37]})
    emit("reg_nan", m, d, X, "RMSE", 1)

    # reg_nan_max: NaN-trained with nan_mode=Max (treatment AsTrue -> bit 1)
    rng = np.random.default_rng(31)
    X, y = reg_xy(rng, 80, nan_col=1, nan_frac=0.3)
    m = CatBoostRegressor(iterations=8, depth=3, learning_rate=0.3, random_seed=42,
                          nan_mode="Max", verbose=False, allow_writing_files=False)
    m.fit(X, y)
    p = os.path.join(OUT, "_tmp_max.json"); m.save_model(p, format="json")
    d = json.load(open(p)); os.remove(p)
    prng = np.random.default_rng(103)
    Xp = prng.normal(size=(30, 3)); Xp[0:10, 1] = np.nan
    emit("reg_nan_max", m, d, Xp, "RMSE", 1)

    # binary: Logloss, probability of class 1
    rng = np.random.default_rng(21)
    Xb = rng.normal(size=(60, 3))
    yb = (Xb[:, 0] + 0.5 * Xb[:, 1] > 0).astype(int)
    m = CatBoostClassifier(iterations=10, depth=3, learning_rate=0.3, random_seed=7,
                           verbose=False, allow_writing_files=False)
    m.fit(Xb, yb)
    p = os.path.join(OUT, "_tmp_bin.json"); m.save_model(p, format="json")
    d = json.load(open(p)); os.remove(p)
    Xp = np.random.default_rng(104).normal(size=(32, 3))
    emit("binary", m, d, Xp, "Logloss", 1)

    # binary_nan: Logloss with a NaN-trained feature
    rng = np.random.default_rng(22)
    Xb = rng.normal(size=(60, 3))
    Xb[:, 1] = np.where(rng.random(60) < 0.25, np.nan, Xb[:, 1])
    yb = (np.nan_to_num(Xb[:, 0]) - np.nan_to_num(Xb[:, 1]) + 0.3 * Xb[:, 2] > 0).astype(int)
    m = CatBoostClassifier(iterations=8, depth=3, learning_rate=0.3, random_seed=7,
                           verbose=False, allow_writing_files=False)
    m.fit(Xb, yb)
    p = os.path.join(OUT, "_tmp_binnan.json"); m.save_model(p, format="json")
    d = json.load(open(p)); os.remove(p)
    Xp = np.random.default_rng(105).normal(size=(34, 3)); Xp[0:8, 1] = np.nan
    emit("binary_nan", m, d, Xp, "Logloss", 1)

    # multiclass: MultiClass, 3 classes, softmax over per-class approxes
    rng = np.random.default_rng(23)
    Xm = rng.normal(size=(90, 3))
    ym = np.digitize(Xm.sum(axis=1), [-1.0, 1.0])
    m = CatBoostClassifier(iterations=15, depth=3, learning_rate=0.3, loss_function="MultiClass",
                           random_seed=7, verbose=False, allow_writing_files=False)
    m.fit(Xm, ym)
    p = os.path.join(OUT, "_tmp_mc.json"); m.save_model(p, format="json")
    d = json.load(open(p)); os.remove(p)
    Xp = np.random.default_rng(106).normal(size=(40, 3))
    emit("multiclass", m, d, Xp, "MultiClass", 3)

    # deep: depth-6 trees, 20 iterations
    m, d, X = train_reg(42, 13, iters=20, depth=6, pred_seed=107, n_pred=30)
    emit("deep", m, d, X, "RMSE", 1)

    # shallow: depth-2 trees, 4 iterations
    m, d, X = train_reg(42, 14, iters=4, depth=2, pred_seed=108, n_pred=24)
    emit("shallow", m, d, X, "RMSE", 1)

    # straddle: rows on and around borders - strict > and f32 quantization
    m, d, X = train_reg(42, 15, iters=5, depth=3, pred_seed=109, n_pred=4)
    borders = []
    for f in d["features_info"]["float_features"]:
        uniq = sorted(set(f["borders"]))
        for b in uniq[:2]:
            borders.append((f["feature_index"], b))
    base = np.random.default_rng(110).normal(size=(1, 3))[0]
    rows = []
    for ffi, b in borders:
        for v in [b, float(np.nextafter(np.float32(b), np.float32(np.inf))),
                  float(np.nextafter(np.float32(b), np.float32(-np.inf))), b + 1e-12, b - 1e-12]:
            r = list(base); r[ffi] = v
            rows.append(r)
    r = list(base); r[0] = math.inf; rows.append(r)
    r = list(base); r[1] = -math.inf; rows.append(r)
    X = np.vstack([X, np.asarray(rows, dtype=float)])
    emit("straddle", m, d, X, "RMSE", 1,
         extra_meta={"note": "rows on borders exactly / adjacent f32 / sub-f32 f64 wiggles / +-inf"})

    with open(os.path.join(OUT, "manifest.json"), "w", newline="\n") as fh:
        json.dump(CASES, fh, indent=2)
        fh.write("\n")
    total_rows = sum(c["rows"] for c in CASES)
    print(f"manifest: {len(CASES)} cases, {total_rows} rows")
    assert len(CASES) >= 9 and total_rows > 150
    print("GEN FIXTURES DONE - all rows oracle-verified against libcatboost", CB_VER)

if __name__ == "__main__":
    main()