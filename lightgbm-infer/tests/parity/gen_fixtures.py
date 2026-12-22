"""Parity fixture generator for lightgbm-infer (captain-owned test tooling).

Trains tiny LightGBM models with fixed seeds and commits, per case:
  model.txt     - Booster.save_model text dump (the crate input format)
  X.csv         - prediction rows (comma separated, "nan" for missing)
  expected.csv  - Booster.predict output of the RELOADED model (full precision)
  meta.json     - objective, shapes, stats

Covers: regression (plain / NaN-trained), binary, multiclass, native
categorical splits, and early stopping (saved model contains exactly the
best_iteration trees). A pure-python reimplementation of the frozen
prediction contract (the "hand oracle") verifies every generated row against
lib_lightgbm before committing.

Usage:
  python gen_fixtures.py --out tests/parity/fixtures
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

LGBM_VERSION = lgb.__version__

# ---------------- text model parsing + hand oracle (frozen contract) ----------------

def parse_model(txt):
    header = {}
    trees = []
    for line in txt.splitlines():
        if line.startswith("Tree="):
            trees.append({})
        elif "=" in line and (trees and len(trees[-1]) < 20):
            k, v = line.split("=", 1)
            if k in ("split_feature", "threshold", "decision_type", "left_child",
                     "right_child", "leaf_value", "cat_threshold", "cat_boundaries"):
                trees[-1][k] = v
        elif "=" in line and not trees:
            k, v = line.split("=", 1)
            header[k] = v
    for t in trees:
        t["sf"] = [int(x) for x in t["split_feature"].split()]
        t["th"] = [float(x) for x in t["threshold"].split()]
        t["dt"] = [int(x) for x in t["decision_type"].split()]
        t["lc"] = [int(x) for x in t["left_child"].split()]
        t["rc"] = [int(x) for x in t["right_child"].split()]
        t["lv"] = [float(x) for x in t["leaf_value"].split()]
        if "cat_boundaries" in t:
            t["cb"] = [int(x) for x in t["cat_boundaries"].split()]
            t["ct"] = [int(x) for x in t["cat_threshold"].split()]
    return header, trees

def walk(t, feats):
    node = 0
    cat_i = 0
    while True:
        f = t["sf"][node]
        d = t["dt"][node]
        v = feats[f]
        if d & 1:  # categorical: bitset membership; NaN -> default_left mask
            if math.isnan(v):
                go_left = (d & 2) != 0
            else:
                b0 = t["cb"][cat_i]; b1 = t["cb"][cat_i + 1]
                cat_i += 1
                words = t["ct"][b0:b1]
                vi = int(v)
                w = words[vi // 32] if vi // 32 < len(words) else 0
                go_left = ((w >> (vi % 32)) & 1) == 1
        elif math.isnan(v):
            # missing_type (d >> 2) & 3: 2 = NaN-aware -> default_left; else NaN acts as 0.0
            if ((d >> 2) & 3) == 2:
                go_left = (d & 2) != 0
            else:
                go_left = 0.0 <= t["th"][node]
        else:
            thr = t["th"][node]
            if thr < 0.0 and abs(thr) < 1e-30:
                # empirically pinned (lib_lightgbm 4.7.0): the negative zero-bin
                # magic threshold (printed as -f32(1e-35)) compares STRICTLY.
                go_left = v < thr
            else:
                go_left = v <= thr
        nxt = t["lc"][node] if go_left else t["rc"][node]
        if nxt < 0:
            return t["lv"][-(nxt + 1)]
        node = nxt

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def predict_hand(txt, feats):
    header, trees = parse_model(txt)
    objective = header["objective"].split()[0]
    nclass = int(header.get("num_class", "1"))
    if objective == "multiclass":
        k = int(header["num_tree_per_iteration"])
        margins = [sum(walk(t, feats) for t in trees[c::k]) for c in range(nclass)]
        mx = max(margins)
        ex = [math.exp(v - mx) for v in margins]
        tot = sum(ex)
        return [e / tot for e in ex]
    s = sum(walk(t, feats) for t in trees)
    if objective == "binary":
        return [sigmoid(s)]
    return [s]  # regression

# ---------------- csv helpers ----------------

def fmt(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return ("-" if v < 0 else "") + "inf"
    return repr(v)

def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        for row in rows:
            f.write(",".join(fmt(v) for v in row) + "\n")

# ---------------- cases ----------------

def train_case(case, rng):
    params = dict(case["params"])
    n_train, n_features = case["n_train"], case["n_features"]
    cat_spec = case.get("categorical")
    X = rng.normal(size=(n_train, n_features))
    obj = params["objective"]
    if cat_spec:
        idx, n_cats = cat_spec["index"], cat_spec["n_cats"]
        codes = rng.integers(0, n_cats, size=n_train)
        X[:, idx] = codes
        y = (np.isin(codes, cat_spec["positive"]).astype(float)
             + 0.3 * X[:, 0] + rng.normal(scale=0.15, size=n_train) > 0.7).astype(float)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)])
        df.iloc[:, idx] = pd.Categorical(codes, categories=list(range(n_cats)))
        data = lgb.Dataset(df, label=y, categorical_feature=[idx])
    else:
        if obj == "regression":
            y = 2.0 * X[:, 0] - X[:, 1] + 0.4 * X[:, 2] + rng.normal(scale=0.1, size=n_train)
        elif obj == "binary":
            y = (X[:, 0] - X[:, 2] + rng.normal(scale=0.2, size=n_train) > 0).astype(float)
        else:
            z = np.column_stack([X[:, 0], X[:, 1] * 0.7, X[:, 2] + 0.5])
            z += rng.normal(scale=0.15, size=z.shape)
            y = np.argmax(z, axis=1).astype(float)
        if case.get("train_nan_frac", 0.0):
            Xn = X.copy()
            Xn[rng.random(size=Xn.shape) < case["train_nan_frac"]] = np.nan
            y = np.nan_to_num(y) if obj != "regression" else y
        else:
            Xn = X
        data = lgb.Dataset(Xn, label=y)
    kwargs = {}
    if case.get("early_stop"):
        kwargs = dict(num_boost_round=200,
                      valid_sets=[lgb.Dataset(rng.normal(size=(40, n_features)),
                                             label=rng.random(size=40) > 0.5)],
                      callbacks=[lgb.early_stopping(3, verbose=False)])
    else:
        kwargs = dict(num_boost_round=case["rounds"])
    return lgb.train(params, data, **kwargs)

def probe_rows(header_trees_txt, n_features, rng, base_rows, case=None):
    rows = []
    header, trees = parse_model(header_trees_txt)
    if case is not None and case.get("categorical"):
        spec = case["categorical"]
        idx, n_cats = spec["index"], spec["n_cats"]
        for base in base_rows[:2]:
            for code in list(range(n_cats)) + [n_cats + 2, n_cats + 9, None]:
                r = list(base)
                r[idx] = float("nan") if code is None else float(code)
                rows.append(r)
            r = list(base)
            r[0] = float("nan")
            rows.append(r)
        return rows[:24]
    # threshold probes: lgbm thresholds are f64 (no quantization) - probe exact equality
    seen = set()
    for t in trees:
        for i, f in enumerate(t["sf"]):
            if t["lc"][i] < 0 and t["rc"][i] < 0:
                continue
            if f in seen:
                continue
            if t["dt"][i] & 1:
                continue
            seen.add(f)
            thr = t["th"][i]
            for base in base_rows[:2]:
                for val in (thr, math.nextafter(thr, math.inf), math.nextafter(thr, -math.inf),
                            float("nan")):
                    r = list(base)
                    r[f] = val
                    rows.append(r)
            if len(seen) >= 3:
                break
        if len(seen) >= 3:
            break
    return rows[:24]

def generate_case(out_dir, case, rng):
    booster = train_case(case, rng)
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.txt")
    booster.save_model(model_path)
    with open(model_path) as f:
        txt = f.read()
    header, trees = parse_model(txt)

    reloaded = lgb.Booster(model_file=model_path)

    n_features = int(header["max_feature_idx"]) + 1
    clean = rng.normal(size=(case["n_rows"], n_features))
    clean[rng.random(size=clean.shape) < 0.12] = np.nan
    if case.get("categorical"):
        idx, n_cats = case["categorical"]["index"], case["categorical"]["n_cats"]
        clean[:, idx] = rng.integers(0, n_cats, size=case["n_rows"]).astype(float)
    rows = [list(r) for r in clean]
    rows += probe_rows(txt, n_features, rng, [list(r) for r in clean[:3]], case)

    X = np.asarray(rows, dtype=np.float64)
    preds = reloaded.predict(X)
    preds2 = np.asarray(preds, dtype=np.float64)
    if preds2.ndim == 1:
        expected = [[float(v)] for v in preds2]
    else:
        expected = [[float(v) for v in row] for row in preds2]

    tol = 1e-9
    for r, exp in zip(rows, expected):
        h = predict_hand(txt, r)
        for a, b in zip(h, exp):
            if abs(a - b) > tol:
                print(f"FATAL hand-oracle mismatch in {case['name']}: row={r} "
                      f"hand={h} expected={exp}", file=sys.stderr)
                sys.exit(1)

    write_csv(os.path.join(out_dir, "X.csv"), rows)
    write_csv(os.path.join(out_dir, "expected.csv"), expected)
    meta = {
        "case": case["name"],
        "lightgbm_version": LGBM_VERSION,
        "objective": case["params"]["objective"].split()[0],
        "num_features": n_features,
        "num_classes": int(header.get("num_class", "1")),
        "rows": len(rows),
        "num_trees": len(trees),
        "best_iteration": getattr(booster, "best_iteration", None) if case.get("early_stop") else None,
        "tolerance": 1e-6,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta

CASES = [
    dict(name="reg", params=dict(objective="regression", learning_rate=0.1,
                                  num_leaves=15, verbose=-1, seed=7),
         n_features=5, n_train=150, n_rows=16, rounds=10),
    dict(name="reg_missing", params=dict(objective="regression", learning_rate=0.1,
                                         num_leaves=15, verbose=-1, seed=8),
         n_features=5, n_train=150, n_rows=14, rounds=8, train_nan_frac=0.12),
    dict(name="binary", params=dict(objective="binary", learning_rate=0.1,
                                    num_leaves=15, verbose=-1, seed=3),
         n_features=5, n_train=150, n_rows=16, rounds=10),
    dict(name="multiclass", params=dict(objective="multiclass", num_class=3,
                                        learning_rate=0.1, num_leaves=7, verbose=-1, seed=5),
         n_features=5, n_train=150, n_rows=16, rounds=5),
    dict(name="categorical", params=dict(objective="binary", learning_rate=0.3,
                                         num_leaves=9, min_data_in_leaf=20, verbose=-1, seed=4),
         n_features=3, n_train=400, n_rows=14, rounds=4,
         categorical=dict(index=2, n_cats=6, positive=[1, 3, 5])),
    dict(name="early_stop", params=dict(objective="binary", learning_rate=0.5,
                                        num_leaves=31, verbose=-1, seed=11),
         n_features=5, n_train=150, n_rows=12, rounds=0, early_stop=True),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/parity/fixtures")
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    args = ap.parse_args()
    wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
    manifest = []
    for i, case in enumerate(CASES):
        if wanted and case["name"] not in wanted:
            continue
        rng = np.random.default_rng(2000 + i)
        meta = generate_case(os.path.join(args.out, case["name"]), case, rng)
        manifest.append(meta)
        print("generated", json.dumps(meta))
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("done:", len(manifest), "cases")

if __name__ == "__main__":
    main()
