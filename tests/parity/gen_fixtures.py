"""Parity fixture generator for xgboost-infer (captain-owned test tooling).

Trains tiny XGBoost models with fixed seeds and commits, per case:
  model.json    - booster.save_model JSON (the crate input format)
  X.csv         - prediction rows (comma separated, "nan" for missing)
  expected.csv  - booster.predict output of the RELOADED model (full precision)
  meta.json     - objective, num_features, num_classes, base_score, stats

Includes adversarial probe rows: features exactly equal to f32 thresholds,
values straddling f32/f64 threshold representations, and NaN patterns.

A pure-python reimplementation of the prediction pipeline (the "hand oracle")
verifies every generated row against libxgboost before committing.

Usage:
  python gen_fixtures.py --cases reg_d3,binary_d4 --out tests/parity/fixtures
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import xgboost as xgb

# ---------------- hand oracle (mirrors the frozen Rust contract) ----------------

def q32(v):
    return float(np.float32(v))

def walk_tree(tree, feats):
    i = 0
    while tree["left_children"][i] != -1 or tree["right_children"][i] != -1:
        f = tree["split_indices"][i]
        raw = feats[f]
        thr = q32(tree["split_conditions"][i])
        if math.isnan(raw):
            go_left = bool(tree["default_left"][i])
        else:
            go_left = q32(raw) < thr
        i = tree["left_children"][i] if go_left else tree["right_children"][i]
    return q32(tree["split_conditions"][i])

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def logit(p):
    return math.log(p / (1.0 - p))

def predict_hand(model_json, feats):
    lmp = model_json["learner"]["learner_model_param"]
    obj = model_json["learner"]["objective"]["name"]
    gbm = model_json["learner"]["gradient_booster"]["model"]
    trees = gbm["trees"]
    ti = gbm.get("tree_info", [0] * len(trees))
    bs = [float(x) for x in lmp["base_score"].strip("[]").split(",")]
    if obj == "multi:softprob":
        nclass = int(lmp["num_class"])
        margins = []
        for c in range(nclass):
            b = bs[c] if len(bs) == nclass else bs[0]
            margins.append(b + sum(walk_tree(t, feats) for t, k in zip(trees, ti) if k == c))
        mx = max(margins)
        ex = [math.exp(v - mx) for v in margins]
        tot = sum(ex)
        return [e / tot for e in ex]
    b = bs[0]
    s = sum(walk_tree(t, feats) for t in trees)
    if obj == "binary:logistic":
        return [sigmoid(logit(b) + s)]
    return [b + s]  # reg:squarederror: identity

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

# ---------------- model training ----------------

def train_case(case, rng):
    params = dict(case["params"])
    n_train, n_features = case["n_train"], case["n_features"]
    feature_names = case.get("feature_names")
    X_clean = rng.normal(size=(n_train, n_features)).astype(np.float64)
    obj = params["objective"]
    if obj == "reg:squarederror":
        y = (rng.normal(size=n_train) + X_clean[:, 0] * 2.0 - X_clean[:, 1]).astype(np.float64)
    elif obj == "binary:logistic":
        z = X_clean[:, 0] * 1.5 - X_clean[:, 2] + rng.normal(scale=0.3, size=n_train)
        y = (z > 0).astype(np.float64)
    else:
        z = np.column_stack([X_clean[:, 0] * 1.2 - X_clean[:, 3],
                             X_clean[:, 1] * 0.8, X_clean[:, 2] + 0.5])
        z += rng.normal(scale=0.2, size=z.shape)
        y = np.argmax(z, axis=1).astype(np.float64)
    X = X_clean
    if case.get("train_nan_frac", 0.0):
        X = X_clean.copy()
        X[rng.random(size=X.shape) < case["train_nan_frac"]] = np.nan
    kwargs = {"label": y, "missing": np.nan}
    if feature_names:
        kwargs["feature_names"] = feature_names
    dtrain = xgb.DMatrix(X, **kwargs)
    return xgb.train(params, dtrain, num_boost_round=case["rounds"])

def probe_rows(model_json, n_features, rng, base_rows):
    """Adversarial rows pinning: exact f32 thresholds, f32/f64 straddle, NaN routing."""
    rows = []
    trees = model_json["learner"]["gradient_booster"]["model"]["trees"]
    seen = set()
    for t in trees:
        for i in range(len(t["split_indices"])):
            if t["left_children"][i] == -1 and t["right_children"][i] == -1:
                continue
            f = t["split_indices"][i]
            if f >= n_features or f in seen:
                continue
            seen.add(f)
            thr_f64 = t["split_conditions"][i]
            thr_f32 = q32(thr_f64)
            for base in base_rows[:2]:
                for val in (thr_f32, thr_f64, (thr_f32 + thr_f64) / 2.0,
                            math.nextafter(thr_f32, -math.inf), float("nan")):
                    r = list(base)
                    r[f] = val
                    rows.append(r)
            if len(seen) >= 3:
                break
        if len(seen) >= 3:
            break
    return rows[:24]

# ---------------- case generation ----------------

def generate_case(out_dir, case, rng):
    booster = train_case(case, rng)
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.json")
    booster.save_model(model_path)
    with open(model_path) as f:
        model_json = json.load(f)

    # ground truth = the reloaded model (the JSON file is the contract)
    reloaded = xgb.Booster()
    reloaded.load_model(model_path)

    n_features = case["n_features"]
    clean = rng.normal(size=(case["n_rows"], n_features))
    clean[rng.random(size=clean.shape) < 0.12] = np.nan
    rows = [list(r) for r in clean]
    rows += probe_rows(model_json, n_features, rng, [list(r) for r in clean[:3]])

    X = np.asarray(rows, dtype=np.float64)
    pd_kwargs = {"missing": np.nan}
    if case.get("feature_names"):
        pd_kwargs["feature_names"] = case["feature_names"]
    preds = reloaded.predict(xgb.DMatrix(X, **pd_kwargs))
    preds2 = np.asarray(preds, dtype=np.float64)
    if preds2.ndim == 1:
        expected = [[float(v)] for v in preds2]
    else:
        expected = [[float(v) for v in row] for row in preds2]

    # hand-oracle verification of EVERY row (validates the frozen contract)
    lmp = model_json["learner"]["learner_model_param"]
    gbm = model_json["learner"]["gradient_booster"]["model"]
    dl_count = sum(1 for t in gbm["trees"] for v in t["default_left"] if v)
    n_splits = sum(1 for t in gbm["trees"]
                   for i in range(len(t["left_children"]))
                   if not (t["left_children"][i] == -1 and t["right_children"][i] == -1))
    tol = 3e-7
    for r, exp in zip(rows, expected):
        h = predict_hand(model_json, r)
        for a, b in zip(h, exp):
            if abs(a - b) > tol:
                print(f"FATAL hand-oracle mismatch in {case['name']}: row={r} "
                      f"hand={h} expected={exp}", file=sys.stderr)
                sys.exit(1)

    write_csv(os.path.join(out_dir, "X.csv"), rows)
    write_csv(os.path.join(out_dir, "expected.csv"), expected)
    meta = {
        "case": case["name"],
        "xgboost_version": xgb.__version__,
        "objective": case["params"]["objective"],
        "num_features": n_features,
        "num_classes": int(lmp.get("num_class", "0")),
        "base_score": lmp["base_score"],
        "rows": len(rows),
        "num_trees": len(gbm["trees"]),
        "split_nodes_with_default_left": dl_count,
        "total_split_nodes": n_splits,
        "tolerance": 1e-6,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta

CASES = [
    dict(name="reg_d3", params=dict(objective="reg:squarederror", max_depth=3, eta=0.3),
         n_features=6, n_train=120, n_rows=16, rounds=5),
    dict(name="reg_d2_missing", params=dict(objective="reg:squarederror", max_depth=2, eta=0.4),
         n_features=5, n_train=100, n_rows=12, rounds=4, train_nan_frac=0.15),
    dict(name="reg_base_score", params=dict(objective="reg:squarederror", max_depth=3, eta=0.3,
                                             base_score=1.7),
         n_features=4, n_train=100, n_rows=12, rounds=5),
    dict(name="binary_d4", params=dict(objective="binary:logistic", max_depth=4, eta=0.25),
         n_features=8, n_train=160, n_rows=20, rounds=8),
    dict(name="binary_base_score", params=dict(objective="binary:logistic", max_depth=3, eta=0.3,
                                               base_score=0.25),
         n_features=4, n_train=100, n_rows=12, rounds=6),
    dict(name="softprob_d3", params=dict(objective="multi:softprob", max_depth=3, eta=0.3,
                                         num_class=3),
         n_features=6, n_train=150, n_rows=18, rounds=9),
    dict(name="softprob_base_score", params=dict(objective="multi:softprob", max_depth=3, eta=0.25,
                                                 num_class=3, base_score=0.3),
         n_features=5, n_train=150, n_rows=15, rounds=6),
    dict(name="binary_named_features", params=dict(objective="binary:logistic", max_depth=3, eta=0.3),
         n_features=5, n_train=100, n_rows=12, rounds=6,
         feature_names=["age", "income", "score", "tenure", "balance"]),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/parity/fixtures")
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--tag", default="", help="suffix case names (cross-version matrix, e.g. _xgboost17)")
    ap.add_argument("--manifest", default="overwrite", choices=["overwrite", "append"])
    args = ap.parse_args()
    wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
    manifest = []
    for i, case in enumerate(CASES):
        if wanted and case["name"] not in wanted:
            continue
        case = dict(case)
        if args.tag:
            case["name"] = case["name"] + args.tag
        rng = np.random.default_rng(1000 + i)
        meta = generate_case(os.path.join(args.out, case["name"]), case, rng)
        manifest.append(meta)
        print("generated", json.dumps(meta))
    mpath = os.path.join(args.out, "manifest.json")
    if args.manifest == "append" and os.path.exists(mpath):
        with open(mpath) as f:
            old_manifest = json.load(f)
        by_name = {m["case"]: m for m in old_manifest}
        for m in manifest:
            by_name[m["case"]] = m
        manifest = list(by_name.values())
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print("done:", len(manifest), "cases in manifest")

if __name__ == "__main__":
    main()
