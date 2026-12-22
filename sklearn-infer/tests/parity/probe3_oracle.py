"""Wave 7 probe 3: hand oracle + reference engine for the sklearn-infer/1 contract.

Two roles (captain-owned, gates all wave-7 merges):

1. REFERENCE ENGINE (pure python, implements schema.md section 4 exactly):
   ref_outputs(model_dict, rows) -> dict of {"predict", "predict_proba",
   "decision_function", "score_samples"} as applicable. gen_fixtures.py imports
   this to verify every fixture row against sklearn outputs before commit;
   the Rust crate must reproduce it at 1e-6.

2. SELF-TEST (run as a script): trains a deterministic matrix of sklearn
   1.7.2 models, exports each via an INDEPENDENT inline exporter (straight
   from sklearn internals, no dependency on export_model.py), and compares
   the reference engine against sklearn itself: EXACT for discrete outputs
   (class labels, +-1), 1e-9 guard band for float outputs (bit-exact expected
   wherever op order is mirrored; ULP diffs are reported, never silently
   accepted). Also proves the f32-cast straddle rows actually discriminate
   a naive-f64 implementation.

Usage:
  python probe3_oracle.py          # self-test, exit 0 = green
"""
import math
import numpy as np
from scipy.special import expit, softmax

EPS = 1.1920928955078125e-07  # 2^-23, sklearn float32 machine epsilon clip
GAMMA = 0.5772156649015329    # np.euler_gamma


def c_apl(n):
    """sklearn _average_path_length(n), exact op order."""
    n = float(n)
    if n <= 1.0:
        return 0.0
    if n == 2.0:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + GAMMA) - 2.0 * (n - 1.0) / n


def cast32(x):
    """(f64)(f32)x - the universal input cast."""
    return float(np.float32(x))


def _isnan(x):
    return isinstance(x, float) and math.isnan(x) or (hasattr(x, "__getitem__") is False and np.isnan(x))


# ----------------------------- reference engine -----------------------------

def _walk_leaf(tree, row, remap=None):
    left = tree["left"]
    feature = tree["feature"]
    threshold = tree["threshold"]
    mgl = tree["missing_go_to_left"]
    node = 0
    while left[node] != -1:
        f = feature[node]
        if remap is not None:
            f = remap[f]
        x32 = cast32(row[f])
        if math.isnan(x32):
            node = left[node] if mgl[node] else tree["right"][node]
        elif x32 <= threshold[node]:
            node = left[node]
        else:
            node = tree["right"][node]
    return node


def _tree_out(tree, rows, remap=None):
    leaves = [_walk_leaf(tree, r, remap) for r in rows]
    vals = tree["values"]
    return [list(vals[i]) for i in leaves]


def _argmax_first(row):
    best = 0
    for i in range(1, len(row)):
        if row[i] > row[best]:
            best = i
    return best


def _dt_proba(model, rows):
    tree = model["tree"]
    out = [list(model["tree"]["values"][_walk_leaf(tree, r)]) for r in rows]
    return np.asarray(out, dtype=np.float64)


def ref_outputs(model, rows):
    """Reference engine on an exported sklearn-infer/1 dict (schema section 4)."""
    kind = model["kind"]
    res = {}
    if kind in ("decision_tree", "random_forest", "extra_trees"):
        classes = model.get("classes")
        if model["task"] == "classification":
            if kind == "decision_tree":
                proba = _dt_proba(model, rows)
            else:
                proba = _dt_proba({"tree": model["trees"][0]}, rows)
            if kind != "decision_tree":
                for t in model["trees"][1:]:
                    proba = proba + _dt_proba({"tree": t}, rows)
                proba = proba / len(model["trees"])
            res["predict_proba"] = proba
            res["predict"] = [classes[_argmax_first(list(p))] for p in proba]
        else:
            pred = np.asarray([_dt_proba(model, rows)[i][0] for i in range(len(rows))]) if kind == "decision_tree" else None
            if kind == "decision_tree":
                pred = np.asarray([model["tree"]["values"][_walk_leaf(model["tree"], r)][0] for r in rows], dtype=np.float64)
            else:
                acc = None
                for t in model["trees"]:
                    p = np.asarray([t["values"][_walk_leaf(t, r)][0] for r in rows], dtype=np.float64)
                    acc = p if acc is None else acc + p
                pred = acc / len(model["trees"])
            res["predict"] = pred
        return res

    if kind == "gradient_boosting_classifier":
        classes = model["classes"]
        K = len(classes)
        lr = model["learning_rate"]
        prior = model["init_prior"]
        n = len(rows)
        if K == 2:
            p1 = prior[1]
            pc = min(max(p1, EPS), 1.0 - EPS)
            logit = np.log(pc / (1.0 - pc))
            if model["loss"] == "exponential":
                logit = 0.5 * logit
            raw = np.full(n, logit)
            for stage in model["trees"]:
                t = stage[0]
                means = np.asarray([t["values"][_walk_leaf(t, r)][0] for r in rows], dtype=np.float64)
                raw = raw + lr * means
            res["decision_function"] = raw
            if model["loss"] == "log_loss":
                p1s = expit(raw)
                res["predict_proba"] = np.stack([1.0 - p1s, p1s], axis=1)
            else:  # exponential
                p1s = expit(2.0 * raw)
                res["predict_proba"] = np.stack([1.0 - p1s, p1s], axis=1)
            res["predict"] = [classes[1] if v >= 0.0 else classes[0] for v in raw]
        else:
            if model["loss"] == "exponential":
                raise ValueError("exponential loss is binary-only")
            lpc = np.log(np.clip(np.asarray(prior, dtype=np.float64), EPS, 1.0 - EPS))
            raw = np.tile(lpc - lpc.mean(), (n, 1))
            for stage in model["trees"]:
                for k, t in enumerate(stage):
                    means = np.asarray([t["values"][_walk_leaf(t, r)][0] for r in rows], dtype=np.float64)
                    raw[:, k] = raw[:, k] + lr * means
            res["decision_function"] = raw
            res["predict_proba"] = softmax(raw, axis=1)
            res["predict"] = [classes[_argmax_first(list(r))] for r in raw]
        return res

    if kind == "gradient_boosting_regressor":
        lr = model["learning_rate"]
        raw = np.full(len(rows), model["init_constant"], dtype=np.float64)
        for t in model["trees"]:
            means = np.asarray([t["values"][_walk_leaf(t, r)][0] for r in rows], dtype=np.float64)
            raw = raw + lr * means
        res["predict"] = raw
        res["decision_function"] = raw
        return res

    if kind == "adaboost_classifier":
        classes = model["classes"]
        K = len(classes)
        ws = model["weights"]
        n = len(rows)
        acc = np.zeros((n, K))
        for w, t in zip(ws, model["trees"]):
            leafrows = [list(t["values"][_walk_leaf(t, r)]) for r in rows]
            for i, lr_ in enumerate(leafrows):
                j = _argmax_first(lr_)
                for k in range(K):
                    acc[i, k] += w if k == j else (-1.0 / (K - 1)) * w
        norm = float(np.sum(np.asarray(ws, dtype=np.float64)))
        if K == 2:
            pred = acc / norm
            pred[:, 0] *= -1.0
            d = pred.sum(axis=1)
            res["decision_function"] = d
            proba = softmax(np.stack([-d / 2.0, d / 2.0], axis=1), axis=1)
            res["predict_proba"] = proba
            res["predict"] = [classes[1] if v > 0.0 else classes[0] for v in d]
        else:
            d = acc / norm
            res["decision_function"] = d
            res["predict_proba"] = softmax(d / (K - 1), axis=1)
            res["predict"] = [classes[_argmax_first(list(r))] for r in d]
        return res

    if kind == "adaboost_regressor":
        ws = np.asarray(model["weights"], dtype=np.float64)
        preds = []
        for t in model["trees"]:
            preds.append(np.asarray([t["values"][_walk_leaf(t, r)][0] for r in rows], dtype=np.float64))
        out = []
        for i in range(len(rows)):
            vals = np.asarray([p[i] for p in preds])
            order = np.argsort(vals, kind="stable")
            sv = vals[order]
            sw = ws[order]
            csum = np.cumsum(sw)
            total = csum[-1]
            idx = int(np.argmax(csum >= 0.5 * total))
            out.append(float(sv[idx]))
        res["predict"] = np.asarray(out)
        return res

    if kind == "isolation_forest":
        den = model["denominator"]
        off = model["offset"]
        efs = model["estimator_features"]
        scores = np.zeros(len(rows))
        for ti, t in enumerate(model["trees"]):
            remap = efs[ti] if efs is not None else None
            terms = np.asarray([t["iso_depth_term"][_walk_leaf(t, r, remap)] for r in rows], dtype=np.float64)
            scores = scores + terms
        score = -(np.power(2.0, -(scores / den)))
        decision = score - off
        res["score_samples"] = score
        res["decision_function"] = decision
        res["predict"] = [-1 if v < 0.0 else 1 for v in decision]
        return res

    raise ValueError("unknown kind " + str(kind))


# ------------------------- independent inline exporter ----------------------

def _export_tree(state, cls=True):
    nodes = state["nodes"]
    n = len(nodes)
    left = [int(x) for x in nodes["left_child"]]
    right = [int(x) for x in nodes["right_child"]]
    feature = [int(x) if int(x) >= 0 else -1 for x in nodes["feature"]]
    threshold = [float(x) for x in nodes["threshold"]]
    mgl = [bool(x) for x in nodes["missing_go_to_left"]]
    values = state["values"]
    if cls:
        rows = values[:, 0, :].astype(np.float64)
        out_rows = []
        for i in range(n):
            if left[i] == -1:
                s = rows[i].sum()
                out_rows.append(list(rows[i] / s))
            else:
                out_rows.append(list(rows[i]))
    else:
        out_rows = [[float(v)] for v in values[:, 0, 0]]
    return {"left": left, "right": right, "feature": feature, "threshold": threshold,
            "missing_go_to_left": mgl, "values": out_rows}


def _depths_1based(state):
    nodes = state["nodes"]
    n = len(nodes)
    d = [0] * n
    stack = [(0, 1)]
    while stack:
        node, depth = stack.pop()
        d[node] = depth
        l = int(nodes[node]["left_child"])
        if l != -1:
            stack.append((l, depth + 1))
            stack.append((int(nodes[node]["right_child"]), depth + 1))
    return d


def export_dt(model):
    cls = model.__class__.__name__.endswith("Classifier")
    state = model.tree_.__getstate__()
    d = {"format": "sklearn-infer/1", "kind": "decision_tree",
         "n_features": int(model.n_features_in_), "feature_names": None,
         "task": "classification" if cls else "regression",
         "tree": _export_tree(state, cls)}
    if cls:
        d["classes"] = model.classes_.tolist()
    return d


def export_forest(model, kind):
    cls = model.__class__.__name__.endswith("Classifier")
    d = {"format": "sklearn-infer/1", "kind": kind,
         "n_features": int(model.n_features_in_), "feature_names": None,
         "task": "classification" if cls else "regression",
         "trees": [_export_tree(t.tree_.__getstate__(), cls) for t in model.estimators_]}
    if cls:
        d["classes"] = model.classes_.tolist()
    return d


def export_gbc(model):
    K = int(model.n_classes_)
    d = {"format": "sklearn-infer/1", "kind": "gradient_boosting_classifier",
         "n_features": int(model.n_features_in_), "feature_names": None,
         "classes": model.classes_.tolist(), "loss": model.loss,
         "learning_rate": float(model.learning_rate),
         "init_prior": [float(x) for x in model.init_.class_prior_],
         "trees": [[_export_tree(t.tree_.__getstate__(), False) for t in stage]
                   for stage in model.estimators_]}
    return d


def export_gbr(model):
    return {"format": "sklearn-infer/1", "kind": "gradient_boosting_regressor",
            "n_features": int(model.n_features_in_), "feature_names": None,
            "loss": model.loss, "learning_rate": float(model.learning_rate),
            "init_constant": float(model.init_.constant_[0][0]),
            "trees": [_export_tree(t.tree_.__getstate__(), False) for t in np.ravel(model.estimators_)]}


def export_ada_cls(model):
    return {"format": "sklearn-infer/1", "kind": "adaboost_classifier",
            "n_features": int(model.n_features_in_), "feature_names": None,
            "classes": model.classes_.tolist(),
            "weights": [float(w) for w in model.estimator_weights_],
            "trees": [_export_tree(t.tree_.__getstate__(), True) for t in np.ravel(model.estimators_)]}


def export_ada_reg(model):
    return {"format": "sklearn-infer/1", "kind": "adaboost_regressor",
            "n_features": int(model.n_features_in_), "feature_names": None,
            "weights": [float(w) for w in model.estimator_weights_],
            "trees": [_export_tree(t.tree_.__getstate__(), False) for t in np.ravel(model.estimators_)]}


def export_iso(model):
    n_est = len(model.estimators_)
    den = float(n_est * c_apl(int(model.max_samples_)))
    trees = []
    for t in model.estimators_:
        state = t.tree_.__getstate__()
        tr = _export_tree(state, False)
        depth = _depths_1based(state)
        ns = [int(x) for x in state["nodes"]["n_node_samples"]]
        tr["iso_depth_term"] = [float(depth[i] + c_apl(ns[i]) - 1.0) for i in range(len(depth))]
        trees.append(tr)
    mf = getattr(model, "max_features", 1.0)
    if mf is not None and float(mf) < 1.0:
        efs = [[int(x) for x in ef] for ef in model.estimators_features_]
    else:
        efs = None
    return {"format": "sklearn-infer/1", "kind": "isolation_forest",
            "n_features": int(model.n_features_in_), "feature_names": None,
            "trees": trees, "estimator_features": efs,
            "denominator": den, "offset": float(model.offset_)}


def export_model_dict(model):
    name = model.__class__.__name__
    if name == "DecisionTreeClassifier" or name == "DecisionTreeRegressor":
        return export_dt(model)
    if name in ("RandomForestClassifier", "RandomForestRegressor"):
        return export_forest(model, "random_forest")
    if name in ("ExtraTreesClassifier", "ExtraTreesRegressor"):
        return export_forest(model, "extra_trees")
    if name == "GradientBoostingClassifier":
        return export_gbc(model)
    if name == "GradientBoostingRegressor":
        return export_gbr(model)
    if name == "AdaBoostClassifier":
        return export_ada_cls(model)
    if name == "AdaBoostRegressor":
        return export_ada_reg(model)
    if name == "IsolationForest":
        return export_iso(model)
    raise ValueError("unsupported " + name)


# --------------------------------- self-test --------------------------------

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(("PASS " if ok else "FAIL ") + name + ((" | " + detail) if detail else ""))


def fcmp(name, a, b, tol=1e-9):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        check(name, False, "shape %s vs %s" % (a.shape, b.shape))
        return
    md = float(np.max(np.abs(a - b))) if a.size else 0.0
    exact = bool(np.array_equal(a, b))
    check(name, exact or md <= tol, "exact" if exact else "maxdiff=%.3e" % md)


def dcmp(name, a, b):
    a = list(a); b = list(b)
    ok = len(a) == len(b) and all(x == y for x, y in zip(a, b))
    check(name, ok, "" if ok else "first mismatch " + str(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)))


def selftest():
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                                  ExtraTreesClassifier, ExtraTreesRegressor,
                                  GradientBoostingClassifier, GradientBoostingRegressor,
                                  AdaBoostClassifier, AdaBoostRegressor, IsolationForest)
    rs = np.random.RandomState(42)
    X = rs.uniform(0, 10, size=(80, 5))
    ymulti = np.digitize(X[:, 0] + X[:, 1] + X[:, 2], [9.0, 17.0, 26.0])  # 4 classes
    ybin = (X[:, 0] + X[:, 1] > 10.0).astype(int)
    yreg = X[:, 0] * 1.7 - X[:, 2] * 0.9 + rs.normal(0, 0.2, 80)
    rows = [list(r) for r in X]

    def run(name, model, checks):
        d = export_model_dict(model)
        ref = ref_outputs(d, rows)
        for what, got, want in checks(model):
            if what == "predict":
                dcmp(name + " predict", ref["predict"], want)
            else:
                fcmp(name + " " + what, getattr_result(ref, what), got)

    def getattr_result(ref, what):
        return ref[what]

    dtc = DecisionTreeClassifier(max_depth=6, random_state=0).fit(X, ymulti)
    run("dt_cls", dtc, lambda m: [("predict_proba", m.predict_proba(X), None, None)][:0] or [
        ("predict_proba", m.predict_proba(X), None), ("predict", None, m.predict(X))])

    dtr = DecisionTreeRegressor(max_depth=6, random_state=0).fit(X, yreg)
    run("dt_reg", dtr, lambda m: [("predict", None, m.predict(X))])

    rfc = RandomForestClassifier(n_estimators=9, max_depth=5, random_state=0).fit(X, ymulti)
    run("rf_cls", rfc, lambda m: [("predict_proba", m.predict_proba(X), None), ("predict", None, m.predict(X))])
    rfr = RandomForestRegressor(n_estimators=9, max_depth=5, random_state=0).fit(X, yreg)
    run("rf_reg", rfr, lambda m: [("predict", None, m.predict(X))])
    etc = ExtraTreesClassifier(n_estimators=9, max_depth=5, random_state=0).fit(X, ymulti)
    run("et_cls", etc, lambda m: [("predict_proba", m.predict_proba(X), None), ("predict", None, m.predict(X))])

    gbcb = GradientBoostingClassifier(n_estimators=12, random_state=0).fit(X, ybin)
    run("gbc_bin", gbcb, lambda m: [("decision_function", m.decision_function(X), None),
                                    ("predict_proba", m.predict_proba(X), None),
                                    ("predict", None, m.predict(X))])
    gbcm = GradientBoostingClassifier(n_estimators=8, random_state=0).fit(X, ymulti)
    run("gbc_multi", gbcm, lambda m: [("decision_function", m.decision_function(X), None),
                                      ("predict_proba", m.predict_proba(X), None),
                                      ("predict", None, m.predict(X))])
    gbce = GradientBoostingClassifier(n_estimators=10, loss="exponential", random_state=0).fit(X, ybin)
    run("gbc_exp", gbce, lambda m: [("decision_function", m.decision_function(X), None),
                                    ("predict_proba", m.predict_proba(X), None),
                                    ("predict", None, m.predict(X))])

    for loss, nm in [("squared_error", "gbr_sq"), ("absolute_error", "gbr_abs"), ("huber", "gbr_hub")]:
        m = GradientBoostingRegressor(n_estimators=10, loss=loss, random_state=0).fit(X, yreg)
        run(nm, m, lambda mm: [("predict", None, mm.predict(X))])
    mq = GradientBoostingRegressor(n_estimators=10, loss="quantile", alpha=0.3, random_state=0).fit(X, yreg)
    run("gbr_q", mq, lambda m: [("predict", None, m.predict(X))])

    adab = AdaBoostClassifier(n_estimators=11, random_state=0).fit(X, ybin)
    run("ada_bin", adab, lambda m: [("decision_function", m.decision_function(X), None),
                                    ("predict_proba", m.predict_proba(X), None),
                                    ("predict", None, m.predict(X))])
    adam = AdaBoostClassifier(n_estimators=11, random_state=0).fit(X, ymulti)
    run("ada_multi", adam, lambda m: [("decision_function", m.decision_function(X), None),
                                      ("predict_proba", m.predict_proba(X), None),
                                      ("predict", None, m.predict(X))])
    adar = AdaBoostRegressor(n_estimators=13, random_state=0).fit(X, yreg)
    run("ada_reg", adar, lambda m: [("predict", None, m.predict(X))])

    iso = IsolationForest(n_estimators=9, random_state=0).fit(X)
    run("iso_default", iso, lambda m: [("score_samples", m.score_samples(X), None),
                                       ("decision_function", m.decision_function(X), None),
                                       ("predict", None, m.predict(X))])
    iso2 = IsolationForest(n_estimators=7, max_features=0.6, random_state=0).fit(X)
    run("iso_remap", iso2, lambda m: [("score_samples", m.score_samples(X), None),
                                      ("predict", None, m.predict(X))])
    iso3 = IsolationForest(n_estimators=7, contamination=0.07, random_state=0).fit(X)
    run("iso_contam", iso3, lambda m: [("score_samples", m.score_samples(X), None),
                                       ("decision_function", m.decision_function(X), None),
                                       ("predict", None, m.predict(X))])

    # NaN training + NaN predict rows for DT
    Xnan = X.copy()
    Xnan[7, 3] = np.nan
    Xnan[40, 1] = np.nan
    dtn = DecisionTreeClassifier(max_depth=6, random_state=0).fit(Xnan, ybin)
    rows_nan = [list(r) for r in Xnan]
    d = export_model_dict(dtn)
    ref = ref_outputs(d, rows_nan)
    fcmp("dt_nan proba", ref["predict_proba"], dtn.predict_proba(Xnan))
    dcmp("dt_nan predict", ref["predict"], dtn.predict(Xnan))

    # f32 straddle: thresholds not representable in f32, rows nextafter(th,+-inf)
    dts = None
    ds = None
    nodes = None
    rows_s = []
    discriminating = 0
    for seed in (1, 2, 3, 4, 5):
        dts = DecisionTreeClassifier(max_depth=8, random_state=seed).fit(X, ybin)
        ds = export_model_dict(dts)
        nodes = ds["tree"]
        nn = len(nodes["left"])
        parent = {}
        for idx in range(nn):
            if nodes["left"][idx] != -1:
                parent[nodes["left"][idx]] = idx
                parent[nodes["right"][idx]] = idx

        def build_to(target, base):
            chain = []
            cur = target
            while cur in parent:
                p = parent[cur]
                chain.append((p, nodes["left"][p] == cur))
                cur = p
            chain.reverse()
            r = list(base)
            for (p, go_left) in chain:
                f = nodes["feature"][p]
                th = nodes["threshold"][p]
                r[f] = th - 0.001 if go_left else th + 0.001
            return r

        def reached(r, stop_at):
            node = 0
            while nodes["left"][node] != -1:
                if node == stop_at:
                    return True
                f = nodes["feature"][node]
                x32 = cast32(r[f])
                if x32 <= nodes["threshold"][node]:
                    node = nodes["left"][node]
                else:
                    node = nodes["right"][node]
            return False

        def naive_walk(r):
            node = 0
            while nodes["left"][node] != -1:
                f = nodes["feature"][node]
                if r[f] <= nodes["threshold"][node]:
                    node = nodes["left"][node]
                else:
                    node = nodes["right"][node]
            return node

        base = list(X[3])
        for i in range(nn):
            if nodes["left"][i] == -1:
                continue
            v = nodes["threshold"][i]
            if float(np.float32(v)) == v:
                continue
            fi = nodes["feature"][i]
            for tgt in (v, np.nextafter(v, np.inf), np.nextafter(v, -np.inf)):
                r = build_to(i, base)
                r[fi] = tgt
                if not reached(r, i):
                    continue
                if _walk_leaf(nodes, r) != naive_walk(r):
                    rows_s.append(r)
                    discriminating += 1
                    break
            if discriminating >= 3:
                break
        if discriminating:
            break
    check("straddle found discriminating rows", discriminating >= 1,
          "%d rows" % discriminating)
    if rows_s:
        ref = ref_outputs(ds, rows_s)
        want = dts.predict(np.asarray(rows_s))
        dcmp("straddle cast predict", ref["predict"], want.tolist())
        naive = [ds["classes"][_argmax_first(list(nodes["values"][naive_walk(r)]))] for r in rows_s]
        naive_diff = any(a != b for a, b in zip(naive, want.tolist()))
        check("straddle discriminates naive-f64", naive_diff,
              "naive==sklearn everywhere" if not naive_diff else "naive diverges as designed")
    else:
        check("straddle discriminates naive-f64", False, "no rows")

    print()
    green = all(RESULTS)
    print("PROBE3 %s (%d checks, %d failed)" % ("GREEN" if green else "RED",
                                                len(RESULTS), len(RESULTS) - sum(RESULTS)))
    return 0 if green else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest())