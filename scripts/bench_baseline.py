#!/usr/bin/env python3
"""External (Python) inference baseline for BENCHMARKS.md (wave 6, w6-t3).

Loads the SAME committed fixture models the Rust criterion benches use and
times prediction over batch sizes 1/10/100/1000/10000, rows cycled from the
fixture X.csv (same protocol as the Rust `scale` bench groups).

Timed region per library (mirrored in BENCHMARKS.md):

* xgboost  : ``booster.predict(DMatrix)`` only - the DMatrix is built OUTSIDE
  the timed region, so the number measures the xgboost C++ core plus the thin
  Python wrapper call (the output ndarray is allocated inside the call; no
  numpy->DMatrix conversion is timed).
* lightgbm : ``booster.predict(numpy_2d)`` - the full Python API call,
  including the wrapper's input validation/conversion and output ndarray.
* catboost : ``model.predict(numpy_2d)`` - the full Python API call,
  including the wrapper's internal float32 conversion and output ndarray.

Excluded everywhere: interpreter startup, model loading, row cycling / array
construction, DMatrix construction, and the parity check itself.

Protocol: 5 warm-up calls, then >= 30 timed repetitions per (fixture, batch)
point (adaptively more for fast points, targeting ~1 s per point, capped at
500), wall-clock via ``time.perf_counter``, p50 (median) reported.

Parity: predictions on the full fixture are compared against ``expected.csv``
(max abs diff printed). The fixture-generating library versions are the ones
this script requires (xgboost 3.2.0, lightgbm 4.7.0, catboost 1.2.10,
numpy 2.5.5, python 3.13).

NOTE on lightgbm: the committed fixture ``model.txt`` is line-wrapped for
review (long value lists broken across lines), which the LightGBM C API
cannot parse. The baseline therefore prefers the mechanically un-wrapped copy
``scripts/lightgbm_multiclass_model_unwrapped.txt`` (values identical to the
fixture; verified by the parity check below) and falls back to the fixture
file if the copy is absent.

Fixtures are ordered with lightgbm LAST: a malformed model file makes the
LightGBM native code abort the whole interpreter process, so every other
fixture's numbers are flushed and saved before that section runs.
"""

import json
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BATCH_SIZES = (1, 10, 100, 1000, 10000)
WARMUP_CALLS = 5
MIN_REPS = 30
MAX_REPS = 500
TARGET_SECONDS = 1.0
OUT_PATH = os.path.join(ROOT, "scripts", "bench_baseline_results.json")

# (fixture label, fixture dir relative to repo root, library). lightgbm is
# deliberately LAST - see the module docstring.
FIXTURES = (
    ("xgboost softprob_d3", "tests/parity/fixtures/softprob_d3", "xgboost"),
    ("xgboost binary_d4", "tests/parity/fixtures/binary_d4", "xgboost"),
    ("catboost deep", "catboost-infer/tests/parity/fixtures/deep", "catboost"),
    ("lightgbm multiclass", "lightgbm-infer/tests/parity/fixtures/multiclass", "lightgbm"),
)


def load_fixture(rel):
    d = os.path.join(ROOT, rel)
    X = np.loadtxt(os.path.join(d, "X.csv"), delimiter=",", dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    expected = np.loadtxt(os.path.join(d, "expected.csv"), delimiter=",", dtype=np.float64)
    with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    return X, expected, meta


def cycled(X, n):
    return X[np.arange(n) % X.shape[0]]


def as_2d(a):
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def max_abs_diff(pred, expected):
    p = as_2d(pred)
    e = as_2d(expected)
    if p.shape != e.shape:
        return float("inf")
    return float(np.max(np.abs(p - e)))


def time_point(fn):
    for _ in range(WARMUP_CALLS):
        fn()
    t0 = time.perf_counter()
    fn()
    est = time.perf_counter() - t0
    reps = max(MIN_REPS, min(MAX_REPS, int(TARGET_SECONDS / max(est, 1e-7))))
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), reps


def xgboost_candidates(model_path):
    import xgboost as xgb

    bst = xgb.Booster()
    bst.load_model(model_path)

    def make(kind):
        def timer(Xb):
            dmat = xgb.DMatrix(Xb)  # built OUTSIDE the timed region

            if kind == "margin":
                return lambda: bst.predict(dmat, output_margin=True)
            return lambda: bst.predict(dmat)

        return timer

    return {
        "predict (transformed)": make("default"),
        "predict (output_margin)": make("margin"),
    }


def lightgbm_candidates(model_path):
    import lightgbm as lgb

    bst = lgb.Booster(model_file=model_path)

    def make(kind):
        def timer(Xb):
            if kind == "raw":
                return lambda: bst.predict(Xb, raw_score=True)
            return lambda: bst.predict(Xb)

        return timer

    return {
        "predict (transformed)": make("default"),
        "predict (raw_score)": make("raw"),
    }


def lightgbm_model_path():
    """Preferred: the un-wrapped copy in scripts/; fallback: the fixture."""
    unwrapped = os.path.join(ROOT, "scripts", "lightgbm_multiclass_model_unwrapped.txt")
    if os.path.exists(unwrapped):
        return unwrapped, "scripts copy (un-wrapped; fixture is line-wrapped and not C-API loadable)"
    return os.path.join(ROOT, "lightgbm-infer/tests/parity/fixtures/multiclass/model.txt"), "fixture model.txt"


def catboost_candidates(model_path):
    import catboost as cb

    out = {}
    base = cb.CatBoost()
    base.load_model(model_path, format="json")
    out["CatBoost.predict"] = lambda Xb: (lambda: base.predict(Xb))
    try:
        clf = cb.CatBoostClassifier()
        clf.load_model(model_path, format="json")
        out["Classifier.predict (Probability)"] = lambda Xb: (lambda: clf.predict(Xb))
        out["Classifier.predict (RawFormulaVal)"] = lambda Xb: (
            lambda: clf.predict(Xb, prediction_type="RawFormulaVal")
        )
    except Exception:
        pass
    try:
        reg = cb.CatBoostRegressor()
        reg.load_model(model_path, format="json")
        out["Regressor.predict"] = lambda Xb: (lambda: reg.predict(Xb))
    except Exception:
        pass
    return out


def run_fixture(label, rel, lib, versions):
    X, expected, meta = load_fixture(rel)
    model_file = "model.txt" if lib == "lightgbm" else "model.json"
    model_note = ""
    if lib == "lightgbm":
        model_path, model_note = lightgbm_model_path()
    else:
        model_path = os.path.join(ROOT, rel, model_file)

    if lib == "xgboost":
        cands = xgboost_candidates(model_path)
    elif lib == "lightgbm":
        cands = lightgbm_candidates(model_path)
    else:
        cands = catboost_candidates(model_path)

    best_label, best_diff = None, float("inf")
    for cand_label, timer in cands.items():
        try:
            diff = max_abs_diff(timer(X)(), expected)
        except Exception as exc:
            print(f"  candidate {cand_label!r} failed: {exc}", flush=True)
            continue
        if diff < best_diff:
            best_label, best_diff = cand_label, diff

    if best_label is None:
        print(f"## {label}: no candidate produced predictions, skipping", flush=True)
        return None

    timer = cands[best_label]
    status = "OK" if best_diff < 1e-4 else "MISMATCH"
    print(
        f"## {label} [{lib} {versions[lib]}] objective={meta.get('objective', '?')} "
        f"mode={best_label!r} parity={status} max_abs_diff={best_diff:.3e}"
        + (f" model={model_note}" if model_note else ""),
        flush=True,
    )
    entry = {
        "fixture": label,
        "library": lib,
        "version": versions[lib],
        "objective": meta.get("objective"),
        "mode": best_label,
        "parity_max_abs_diff": best_diff,
        "model_note": model_note,
        "points": [],
    }
    for n in BATCH_SIZES:
        Xb = cycled(X, n)
        p50, reps = time_point(timer(Xb))
        entry["points"].append(
            {
                "rows": n,
                "p50_s": p50,
                "p50_us": p50 * 1e6,
                "us_per_row": p50 * 1e6 / n,
                "reps": reps,
            }
        )
        print(f"| {label} | {n} | {p50 * 1e6:.2f} us | {p50 * 1e6 / n:.3f} us/row | {reps} |", flush=True)
    return entry


def main():
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "xgboost": __import__("xgboost").__version__,
        "lightgbm": __import__("lightgbm").__version__,
        "catboost": __import__("catboost").__version__,
    }
    print("versions:", json.dumps(versions), flush=True)

    results = []

    def save():
        with open(OUT_PATH, "w", encoding="utf-8") as fh:
            json.dump({"versions": versions, "results": results}, fh, indent=2)

    for label, rel, lib in FIXTURES:
        try:
            entry = run_fixture(label, rel, lib, versions)
            if entry is not None:
                results.append(entry)
                save()
        except Exception as exc:
            print(f"## {label}: FAILED ({type(exc).__name__}: {exc})", flush=True)

    print(f"wrote {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())