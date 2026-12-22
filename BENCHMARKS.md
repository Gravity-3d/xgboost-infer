# Benchmarks (informational only)

Criterion benchmarks for all three crates (`xgboost-infer`, `lightgbm-infer`,
`catboost-infer`), plus external baselines: a Python-side baseline using the
official libraries (the exact versions that generated the parity fixtures) and
a raw C-API FFI baseline (`bench-ffi/`, standalone, not a workspace member).

What is measured:

1. **Per-model benches** (existing) - `predict_batch` vs a naive hand-rolled
   per-row loop vs a single-row call, on the two largest committed fixture
   models per crate.
2. **Batch-scaling benches** (additive, `scale` groups) - `predict_batch_into`
   with a flat caller-provided buffer over 1/10/100/1000/10000 rows cycled from
   the fixture, sequential build, plus a `parallel`-feature twin (`scale_par`)
   measured in a separate `--features parallel` session.
3. **External baselines** - the same fixture models and batch sizes timed
   through (a) the official Python APIs and (b) the native C APIs directly.

**These numbers are machine-specific, informational only, and not gated in CI.**
There are no performance thresholds anywhere in this repository; the benches
only measure and report.

## How to reproduce

```sh
# per-model + sequential scaling benches (all three crates)
cargo bench --workspace
# parallel-feature scaling twins (same command, feature on; note that in this
# build the base `scale` groups also run the parallel code path)
cargo bench --workspace --features parallel
# external Python baseline (needs the fixture-generating versions, see below)
py scripts/bench_baseline.py
# FFI baseline (standalone crate, own lockfile; lib_lightgbm.dll must be on
# PATH for the LightGBM bench)
cd bench-ffi && cargo bench
```

Benchmark sources: `benches/predict.rs` (root), `lightgbm-infer/benches/predict.rs`,
`catboost-infer/benches/predict.rs`, `scripts/bench_baseline.py`,
`bench-ffi/benches/ffi_lgbm.rs`, `bench-ffi/benches/ffi_xgb.rs`. Fixtures are
loaded at runtime from `tests/parity/fixtures/<case>/`. Criterion state lives
under `target/criterion/` (gitignored); baselines are not committed.

## Machine and toolchain (measured 2026-12-22)

- CPU: Intel(R) Core(TM) i7-14700HX - 20 cores, 28 logical processors
- RAM: 31.8 GB; OS: Microsoft Windows NT 10.0.26300.0 (Windows 11)

```text
$ rustc -vV
rustc 1.91.0 (f8297e351 2025-10-28)
binary: rustc
commit-hash: f8297e351a40c1439a467bbbb6879088047f50b3
commit-date: 2025-10-28
host: x86_64-pc-windows-msvc
release: 1.91.0
LLVM version: 21.1.2
```

- Criterion: `criterion 0.5.1` (from `Cargo.lock`; requested as `criterion = "0.5"`).
- Benches build in the `bench` profile, inheriting `[profile.release]`
  (`lto = true`, `codegen-units = 1`).
- Python side: Python 3.13.0, numpy 2.5.5, xgboost 3.2.0, lightgbm 4.7.0,
  catboost 1.2.10 - exactly the versions that generated the parity fixtures.

**All numbers below come from one back-to-back session on 2026-12-22**, run in
this order: `cargo bench --workspace` (default) -> `cargo bench --workspace
--features parallel` -> `py scripts/bench_baseline.py` -> `cd bench-ffi &&
cargo bench`. See the caveats section for machine-load variance.

## Methodology

### Criterion (Rust benches)

- Existing per-model benches keep criterion defaults (3 s warm-up, 100
  samples); the reported time is criterion's central (median) estimate for
  **one whole batch call**; `Throughput::Elements(rows)` gives rows/s.
- Scaling groups use `warm_up_time(1 s)` / `measurement_time(2 s)` to keep the
  5 sizes x 2 groups affordable. Rows are **cycled** from the fixture
  (`row[i % rows.len()]`) so tree paths keep varying with batch size; the
  output is a flat caller-provided buffer (`predict_batch_into`), allocated
  outside the timed region.
- The `*_scale_par` groups are compiled only with `--features parallel`
  (rayon); with default features they are no-ops. Note that in a
  parallel-features build the base `scale` groups also execute the parallel
  code path - so sequential-vs-parallel comparisons below pair the
  **default-session `scale`** numbers with the **parallel-session
  `*_scale_par`** numbers.

### Python baseline (`scripts/bench_baseline.py`)

Protocol: 5 warm-up calls, then >= 30 timed repetitions per (fixture, batch)
point (adaptively more for fast points, targeting ~1 s per point, capped at
500), wall-clock via `time.perf_counter`, p50 (median) reported. Excluded
everywhere: interpreter startup, model loading, row cycling / array
construction, DMatrix construction, and the parity check. Per library, the
timed region is:

- **xgboost**: `booster.predict(DMatrix)` only - the DMatrix is built OUTSIDE
  the timed region, so this measures the xgboost C++ core plus the thin Python
  wrapper call (the output ndarray is allocated inside the call; no
  numpy->DMatrix conversion is timed).
- **lightgbm**: `booster.predict(numpy_2d)` - the full Python API call,
  including the wrapper's input validation/conversion and output ndarray.
- **catboost**: `model.predict(numpy_2d)` - the full Python API call,
  including internal float32 conversion and the output ndarray.

Parity: predictions on the full fixture are checked against `expected.csv`
before timing. All four fixtures matched exactly (max abs diff 0.0 for
xgboost/lightgbm; 4.4e-16 for catboost - f64 print rounding).

Two fixture quirks this baseline works around (documented, values unchanged):

- The committed LightGBM fixture `model.txt` is **line-wrapped** (long value
  lists broken across lines), which the LightGBM C API cannot parse ("Model
  format error, expect a tree here") and which aborts the interpreter. The
  baseline (and the FFI bench) use a mechanically un-wrapped copy at
  `scripts/lightgbm_multiclass_model_unwrapped.txt`; the parity check against
  `expected.csv` passes with max abs diff 0.0, proving the copy is equivalent.
- CatBoost saves the fixture as **JSON**, and `load_model` needs
  `format="json"` (the default binary-model descriptor fails with "Incorrect
  model file descriptor").

### FFI baseline (`bench-ffi/`)

A standalone crate (excluded from the workspace and from the published
package; own lockfile; std-only, no third-party crates) with two
`harness = false` benches using the same timing protocol as the Python script
(5 warm-ups, then >= 30 reps targeting ~1 s, capped 500; p50; `Instant`).

- **LightGBM** (`ffi_lgbm`): links the import library shipped in the Python
  wheel (`site-packages\lightgbm\lib\lib_lightgbm.lib`) via a `build.rs`
  `cargo:rustc-link-search`; `lib_lightgbm.dll` (shipped at
  `site-packages\lightgbm\bin`) must be on PATH at process start. Timed
  region: `LGBM_BoosterPredictForMat` only - model load, the row-major f64
  input matrix and the output buffer are prepared outside the timed region.
  Dtype is float64, matching what the Python wrapper passes for float64 numpy
  input.
- **XGBoost** (`ffi_xgb`): the wheel ships only `xgboost\lib\xgboost.dll`
  (143 MB, no `.lib` import library). Instead of generating an import lib with
  MSVC tooling, the bench resolves the C API at runtime with
  `LoadLibraryA`/`GetProcAddress` (kernel32 only). Timed region:
  `XGBoosterPredict` only - booster load and `XGDMatrixCreateFromMat` (f32
  data, the DMatrix internal precision) happen outside the timed region, and
  the output pointer is returned into a caller variable (no per-call
  allocation on our side).
- **CatBoost**: **cut** - the Python wheel ships no linkable library at all
  (no `.dll`/`.lib` under `site-packages/catboost`), and the JSON fixture is
  not a loadable format for the C API. Pre-authorized cut; the Python baseline
  covers CatBoost.

All FFI parity checks against `expected.csv` passed with max abs diff 0.0.

## Fixture context

| Case                  | Objective          | Trees            | Depth | Features | Classes | Rows | Split nodes |
|-----------------------|--------------------|------------------|-------|----------|---------|------|-------------|
| `softprob_d3` (xgb)   | `multi:softprob`   | 27               | 3     | 6        | 3       | 42   | 169         |
| `binary_d4` (xgb)     | `binary:logistic`  | 8                | 4     | 8        | -       | 44   | 51          |
| `multiclass` (lgbm)   | `multiclass`       | 15               | -     | 5        | 3       | 40   | -           |
| `categorical` (lgbm)  | `binary` + cat.    | 4                | -     | 3        | -       | 34   | -           |
| `deep` (catboost)     | `RMSE`             | 20 (oblivious)   | 6     | 3        | 1       | 30   | -           |
| `multiclass` (catboost)| `MultiClass`      | 15               | -     | 3        | 3       | 40   | -           |

Scaling groups run on the largest fixture per crate: `softprob_d3` (xgb),
`multiclass` (lgbm), `deep` (catboost).

## Results

Times are p50 per batch call. "per row" = time / rows. Rust numbers are
criterion medians from the sessions above; external numbers are the Python /
FFI p50s from the same session.

### (a) Single row (per-call latency)

| Crate / fixture            | Rust `single_row` | Rust naive loop, per row | Python API, 1 row | C-API FFI, 1 row |
|----------------------------|-------------------|--------------------------|-------------------|------------------|
| xgboost-infer `softprob_d3`| 0.935 us          | 1.006 us (42.27/42)      | 347.9 us          | 61.7 us          |
| xgboost-infer `binary_d4`  | 0.416 us          | 0.430 us (18.92/44)      | 332.1 us          | 91.6 us          |
| lightgbm-infer `multiclass`| 0.609 us          | 0.673 us (26.91/40)      | 217.6 us          | 112.4 us         |
| catboost-infer `deep`      | 0.591 us          | 0.588 us (17.65/30)      | 1586.5 us         | cut              |

Reading: for **per-call latency** this crate family wins by 2-3 orders of
magnitude over every external path - the C libraries have a 60 us (xgboost
C API) to 1.6 ms (catboost Python) per-call floor regardless of row count,
while the Rust per-row APIs sit at 0.4-1.0 us.

### (b) Batch scaling, sequential vs `parallel` feature

`predict_batch_into`, flat caller buffer, rows cycled from the fixture
(p50 per batch, us):

| rows  | xgb `softprob_d3` seq | xgb par | lgbm `multiclass` seq | lgbm par | catboost `deep` seq | catboost par |
|-------|-----------------------|---------|-----------------------|----------|---------------------|--------------|
| 1     | 0.79                  | 0.83    | 0.48                  | 0.49     | 0.46                | 0.50         |
| 10    | 8.11                  | 149.2   | 5.01                  | 150.2    | 4.51                | 174.7        |
| 100   | 82.2                  | 259.5   | 52.9                  | 259.1    | 45.2                | 300.0        |
| 1000  | 824.4                 | 542.2   | 542.7                 | 504.3    | 455.3               | 548.5        |
| 10000 | 8283.5                | 1818.9  | 5327.2                | 1438.8   | 4511.5              | 1461.0       |

(sequential = default-session `scale`; parallel = parallel-session
`*_scale_par`. In the parallel session the base `scale` groups also run the
parallel code and agree with `scale_par` within ~15% - e.g. xgb 10000 rows:
1600.1 vs 1818.9 us - which is itself a measure of parallel run-to-run
variance.)

Reading:

- Sequential per-row cost is essentially flat in batch size (xgb ~0.79-0.83
  us/row, lgbm ~0.48-0.53 us/row, catboost ~0.45-0.46 us/row) - no per-batch
  amortization is left on the table.
- The `parallel` feature has a **rayon wake-up floor of roughly 150-300 us**
  per call on this machine: at 1 row it changes nothing (the pool is not
  engaged), at 10 rows it is ~18-39x SLOWER than sequential, at 100 rows
  ~3.2-6.6x slower, it breaks even around 1000 rows (xgb ~1.5x faster, lgbm
  ~1.1x faster, catboost still ~0.8x i.e. slower), and at 10000 rows it
  delivers ~4.6x (xgb), ~3.7x (lgbm) and ~3.1x (catboost) speedups
  (~1.4-1.8 ms per 10k rows).
- Consistent with the above, in the parallel-features build the small
  existing fixtures got much slower: e.g. `predict/softprob_d3/batch_predict`
  40.2 us (sequential) -> 294.7 us (parallel build), because a 42-row batch
  cannot pay for the parallel scheduling. `naive_row_loop` and `single_row`
  are not parallelized and did not move.

### (c) External baselines at matching batch sizes

xgboost, `softprob_d3` (p50 per batch, us):

| rows  | xgboost-infer (seq) | xgboost Python API | xgboost C API (FFI) |
|-------|---------------------|--------------------|---------------------|
| 1     | 0.79                | 347.9              | 61.7                |
| 10    | 8.11                | 326.0              | 87.4                |
| 100   | 82.2                | 342.4              | 92.1                |
| 1000  | 824.4               | 372.0              | 109.2               |
| 10000 | 8283.5              | 621.2              | 345.1               |

lightgbm, `multiclass` (p50 per batch, us):

| rows  | lightgbm-infer (seq) | lightgbm Python API | LightGBM C API (FFI) |
|-------|----------------------|---------------------|----------------------|
| 1     | 0.48                 | 217.6               | 112.4                |
| 10    | 5.01                 | 221.6               | 124.9                |
| 100   | 52.9                 | 242.3               | 141.2                |
| 1000  | 542.7                | 413.2               | 300.6                |
| 10000 | 5327.2               | 2100.9              | 2140.0               |

catboost, `deep` (p50 per batch, us; FFI cut):

| rows  | catboost-infer (seq) | catboost Python API |
|-------|----------------------|---------------------|
| 1     | 0.46                 | 1586.5              |
| 10    | 4.51                 | 2440.1              |
| 100   | 45.2                 | 2472.6              |
| 1000  | 455.3                | 2563.0              |
| 10000 | 4511.5               | 4045.9              |

For `binary_d4` there is no scaling group; the Rust reference is
`predict/binary_d4/batch_predict_into` = 12.84 us for the 44-row fixture
(~0.29 us/row), against Python 332-384 us and C-API FFI 80-139 us per call.

Reading:

- The Python-API numbers are dominated by per-call overhead floors
  (xgboost ~0.33 ms - the DMatrix path is excluded, so this is
  predict-call/wrapper overhead - lightgbm ~0.22 ms, catboost ~1.6-2.5 ms).
  At small batches the Rust crates beat every external path by 2-4 orders of
  magnitude per call; the crossover sits between 100 and 1000 rows for
  xgboost/lightgbm Python (~500-600 rows) and only around ~8000 rows for
  catboost Python.
- At 10000 rows the native C++ cores are per-row faster than this crate
  family's sequential paths: xgboost C++ ~35 ns/row vs ~830 ns/row here;
  LightGBM ~0.21 us/row vs ~0.53 us/row here; catboost Python ~0.40 us/row vs
  ~0.45 us/row here. The `parallel` feature closes part of that gap
  (~0.14-0.18 us/row at 10000 rows) but not all of it. The Python xgboost
  floor also shows up directly: Python 621 us vs C-API 345 us at 10000 rows =
  ~0.28 ms of wrapper overhead on top of the same core.
- CatBoost's Python core only overtakes the Rust sequential path at 10000
  rows (4.05 ms vs 4.51 ms); up to 1000 rows its per-call floor keeps it
  5-3400x slower per call.

## Honest notes and caveats

- **Machine-load variance**: this laptop''s measured throughput drifts up to
  ~4x across days depending on background load. Every number above was
  captured in ONE back-to-back session (~20 minutes) on 2026-12-22, so
  cross-table comparisons are fair; do not compare them against numbers from
  other days. Within the session, repeated parallel measurements differed by
  up to ~15%.
- **LightGBM categorical small-model regression**: the wave-6 packed-node hot
  path traded ~8-10% per-row throughput on the tiny `categorical` fixture
  (4 trees, 34 rows) - disclosed in wave 6. This session shows that fixture at
  13.4 us `batch_predict` / 0.387 us `single_row` (~395 ns/row in batch).
- **CatBoost SIMD deferral**: the catboost decoder evaluates oblivious trees
  one node level at a time without SIMD batching of rows; batching multiple
  rows per level with SSE/AVX is a known, deferred optimization.
- **No CI thresholds anywhere**: nothing in CI gates on these numbers; they
  exist to document direction and magnitude of changes.
- **Fixture quirks**: the line-wrapped LightGBM fixture and the CatBoost
  JSON-only loadable path are described under Methodology; both were verified
  prediction-identical (parity 0.0) before any timing was trusted.