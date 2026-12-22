# Benchmarks (informational only)

Criterion benchmarks comparing the batch prediction entry point
(`Predictor::predict_batch`) against a naive hand-rolled per-row loop
(`Predictor::predict_one_multi` in a loop) and a single-row call, on the two
largest committed fixture models.

**These numbers are machine-specific, informational only, and not gated in CI.**
There are no performance thresholds anywhere in this repository; the benches
only measure and report. Re-running on different hardware (or a busier machine)
will produce different numbers.

## How to reproduce

```sh
cargo bench
# optionally filter, e.g. only the softprob batch bench:
cargo bench -- predict/softprob_d3/batch_predict
```

Benchmark sources: `benches/predict.rs`. Fixtures are loaded at runtime from
`tests/parity/fixtures/<case>/` with the same CSV parsing as `tests/parity.rs`,
so the benches always measure the exact parity-test corpus. Criterion stores
its analysis state under `target/criterion/` (gitignored); baselines are not
committed.

## Machine (2026-12-22)

- CPU: Intel(R) Core(TM) i7-14700HX — 20 cores, 28 logical processors
  (`Get-CimInstance Win32_Processor`)
- `PROCESSOR_IDENTIFIER`: `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`
- OS: Microsoft Windows 11 Home Single Language — version 10.0.26300, build 26300

## Toolchain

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

- Criterion: `criterion 0.5.1` (from `Cargo.lock`; requested as `criterion = "0.5"` in
  `[dev-dependencies]`)
- Benches are built in the `bench` profile, which inherits the crate's
  `[profile.release]` settings (`lto = true`, `codegen-units = 1`).

## Fixture context

| Case          | Objective          | Trees | Depth | Features | Classes | Rows | Split nodes |
|---------------|--------------------|-------|-------|----------|---------|------|-------------|
| `softprob_d3` | `multi:softprob`   | 27    | 3     | 6        | 3       | 42   | 169         |
| `binary_d4`   | `binary:logistic`  | 8     | 4     | 8        | —       | 44   | 51          |

Per model the group runs three functions:

1. `batch_predict` — `predict_batch(&rows)` over **all** fixture rows (rows as
   `Vec<&[f64]>`); `Throughput::Elements(rows.len())`, so the reported time is
   one whole batch and throughput is rows/second;
2. `naive_row_loop` — identical rows, but a hand-rolled `for` loop calling
   `predict_one_multi(row)` per row and collecting results (per-row API cost);
3. `single_row` — one call on the first fixture row (per-call latency
   including row validation and f32 quantization). It goes through
   `predict_one_multi`, the crate's per-row entry point; `predict_one` is the
   same path plus `out[0]` and is contractually rejected for softprob models.

## Criterion output (actual, 2026-12-22, run on the machine above)

Fresh run (no previous baseline); 100 samples per bench, default warm-up 3 s:

```text
predict/softprob_d3/batch_predict
                        time:   [11.434 µs 11.595 µs 11.768 µs]
                        thrpt:  [3.5690 Melem/s 3.6224 Melem/s 3.6733 Melem/s]

predict/softprob_d3/naive_row_loop
                        time:   [11.511 µs 11.772 µs 12.078 µs]
                        thrpt:  [3.4773 Melem/s 3.5678 Melem/s 3.6487 Melem/s]

predict/softprob_d3/single_row
                        time:   [271.83 ns 279.16 ns 287.63 ns]
                        thrpt:  [3.4767 Melem/s 3.5822 Melem/s 3.6788 Melem/s]

predict/binary_d4/batch_predict
                        time:   [5.9410 µs 6.2621 µs 6.5808 µs]
                        thrpt:  [6.6861 Melem/s 7.0264 Melem/s 7.4061 Melem/s]

predict/binary_d4/naive_row_loop
                        time:   [5.5022 µs 5.7452 µs 6.0046 µs]
                        thrpt:  [7.3277 Melem/s 7.6585 Melem/s 7.9968 Melem/s]

predict/binary_d4/single_row
                        time:   [109.18 ns 113.63 ns 118.66 ns]
                        thrpt:  [8.4271 Melem/s 8.8005 Melem/s 9.1588 Melem/s]
```

An immediate repeat run on the same machine moved every median by less than
~9% (e.g. `binary_d4/batch_predict` −8.7%, `single_row` +6.9%), i.e. typical
laptop noise; treat single-digit-percent differences as meaningless.

## Derived per-row cost (median ÷ rows, not measured directly)

- `softprob_d3` (27 trees, 3 classes): batch ≈ 276 ns/row, naive loop ≈ 280 ns/row,
  single row ≈ 279 ns — throughput ≈ 3.5–3.6 Melem/s.
- `binary_d4` (8 trees): batch ≈ 142 ns/row, naive loop ≈ 131 ns/row,
  single row ≈ 114 ns — throughput ≈ 7.7–8.8 Melem/s.

## Interpretation

Batch and the naive row loop land inside each other's error bars on both
models, which matches the v0.1 implementation: `predict_batch` is a thin loop
over `predict_one_multi` and buys no amortization of row validation or f32
quantization yet — a future batch path that reuses one quantized buffer and
validates widths once could make the gap real. The single-row latency equals
the effective per-row cost inside the batch (279 ns softprob / 114 ns binary),
so at these fixture sizes the per-row API has essentially no overhead compared
to the batch entry point. The softprob model runs at roughly half the binary
model's throughput, consistent with its ~3.3× tree count and the 3-class
softmax accumulation per row.
