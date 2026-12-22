//! Criterion benchmarks: batch prediction vs a naive per-row loop on the two
//! largest committed fixture models.
//!
//! Fixtures are loaded at runtime from `tests/parity/fixtures/<case>/` with the
//! same CSV-parsing approach as `tests/parity.rs` (including `nan`/`inf`
//! tokens), so this file stays self-contained and never drifts from the parity
//! corpus.
//!
//! Cases:
//!
//! * `deep` - `RMSE`, 20 oblivious trees, depth 6, 3 features, 30 rows.
//! * `multiclass` - `MultiClass`, 15 trees, 3 classes, 3 features, 40 rows.
//!
//! Three functions run per model:
//!
//! 1. `batch_predict` - [`Predictor::predict_batch`] over all fixture rows;
//! 2. `naive_row_loop` - an explicit loop calling
//!    [`Predictor::predict_one_multi`] per row (the per-row API cost);
//! 3. `single_row` - one row through the per-row entry point (call latency
//!    including row validation and tree evaluation).
//!
//! These numbers are machine-specific and informational only; nothing in CI
//! gates on them (there are no thresholds asserted here).

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Duration;

use catboost_infer::{Model, Predictor};
use criterion::{criterion_group, criterion_main, Criterion, Throughput};

const CASES: [&str; 2] = ["deep", "multiclass"];

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures")
}

fn parse_token(raw: &str) -> f64 {
    let token = raw.trim();
    if let Ok(value) = token.parse::<f64>() {
        return value;
    }
    match token.to_ascii_lowercase().as_str() {
        "nan" => f64::NAN,
        "inf" | "+inf" | "infinity" | "+infinity" => f64::INFINITY,
        "-inf" | "-infinity" => f64::NEG_INFINITY,
        _ => panic!("parse {token:?}"),
    }
}

/// Minimal CSV reader: comma-separated lines of f64 values, mirroring
/// `tests/parity.rs`.
fn read_csv(path: &Path) -> Vec<Vec<f64>> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(parse_token).collect())
        .collect()
}

fn bench_case(c: &mut Criterion, case: &str) {
    let dir = fixture_dir().join(case);
    let model = Model::from_file(dir.join("model.json"))
        .unwrap_or_else(|e| panic!("case {case}: load model: {e}"));
    let rows = read_csv(&dir.join("X.csv"));
    assert!(!rows.is_empty(), "case {case}: no fixture rows");
    let row_refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let first_row: &[f64] = rows[0].as_slice();
    let predictor = Predictor::new(&model);

    let mut group = c.benchmark_group("catboost_predict");
    group.throughput(Throughput::Elements(rows.len() as u64));

    // 1. Batch entry point over the whole fixture.
    group.bench_function(format!("{case}/batch_predict"), |b| {
        b.iter(|| {
            let out = predictor
                .predict_batch(black_box(&row_refs))
                .expect("batch predict");
            black_box(out)
        })
    });

    // 2. Identical rows, but a hand-rolled per-row loop.
    group.bench_function(format!("{case}/naive_row_loop"), |b| {
        b.iter(|| {
            let mut out: Vec<Vec<f64>> = Vec::with_capacity(row_refs.len());
            for row in &row_refs {
                out.push(
                    predictor
                        .predict_one_multi(black_box(row))
                        .expect("per-row predict"),
                );
            }
            black_box(out)
        })
    });

    // 3. Single-row call latency (validation + tree evaluation).
    group.throughput(Throughput::Elements(1));
    group.measurement_time(Duration::from_secs(3));
    group.bench_function(format!("{case}/single_row"), |b| {
        b.iter(|| {
            let out = predictor
                .predict_one_multi(black_box(first_row))
                .expect("single-row predict");
            black_box(out)
        })
    });

    group.finish();
}

fn bench_predict(c: &mut Criterion) {
    for case in CASES {
        bench_case(c, case);
    }
}

criterion_group!(benches, bench_predict);

// ---------------------------------------------------------------------------
// Batch-scaling benches (additive): `predict_batch_into` with a flat
// caller-provided buffer on the largest fixture (`deep`, 20 oblivious trees
// at depth 6), with fixture rows cycled to 1/10/100/1000/10000 rows so tree
// paths keep varying. A twin group runs the same sizes when the crate is
// built with `--features parallel` (rayon); with default features it is a
// no-op so the default session only measures sequential code. The scaling
// groups use a shorter warm-up/measurement (1 s / 2 s) than the benches above
// so the 5 sizes x 2 groups stay affordable.
// ---------------------------------------------------------------------------

const SCALE_ROWS: [usize; 5] = [1, 10, 100, 1000, 10000];

fn cycled_rows(fixture: &[Vec<f64>], n: usize) -> Vec<&[f64]> {
    (0..n)
        .map(|i| fixture[i % fixture.len()].as_slice())
        .collect()
}

fn bench_scale_group(c: &mut Criterion, group_id: &str, case: &str) {
    let dir = fixture_dir().join(case);
    let model = Model::from_file(dir.join("model.json"))
        .unwrap_or_else(|e| panic!("case {case}: load model: {e}"));
    let fixture = read_csv(&dir.join("X.csv"));
    assert!(!fixture.is_empty(), "case {case}: no fixture rows");
    let predictor = Predictor::new(&model);
    // One output value per row for `RMSE`, the class count for `MultiClass`
    // (mirrors `predict_batch`).
    let output_len = model.num_classes().max(1);

    let mut group = c.benchmark_group(group_id);
    for &n in &SCALE_ROWS {
        let rows = cycled_rows(&fixture, n);
        let mut out = vec![0.0; n * output_len];
        group.throughput(Throughput::Elements(n as u64));
        group.bench_function(format!("rows_{n}"), |b| {
            b.iter(|| {
                let written = predictor
                    .predict_batch_into(black_box(&rows), black_box(out.as_mut_slice()))
                    .expect("flat batch predict");
                black_box(written)
            })
        });
    }
    group.finish();
}

fn bench_scale(c: &mut Criterion) {
    bench_scale_group(c, "catboost_scale", "deep");
}

/// Twin of [`bench_scale`] for the `parallel` (rayon) build; measured in the
/// separate `cargo bench --features parallel` session.
#[cfg(feature = "parallel")]
fn bench_scale_par(c: &mut Criterion) {
    bench_scale_group(c, "catboost_scale_par", "deep");
}

#[cfg(not(feature = "parallel"))]
fn bench_scale_par(_c: &mut Criterion) {}

criterion_group! {
    name = scale_benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = bench_scale, bench_scale_par
}
criterion_main!(benches, scale_benches);
