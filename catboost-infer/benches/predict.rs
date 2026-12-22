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
criterion_main!(benches);
