//! Criterion benchmarks: batch prediction vs a naive per-row loop on the
//! committed parity fixture models.
//!
//! Fixtures are loaded at runtime from `tests/parity/fixtures/<case>/` with
//! the same CSV-parsing approach as `tests/parity.rs` (including `nan`/`inf`
//! tokens), so this file stays self-contained and never drifts from the parity
//! corpus. When the fixtures have not landed yet, the bench prints a notice
//! and exits cleanly.
//!
//! For each non-error manifest case three functions run:
//!
//! 1. `batch_into`       - [`Predictor::predict_batch_into`] over all rows
//!    (median scalar output per row, zero-alloc flat buffer);
//! 2. `naive_row_loop`   - an explicit loop calling [`Predictor::predict_one`]
//!    per row;
//! 3. `single_row`       - one row through the per-row entry point (call
//!    latency including row validation and tree evaluation).
//!
//! These numbers are machine-specific and informational only; nothing in CI
//! gates on them.

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use sklearn_infer::{Model, Predictor};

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
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split(',').map(parse_token).collect())
        .collect()
}

fn bench_case(c: &mut Criterion, case: &serde_json::Value, dir: &Path) {
    let name = case["case"].as_str().expect("case name");
    let case_dir = dir.join(name);
    let model = match Model::from_file(case_dir.join("model.json")) {
        Ok(model) => model,
        Err(e) => {
            eprintln!("bench: skip case {name}: {e}");
            return;
        }
    };
    let rows = read_csv(&case_dir.join("X.csv"));
    if rows.is_empty() {
        eprintln!("bench: skip case {name}: no rows");
        return;
    }
    let row_refs: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    let first_row: &[f64] = rows[0].as_slice();
    let predictor = Predictor::new(&model);
    let mut flat = vec![0.0f64; rows.len()];

    let mut group = c.benchmark_group(format!("sklearn_infer/{name}"));
    group.throughput(Throughput::Elements(rows.len() as u64));

    // 1. Flat-buffer batch entry point over the whole fixture.
    group.bench_function("batch_into", |b| {
        b.iter(|| {
            let written = predictor
                .predict_batch_into(black_box(&row_refs), black_box(&mut flat))
                .expect("predict_batch_into");
            black_box(written);
        });
    });

    // 2. Naive per-row loop (validation + evaluation per row).
    group.bench_function("naive_row_loop", |b| {
        b.iter(|| {
            for row in &row_refs {
                black_box(predictor.predict_one(black_box(row)).expect("predict_one"));
            }
        });
    });

    // 3. Single-row latency.
    group.bench_function("single_row", |b| {
        b.iter(|| {
            black_box(
                predictor
                    .predict_one(black_box(first_row))
                    .expect("predict_one"),
            );
        });
    });

    group.finish();
}

fn benches(c: &mut Criterion) {
    let dir = fixture_dir();
    let manifest_path = dir.join("manifest.json");
    if !manifest_path.exists() {
        eprintln!(
            "skipping sklearn-infer benchmarks: {} does not exist yet (fixtures land later)",
            manifest_path.display()
        );
        return;
    }
    let text = fs::read_to_string(&manifest_path).expect("read manifest");
    let manifest: serde_json::Value = serde_json::from_str(&text).expect("manifest parse");
    let cases = manifest.as_array().expect("manifest is a JSON array");
    for case in cases {
        let is_error = matches!(case.get("expect_error"), Some(value) if !value.is_null());
        if is_error {
            continue;
        }
        bench_case(c, case, &dir);
    }
}

criterion_group! {
    name = benches_group;
    config = Criterion::default().measurement_time(Duration::from_secs(2));
    targets = benches
}
criterion_main!(benches_group);
