//! Parity tests: this crate's predictions vs Python XGBoost-generated fixtures.
//!
//! Fixtures under `tests/parity/fixtures/<case>/` were produced by
//! `tests/parity/gen_fixtures.py` (XGBoost 3.2.0, fixed seeds). Each case has:
//!   - `model.json`:  `booster.save_model` JSON dump (the crate input format)
//!   - `X.csv`:       prediction rows (`nan` tokens for missing values)
//!   - `expected.csv` predictions from the model reloaded from that JSON
//!   - `meta.json`:   objective, shapes, tolerance
//!
//! The python generator also re-implements the prediction pipeline in pure
//! python ("hand oracle") and verifies every row against libxgboost before
//! the fixture is committed, so the contract pinned here is double-checked.

use std::fs;
use std::path::{Path, PathBuf};
use xgboost_infer::{Error, Model, Predictor};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures")
}

fn read_csv(path: &Path) -> Vec<Vec<f64>> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split(',')
                .map(|v| {
                    v.parse::<f64>()
                        .unwrap_or_else(|e| panic!("parse {v:?}: {e}"))
                })
                .collect()
        })
        .collect()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn parity_vs_python_xgboost() {
    let dir = fixture_dir();
    let manifest_text = fs::read_to_string(dir.join("manifest.json")).expect("manifest.json");
    let manifest: serde_json::Value = serde_json::from_str(&manifest_text).expect("manifest parse");
    let cases = manifest.as_array().expect("manifest is a JSON array");

    let mut checked_cases = 0usize;
    let mut checked_rows = 0usize;

    for case in cases {
        let name = case["case"].as_str().unwrap();
        let objective = case["objective"].as_str().unwrap();
        let tol = case["tolerance"].as_f64().unwrap_or(1e-6);
        let case_dir = dir.join(name);

        let model = Model::from_file(case_dir.join("model.json"))
            .unwrap_or_else(|e| panic!("case {name}: load model: {e}"));
        assert_eq!(
            model.num_features(),
            case["num_features"].as_u64().unwrap() as usize,
            "case {name}: num_features mismatch"
        );
        assert_eq!(
            model.num_classes(),
            case["num_classes"].as_u64().unwrap() as usize,
            "case {name}: num_classes mismatch"
        );
        assert_eq!(
            model.objective(),
            objective,
            "case {name}: objective mismatch"
        );

        let x = read_csv(&case_dir.join("X.csv"));
        let expected = read_csv(&case_dir.join("expected.csv"));
        assert_eq!(x.len(), expected.len(), "case {name}: row count mismatch");
        assert_eq!(x.len(), case["rows"].as_u64().unwrap() as usize);

        let predictor = Predictor::new(&model);
        for (i, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                row.len(),
                model.num_features(),
                "case {name} row {i}: width"
            );
            match objective {
                "multi:softprob" => {
                    let out = predictor
                        .predict_one_multi(row)
                        .unwrap_or_else(|e| panic!("case {name} row {i}: {e}"));
                    assert_eq!(out.len(), exp.len(), "case {name} row {i}: output width");
                    for (j, (got, want)) in out.iter().zip(exp.iter()).enumerate() {
                        assert!(
                            close(*got, *want, tol),
                            "case {name} row {i} class {j}: got {got}, want {want}"
                        );
                    }
                }
                _ => {
                    let got = predictor
                        .predict_one(row)
                        .unwrap_or_else(|e| panic!("case {name} row {i}: {e}"));
                    assert!(
                        close(got, exp[0], tol),
                        "case {name} row {i}: got {got}, want {}",
                        exp[0]
                    );
                }
            }
            checked_rows += 1;
        }
        checked_cases += 1;
    }

    // All 7 fixture cases must be present and exercised.
    // The full fixture matrix must be present and exercised: 8 cases from
    // XGBoost 3.2.0 (incl. named features) + 3 from 1.7.6 + 2 from 2.1.4.
    assert!(
        checked_cases >= 13,
        "expected >= 13 fixture cases, ran {checked_cases}"
    );
    assert!(
        checked_rows > 450,
        "expected > 450 fixture rows, ran {checked_rows}"
    );
}

#[test]
fn rejects_wrong_row_length() {
    let dir = fixture_dir();
    let model = Model::from_file(dir.join("reg_d3/model.json")).expect("load");
    let predictor = Predictor::new(&model);
    let short: Vec<f64> = vec![0.0; model.num_features() - 1];
    match predictor.predict_one(&short) {
        Err(Error::InvalidInput(msg)) => {
            assert!(msg.contains("feature"), "unexpected message: {msg}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}
