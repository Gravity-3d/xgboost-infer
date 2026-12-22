//! Parity tests: this crate's predictions vs CatBoost 1.2.10-generated fixtures.
//!
//! Fixtures under `tests/parity/fixtures/<case>/` were produced by
//! `tests/parity/gen_fixtures.py` (libcatboost 1.2.10, fixed seeds) and
//! verified against a pure-Python oracle before being committed. Each case has:
//!   - `model.json`:    `model.save_model(path, format="json")` dump (input format)
//!   - `X.csv`:         prediction rows (`nan`/`inf` tokens for non-finite values)
//!   - `expected.csv`:  predictions from libcatboost 1.2.10
//!   - `meta.json`:     objective, shapes, tolerance

use catboost_infer::{Error, Model, Predictor};
use std::fs;
use std::path::{Path, PathBuf};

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

fn read_csv(path: &Path) -> Vec<Vec<f64>> {
    let path_display = path.display();
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path_display}: {e}"));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split(',').map(parse_token).collect())
        .collect()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn parity_vs_libcatboost() {
    let dir = fixture_dir();
    let manifest_text = fs::read_to_string(dir.join("manifest.json")).expect("manifest.json");
    let manifest: serde_json::Value = serde_json::from_str(&manifest_text).expect("manifest parse");
    let cases = manifest.as_array().expect("manifest is a JSON array");

    let mut checked_cases = 0usize;
    let mut checked_rows = 0usize;

    for case in cases {
        let name = case["case"].as_str().expect("case name");
        let objective = case["objective"].as_str().expect("objective");
        let tol = case["tolerance"].as_f64().unwrap_or(1e-6);
        let case_dir = dir.join(name);

        let model = Model::from_file(case_dir.join("model.json"))
            .unwrap_or_else(|e| panic!("case {name}: load model: {e}"));
        assert_eq!(
            model.num_features(),
            case["num_features"].as_u64().expect("num_features") as usize,
            "case {name}: num_features mismatch"
        );
        assert_eq!(
            model.num_classes(),
            case["num_classes"].as_u64().expect("num_classes") as usize,
            "case {name}: num_classes mismatch"
        );
        assert_eq!(
            model.num_trees(),
            case["num_trees"].as_u64().expect("num_trees") as usize,
            "case {name}: num_trees mismatch"
        );
        assert_eq!(
            model.objective(),
            objective,
            "case {name}: objective mismatch"
        );

        let x = read_csv(&case_dir.join("X.csv"));
        let expected = read_csv(&case_dir.join("expected.csv"));
        assert_eq!(x.len(), expected.len(), "case {name}: row count mismatch");
        assert_eq!(
            x.len(),
            case["rows"].as_u64().expect("rows") as usize,
            "case {name}: manifest row count mismatch"
        );

        let predictor = Predictor::new(&model);
        for (i, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                row.len(),
                model.num_features(),
                "case {name} row {i}: width"
            );
            match objective {
                "MultiClass" => {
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
                    assert_eq!(exp.len(), 1, "case {name} row {i}: expected width");
                    let want = exp[0];
                    assert!(
                        close(got, want, tol),
                        "case {name} row {i}: got {got}, want {want}"
                    );
                }
            }
            checked_rows += 1;
        }
        checked_cases += 1;
    }

    // The full fixture matrix must be present and exercised: reg, reg_nan,
    // reg_nan_max, binary, binary_nan, multiclass, deep, shallow, straddle.
    assert!(
        checked_cases >= 9,
        "expected >= 9 fixture cases, ran {checked_cases}"
    );
    assert!(
        checked_rows > 250,
        "expected > 250 fixture rows, ran {checked_rows}"
    );
}

#[test]
fn rejects_wrong_row_length() {
    let dir = fixture_dir();
    let model = Model::from_file(dir.join("reg/model.json")).expect("load");
    let predictor = Predictor::new(&model);
    let short: Vec<f64> = vec![0.0; model.num_features() - 1];
    match predictor.predict_one(&short) {
        Err(Error::InvalidInput(msg)) => {
            assert!(msg.contains("feature"), "unexpected message: {msg}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}
