//! Named-feature prediction API tests (wave 4).
//!
//! The binary_named_features fixture was trained with feature names
//! ["age", "income", "score", "tenure", "balance"]; its X.csv rows and
//! expected.csv outputs pin the positional contract. These tests pin the
//! name-keyed surface on top of the same engine.

use std::fs;
use std::path::{Path, PathBuf};
use xgboost_infer::{Error, Model, Predictor};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/parity/fixtures")
}

fn read_csv(path: &Path) -> Vec<Vec<f64>> {
    let text = fs::read_to_string(path).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|v| v.parse::<f64>().unwrap()).collect())
        .collect()
}

const NAMES: [&str; 5] = ["age", "income", "score", "tenure", "balance"];

fn names_eq(got: &[String], want: &[&str]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| g == w)
}

fn named_case_dir() -> PathBuf {
    fixture_dir().join("binary_named_features")
}

#[test]
fn named_predictions_match_expected_csv() {
    let model = Model::from_file(named_case_dir().join("model.json")).unwrap();
    assert!(
        names_eq(model.feature_names(), &NAMES),
        "got {:?}",
        model.feature_names()
    );
    let x = read_csv(&named_case_dir().join("X.csv"));
    let expected = read_csv(&named_case_dir().join("expected.csv"));
    let predictor = Predictor::new(&model);
    assert_eq!(x.len(), expected.len());
    for (i, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
        let pairs: Vec<(&str, f64)> = NAMES
            .iter()
            .zip(row.iter())
            .map(|(n, v)| (*n, *v))
            .collect();
        let got = predictor.predict_one_named(&pairs).unwrap();
        assert!(
            (got - exp[0]).abs() <= 1e-6,
            "row {i}: named got {got}, want {}",
            exp[0]
        );
    }
}

#[test]
fn named_feature_order_does_not_matter() {
    let model = Model::from_file(named_case_dir().join("model.json")).unwrap();
    let x = read_csv(&named_case_dir().join("X.csv"));
    let expected = read_csv(&named_case_dir().join("expected.csv"));
    let predictor = Predictor::new(&model);
    for (i, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
        let mut pairs: Vec<(&str, f64)> = NAMES
            .iter()
            .zip(row.iter())
            .map(|(n, v)| (*n, *v))
            .collect();
        pairs.reverse();
        let a = predictor.predict_one_named(&pairs).unwrap();
        pairs.rotate_left(2);
        let b = predictor.predict_one_named(&pairs).unwrap();
        assert!(
            (a - exp[0]).abs() <= 1e-6 && (b - exp[0]).abs() <= 1e-6,
            "row {i}: order matters? a={a} b={b} want {}",
            exp[0]
        );
    }
}

#[test]
fn unknown_or_duplicate_feature_names_rejected() {
    let model = Model::from_file(named_case_dir().join("model.json")).unwrap();
    let predictor = Predictor::new(&model);
    let base: Vec<(&str, f64)> = NAMES.iter().map(|n| (*n, 0.5)).collect();
    let mut with_unknown = base.clone();
    with_unknown.push(("bogus", 1.0));
    match predictor.predict_one_named(&with_unknown) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("unknown"), "{msg}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    let mut dup = base.clone();
    dup.push(("age", 1.0));
    match predictor.predict_one_named(&dup) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("duplicate"), "{msg}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn absent_feature_behaves_as_nan() {
    let model = Model::from_file(named_case_dir().join("model.json")).unwrap();
    let predictor = Predictor::new(&model);
    let row: Vec<f64> = vec![0.31, -1.2, 0.7, 2.2, -0.4];
    // Drop "score" (index 2) from the named input; the engine must treat it
    // exactly like an explicit NaN at that position.
    let mut row_nan = row.clone();
    row_nan[2] = f64::NAN;
    let want = predictor.predict_one(&row_nan).unwrap();
    let pairs: Vec<(&str, f64)> = NAMES
        .iter()
        .zip(row.iter())
        .filter(|(n, _)| **n != "score")
        .map(|(n, v)| (*n, *v))
        .collect();
    assert_eq!(pairs.len(), 4);
    let got = predictor.predict_one_named(&pairs).unwrap();
    assert!(
        (got - want).abs() <= 1e-12,
        "absent-as-NaN mismatch: got {got}, want {want}"
    );
}

#[test]
fn unnamed_model_rejects_named_prediction() {
    let model = Model::from_file(fixture_dir().join("reg_d3/model.json")).unwrap();
    assert!(model.feature_names().is_empty());
    let predictor = Predictor::new(&model);
    let pairs: Vec<(&str, f64)> = vec![("f0", 0.5)];
    match predictor.predict_one_named(&pairs) {
        Err(Error::InvalidInput(msg)) => {
            assert!(msg.contains("feature names"), "{msg}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn named_multiclass_predictions_match_expected() {
    // softprob_d3 has no names of its own; inject names into the dump text
    // and pin the multi-output named surface against the committed rows.
    let dir = fixture_dir().join("softprob_d3");
    let text = fs::read_to_string(dir.join("model.json")).unwrap();
    assert!(
        text.contains("\"feature_names\":[]"),
        "fixture shape changed"
    );
    let names = ["f0", "f1", "f2", "f3", "f4", "f5"];
    let injected = text.replace(
        "\"feature_names\":[]",
        &format!("\"feature_names\":{:?}", names),
    );
    let model = Model::from_json(&injected).unwrap();
    assert!(names_eq(model.feature_names(), &names));
    let x = read_csv(&dir.join("X.csv"));
    let expected = read_csv(&dir.join("expected.csv"));
    let predictor = Predictor::new(&model);
    for (i, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
        let mut pairs: Vec<(&str, f64)> = names
            .iter()
            .zip(row.iter())
            .map(|(n, v)| (*n, *v))
            .collect();
        pairs.reverse();
        let got = predictor.predict_one_multi_named(&pairs).unwrap();
        assert_eq!(got.len(), exp.len(), "row {i} width");
        for (j, (g, w)) in got.iter().zip(exp.iter()).enumerate() {
            assert!((g - w).abs() <= 1e-6, "row {i} class {j}: got {g} want {w}");
        }
    }
}
