//! Parity tests: this crate's predictions vs scikit-learn 1.7.2-generated
//! fixtures (schema.md section 6).
//!
//! Fixtures under `tests/parity/fixtures/<case>/` are produced by the
//! captain-owned `tests/parity/gen_fixtures.py` (sklearn 1.7.2, fixed seeds),
//! exported through the shipped `export_model.py`, and verified against a
//! pure-Python oracle before being committed. Each case has:
//!   - `model.json`:  `sklearn-infer/1` export (input format)
//!   - `X.csv`:       prediction rows (`nan`/`inf`/`-inf` tokens allowed)
//!   - `expected.csv` expected outputs from sklearn (absent for expect_error)
//!   - `meta.json`:   case metadata
//!
//! `manifest.json` at the fixtures root is a flat JSON array of the per-case
//! meta objects with fields: case, sklearn_version, kind, task, num_features,
//! num_classes, rows, num_trees, tolerance, checks, columns, expect_error.
//!
//! Column layout (frozen, schema 6): `predict`, `proba_<k>`, `decision_<k>`
//! (binary single `decision_0`), isolation forest `score` and `decision`.
//! Comparator: absolute tolerance `(a - b).abs() <= tol` (tol = 1e-6).
//! `expect_error` cases carry X.csv, no expected.csv, and must yield
//! `Err(Error::InvalidInput)`.
//!
//! When `fixtures/manifest.json` does not exist yet (fixtures land later),
//! every test prints a notice and passes instead of failing.

use sklearn_infer::{Error, Model, Predictor, Task};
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

/// Load the fixtures manifest, or `None` (after printing a notice) when the
/// fixtures have not landed yet.
fn load_manifest() -> Option<Vec<serde_json::Value>> {
    let path = fixture_dir().join("manifest.json");
    if !path.exists() {
        eprintln!(
            "skipping sklearn parity: {} does not exist yet (fixtures land later)",
            path.display()
        );
        return None;
    }
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let manifest: serde_json::Value = serde_json::from_str(&text).expect("manifest parse");
    Some(
        manifest
            .as_array()
            .expect("manifest is a JSON array")
            .clone(),
    )
}

fn string_list(case: &serde_json::Value, key: &str) -> Vec<String> {
    case.get(key)
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    item.as_str()
                        .unwrap_or_else(|| panic!("`{key}` entries must be strings"))
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_default()
}

fn is_expect_error(case: &serde_json::Value) -> bool {
    matches!(case.get("expect_error"), Some(value) if !value.is_null())
}

fn load_case_model(case: &serde_json::Value) -> (String, Model) {
    let name = case["case"].as_str().expect("case name").to_string();
    let path = fixture_dir().join(&name).join("model.json");
    let model = Model::from_file(&path).unwrap_or_else(|e| panic!("case {name}: load model: {e}"));
    (name, model)
}

/// Run one named check for a single row and return its outputs.
fn run_check(predictor: &Predictor<'_>, check: &str, row: &[f64]) -> Result<Vec<f64>, Error> {
    match check {
        "predict" => predictor.predict_one(row).map(|value| vec![value]),
        "predict_proba" => predictor.predict_proba_one(row),
        "decision_function" => predictor.decision_function_one(row),
        "score_samples" => predictor.score_samples_one(row).map(|value| vec![value]),
        other => panic!("unknown check `{other}` in manifest"),
    }
}

#[test]
fn parity_vs_sklearn() {
    let Some(cases) = load_manifest() else {
        return;
    };
    let dir = fixture_dir();
    let mut checked_cases = 0usize;
    let mut checked_rows = 0usize;
    let mut error_cases = 0usize;

    for case in &cases {
        let name = case["case"].as_str().expect("case name");
        let kind = case["kind"].as_str().expect("kind");
        let tol = case["tolerance"].as_f64().unwrap_or(1e-6);
        let case_dir = dir.join(name);

        let model = Model::from_file(case_dir.join("model.json"))
            .unwrap_or_else(|e| panic!("case {name}: load model: {e}"));
        assert_eq!(model.kind().as_str(), kind, "case {name}: kind mismatch");
        assert_eq!(
            model.num_features(),
            case["num_features"]
                .as_u64()
                .unwrap_or_else(|| panic!("case {name}: manifest num_features"))
                as usize,
            "case {name}: num_features mismatch"
        );
        if let Some(expected_classes) = case["num_classes"].as_u64() {
            if expected_classes >= 1 {
                assert_eq!(
                    model.num_classes(),
                    expected_classes as usize,
                    "case {name}: num_classes mismatch"
                );
            } else {
                assert!(
                    !model.is_classifier(),
                    "case {name}: classifier with num_classes 0"
                );
            }
        }
        if let Some(expected_trees) = case["num_trees"].as_u64() {
            let expected = expected_trees as usize;
            let total = model.num_trees();
            if kind == "gradient_boosting_classifier" {
                // The manifest may count either every stage tree (total) or
                // boosting stages (total / K for multiclass; equal for binary).
                assert!(
                    expected == total || expected * model.num_classes() == total,
                    "case {name}: num_trees mismatch: manifest {expected}, model total {total}"
                );
            } else {
                assert_eq!(expected, total, "case {name}: num_trees mismatch");
            }
        }
        if let Some(task) = case.get("task").and_then(serde_json::Value::as_str) {
            if task == "classification" || task == "regression" {
                assert_eq!(
                    model.task().map(Task::as_str),
                    Some(task),
                    "case {name}: task mismatch"
                );
            }
        }

        let x = read_csv(&case_dir.join("X.csv"));
        assert_eq!(
            x.len(),
            case["rows"]
                .as_u64()
                .unwrap_or_else(|| panic!("case {name}: manifest rows")) as usize,
            "case {name}: manifest row count mismatch"
        );
        for (row_index, row) in x.iter().enumerate() {
            assert_eq!(
                row.len(),
                model.num_features(),
                "case {name} row {row_index}: width"
            );
        }

        // expect_error cases: X.csv present, no expected.csv; every requested
        // check on every row must yield Err(InvalidInput).
        if is_expect_error(case) {
            let error_kind = case
                .get("expect_error")
                .and_then(|value| value.get("error"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("InvalidInput");
            assert_eq!(
                error_kind, "InvalidInput",
                "case {name}: only InvalidInput expect_error is part of the fixture contract"
            );
            let checks = string_list(case, "checks");
            let checks = if checks.is_empty() {
                vec!["predict".to_string()]
            } else {
                checks
            };
            let predictor = Predictor::new(&model);
            for (row_index, row) in x.iter().enumerate() {
                for check in &checks {
                    match run_check(&predictor, check, row) {
                        Err(Error::InvalidInput(message)) => {
                            assert!(
                                !message.is_empty(),
                                "case {name} row {row_index} check {check}: empty message"
                            );
                        }
                        other => panic!(
                            "case {name} row {row_index} check {check}: expected Err(InvalidInput), got {other:?}"
                        ),
                    }
                }
            }
            error_cases += 1;
            checked_cases += 1;
            continue;
        }

        // Regular case: compute the requested checks per row, then emit the
        // values in `columns` order and compare against expected.csv.
        let checks = string_list(case, "checks");
        let columns = string_list(case, "columns");
        assert!(!columns.is_empty(), "case {name}: meta has no `columns`");
        let expected = read_csv(&case_dir.join("expected.csv"));
        assert_eq!(
            x.len(),
            expected.len(),
            "case {name}: row count mismatch vs expected.csv"
        );
        let predictor = Predictor::new(&model);

        for (row_index, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                exp.len(),
                columns.len(),
                "case {name} row {row_index}: expected.csv width does not match meta `columns`"
            );

            let mut predict_value: Option<f64> = None;
            let mut proba: Option<Vec<f64>> = None;
            let mut decision: Option<Vec<f64>> = None;
            let mut score: Option<f64> = None;
            for check in &checks {
                match check.as_str() {
                    "predict" => {
                        predict_value = Some(predictor.predict_one(row).unwrap_or_else(|e| {
                            panic!("case {name} row {row_index}: predict: {e}")
                        }));
                    }
                    "predict_proba" => {
                        proba = Some(predictor.predict_proba_one(row).unwrap_or_else(|e| {
                            panic!("case {name} row {row_index}: predict_proba: {e}")
                        }));
                    }
                    "decision_function" => {
                        decision = Some(predictor.decision_function_one(row).unwrap_or_else(|e| {
                            panic!("case {name} row {row_index}: decision_function: {e}")
                        }));
                    }
                    "score_samples" => {
                        score = Some(predictor.score_samples_one(row).unwrap_or_else(|e| {
                            panic!("case {name} row {row_index}: score_samples: {e}")
                        }));
                    }
                    other => panic!("case {name}: unknown check `{other}`"),
                }
            }

            for (column_index, column) in columns.iter().enumerate() {
                let got = if column == "predict" {
                    predict_value.unwrap_or_else(|| {
                        panic!("case {name}: column `predict` needs check `predict`")
                    })
                } else if column == "score" {
                    score.unwrap_or_else(|| {
                        panic!("case {name}: column `score` needs check `score_samples`")
                    })
                } else if column == "decision" {
                    decision
                        .as_ref()
                        .unwrap_or_else(|| {
                            panic!("case {name}: column `decision` needs check `decision_function`")
                        })
                        .first()
                        .copied()
                        .unwrap_or_else(|| {
                            panic!(
                                "case {name}: decision_function returned no value for `decision`"
                            )
                        })
                } else if let Some(rest) = column.strip_prefix("proba_") {
                    let k: usize = rest
                        .parse()
                        .unwrap_or_else(|_| panic!("case {name}: bad column `{column}`"));
                    let values = proba.as_ref().unwrap_or_else(|| {
                        panic!("case {name}: column `{column}` needs check `predict_proba`")
                    });
                    *values.get(k).unwrap_or_else(|| {
                        panic!(
                            "case {name}: column `{column}` out of range for {} probabilities",
                            values.len()
                        )
                    })
                } else if let Some(rest) = column.strip_prefix("decision_") {
                    let k: usize = rest
                        .parse()
                        .unwrap_or_else(|_| panic!("case {name}: bad column `{column}`"));
                    let values = decision.as_ref().unwrap_or_else(|| {
                        panic!("case {name}: column `{column}` needs check `decision_function`")
                    });
                    *values.get(k).unwrap_or_else(|| {
                        panic!(
                            "case {name}: column `{column}` out of range for {} decision values",
                            values.len()
                        )
                    })
                } else {
                    panic!("case {name}: unknown column `{column}`");
                };
                let want = exp[column_index];
                assert!(
                    close(got, want, tol),
                    "case {name} row {row_index} column {column}: got {got}, want {want} (tol {tol})"
                );
            }
            checked_rows += 1;
        }
        checked_cases += 1;
    }

    assert!(checked_cases >= 1, "manifest has no fixture cases");
    eprintln!(
        "sklearn parity: {checked_cases} cases ({error_cases} expect_error), {checked_rows} rows checked"
    );
}

#[test]
fn rejects_wrong_row_length() {
    let Some(cases) = load_manifest() else {
        return;
    };
    let Some(case) = cases.iter().find(|case| !is_expect_error(case)) else {
        return;
    };
    let (name, model) = load_case_model(case);
    let predictor = Predictor::new(&model);
    let short = vec![0.0; model.num_features().saturating_sub(1)];
    match predictor.predict_one(&short) {
        Err(Error::InvalidInput(msg)) => {
            assert!(
                msg.contains("feature"),
                "case {name}: unexpected message: {msg}"
            );
        }
        other => panic!("case {name}: expected InvalidInput for a short row, got {other:?}"),
    }
}

#[test]
fn rejects_infinities_for_every_non_isolation_kind() {
    let Some(cases) = load_manifest() else {
        return;
    };
    let mut checked = 0usize;
    for case in &cases {
        let kind = case["kind"].as_str().expect("kind");
        if kind == "isolation_forest" || is_expect_error(case) {
            continue;
        }
        let (name, model) = load_case_model(case);
        let predictor = Predictor::new(&model);
        let inf_row = vec![f64::INFINITY; model.num_features()];
        match predictor.predict_one(&inf_row) {
            Err(Error::InvalidInput(msg)) => {
                assert!(
                    msg.contains("infinity"),
                    "case {name}: unexpected message: {msg}"
                );
            }
            other => panic!("case {name}: expected InvalidInput for an all-inf row, got {other:?}"),
        }
        checked += 1;
    }
    assert!(
        checked >= 1,
        "expected at least one non-isolation, non-error fixture case"
    );
}
