//! UBJSON parity tests: Model::from_ubjson vs the committed .ubj twins (wave 4).
//!
//! Every XGBoost 3.2.0 fixture case has a binary twin (model.ubj) written by
//! the same booster.save_model call. The UBJSON reader must produce a model
//! whose predictions are IDENTICAL (bit-for-bit) to the JSON-loaded model,
//! and hence match the committed expected.csv rows within the case tolerance.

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

#[test]
fn ubjson_twins_predict_identically_to_json() {
    let dir = fixture_dir();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let cases = manifest.as_array().unwrap();

    let mut twins = 0usize;
    let mut rows_checked = 0usize;
    for case in cases {
        let name = case["case"].as_str().unwrap();
        let case_dir = dir.join(name);
        let ubj_path = case_dir.join("model.ubj");
        if !ubj_path.exists() {
            continue; // cross-version matrix cases have no twin
        }
        twins += 1;
        let tol = case["tolerance"].as_f64().unwrap_or(1e-6);

        let bytes = fs::read(&ubj_path).unwrap();
        let model_ubj =
            Model::from_ubjson(&bytes).unwrap_or_else(|e| panic!("case {name}: from_ubjson: {e}"));
        let model_json = Model::from_file(case_dir.join("model.json")).unwrap();

        // Metadata must agree between the two loaders.
        assert_eq!(
            model_ubj.num_features(),
            model_json.num_features(),
            "case {name}"
        );
        assert_eq!(
            model_ubj.num_classes(),
            model_json.num_classes(),
            "case {name}"
        );
        assert_eq!(model_ubj.objective(), model_json.objective(), "case {name}");

        let p_ubj = Predictor::new(&model_ubj);
        let p_json = Predictor::new(&model_json);
        let x = read_csv(&case_dir.join("X.csv"));
        let expected = read_csv(&case_dir.join("expected.csv"));
        for (i, (row, exp)) in x.iter().zip(expected.iter()).enumerate() {
            let out_ubj = p_ubj.predict_one_multi(row).unwrap();
            let out_json = p_json.predict_one_multi(row).unwrap();
            assert_eq!(out_ubj.len(), out_json.len(), "case {name} row {i} width");
            for (j, ((ubj_v, json_v), want)) in out_ubj
                .iter()
                .zip(out_json.iter())
                .zip(exp.iter())
                .enumerate()
            {
                assert!(
                    ubj_v == json_v,
                    "case {name} row {i} out {j}: ubj {ubj_v} != json {json_v}"
                );
                assert!(
                    (ubj_v - want).abs() <= tol,
                    "case {name} row {i} out {j}: got {ubj_v}, want {want}"
                );
            }
            rows_checked += 1;
        }
    }
    assert!(twins >= 11, "expected >= 11 ubj twins, found {twins}");
    assert!(
        rows_checked >= 390,
        "expected >= 390 twin rows, checked {rows_checked}"
    );
}

#[test]
fn ubjson_malformed_inputs_error_cleanly() {
    // Empty input.
    match Model::from_ubjson(&[]) {
        Err(Error::InvalidModel(_)) => {}
        other => panic!("expected InvalidModel, got {other:?}"),
    }
    // A single object marker with nothing else.
    match Model::from_ubjson(&[b'{']) {
        Err(Error::InvalidModel(_)) => {}
        other => panic!("expected InvalidModel, got {other:?}"),
    }
    // Wrong root marker (array).
    match Model::from_ubjson(&[b'[', b']']) {
        Err(Error::InvalidModel(_)) => {}
        other => panic!("expected InvalidModel, got {other:?}"),
    }
    // JSON text passed to the UBJSON reader must be rejected, not misparsed.
    let json_text = fs::read_to_string(fixture_dir().join("binary_d4/model.json")).unwrap();
    match Model::from_ubjson(json_text.as_bytes()) {
        Err(Error::InvalidModel(_)) => {}
        other => panic!("expected InvalidModel, got {other:?}"),
    }
    // Truncations of a real file at several cut points: every one must be a
    // clean InvalidModel, never a panic (the reader consumes the whole input,
    // so no prefix of a valid file may parse).
    let full = fs::read(fixture_dir().join("binary_d4/model.ubj")).unwrap();
    for cut in [1usize, 10, 100, 1000, full.len() / 2, full.len() - 1] {
        match Model::from_ubjson(&full[..cut]) {
            Err(Error::InvalidModel(_)) => {}
            other => panic!("truncated at {cut}: expected InvalidModel, got {other:?}"),
        }
    }
    // A bit-flipped byte inside the header region must not panic; either
    // outcome (Ok on a still-parseable stream, Err otherwise) is fine.
    let mut flipped = fs::read(fixture_dir().join("binary_d4/model.ubj")).unwrap();
    flipped[64] ^= 0xFF;
    let _ = Model::from_ubjson(&flipped);
}
