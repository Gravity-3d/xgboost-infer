//! Hardening battery: proves [`Model::from_json`] is a total function.
//!
//! Every input must yield `Ok` or a structured `Err` - never a panic - and
//! the error surface must stay disciplined:
//!
//! * malformed *models* -> [`Error::InvalidModel`]
//! * malformed *rows*   -> [`Error::InvalidInput`]
//!
//! Instead of a hand-rolled toy model, the battery mutates the real
//! committed fixture model (`tests/parity/fixtures/binary_d4/model.json`,
//! read at test time), so the guarantees hold for the exact dump format
//! XGBoost 3.2.0 emits. Fixture data is read-only here; only in-memory
//! copies are mutated.

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};
use xgboost_infer::{Error, Model, Predictor};

const FIXTURE: &str = "tests/parity/fixtures/binary_d4/model.json";
const FUZZ_ITERATIONS: usize = 2000;
const LCG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

fn fixture_text() -> String {
    fs::read_to_string(fixture_path()).expect("read fixture model.json")
}

fn fixture_value() -> Value {
    serde_json::from_str(&fixture_text()).expect("fixture model.json is valid JSON")
}

fn fixture_model() -> Model {
    Model::from_file(fixture_path()).expect("fixture model loads")
}

/// Parse raw bytes through the public API. Byte-level mutations can split
/// multi-byte UTF-8 sequences; `from_json` takes `&str`, so invalid UTF-8 is
/// lossily converted. (Real callers hit the same boundary earlier:
/// `fs::read_to_string` fails with [`Error::Io`] before `from_json` runs.)
fn from_bytes(bytes: &[u8]) -> Result<Model, Error> {
    match String::from_utf8(bytes.to_vec()) {
        Ok(s) => Model::from_json(&s),
        Err(_) => Model::from_json(&String::from_utf8_lossy(bytes)),
    }
}

fn assert_invalid_model(raw: &str, needle: &str) {
    match Model::from_json(raw) {
        Err(Error::InvalidModel(msg)) => {
            assert!(msg.contains(needle), "want {needle:?} in message {msg:?}");
        }
        other => panic!("expected InvalidModel containing {needle:?}, got {other:?}"),
    }
}

/// Minimal deterministic PRNG (mixed LCG), keeping the corpus reproducible
/// without adding a dependency.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) % n.max(1)
    }
}

/// Apply the mutation for iteration `i` to a fresh copy of `base`, so every
/// iteration is a single controlled mutation with a stable identity.
fn mutate(i: usize, base: &[u8], rng: &mut Lcg) -> Vec<u8> {
    match i % 6 {
        0 => {
            // Random byte flip.
            let mut v = base.to_vec();
            let pos = rng.below(v.len() as u64) as usize;
            v[pos] ^= (1 + rng.below(255)) as u8;
            v
        }
        1 => {
            // Random splice: delete a window of up to 24 bytes.
            let mut v = base.to_vec();
            let start = rng.below(v.len() as u64) as usize;
            let end = (start + 1 + rng.below(24) as usize).min(v.len());
            v.drain(start..end);
            v
        }
        2 => {
            // Random byte insertion.
            let mut v = base.to_vec();
            let pos = rng.below((v.len() as u64) + 1) as usize;
            v.insert(pos, rng.below(256) as u8);
            v
        }
        3 => {
            // Random byte deletion.
            let mut v = base.to_vec();
            if v.len() > 1 {
                v.remove(rng.below(v.len() as u64) as usize);
            }
            v
        }
        4 => {
            // Random truncation.
            let keep = rng.below(base.len() as u64) as usize;
            base[..keep].to_vec()
        }
        _ => structured_corruption(base, (i / 6) % 5),
    }
}

/// A few structured corruptions applied at the JSON level. The fixture is a
/// frozen build artifact whose shape is pinned by `tests/parity.rs`, so the
/// direct `Value` navigation below is safe.
fn structured_corruption(base: &[u8], kind: usize) -> Vec<u8> {
    let mut v: Value = serde_json::from_slice(base).expect("fixture parses as JSON");
    match kind {
        0 => v["learner"]["gradient_booster"]["name"] = json!("dart"),
        1 => v["learner"]["gradient_booster"]["model"]["trees"][0]["split_type"][0] = json!(1),
        2 => {
            v["learner"]["gradient_booster"]["model"]["trees"][0]["split_indices"][0] = json!(99999)
        }
        3 => v["learner"]["gradient_booster"]["model"]["trees"][0]["left_children"][0] = json!(-7),
        _ => {
            v["learner"]["gradient_booster"]["model"]["trees"][0]
                .as_object_mut()
                .expect("tree is an object")
                .remove("split_conditions");
        }
    }
    serde_json::to_vec(&v).expect("serialize mutated value")
}

// ---------------------------------------------------------------------------
// 1. Truncations: the parser stays total on every prefix of a real model
// ---------------------------------------------------------------------------

#[test]
fn truncations_are_never_a_panic() {
    let base = fixture_text();
    let n = base.len();
    assert!(n > 200, "fixture unexpectedly small: {n} bytes");

    // Every 97th byte, all short prefixes, and the full untruncated input.
    let mut lengths: Vec<usize> = (0..n).step_by(97).collect();
    lengths.extend(0..40);
    lengths.push(n);
    lengths.sort_unstable();
    lengths.dedup();

    let mut ok = 0usize;
    let mut err = 0usize;
    for len in lengths {
        match from_bytes(&base.as_bytes()[..len]) {
            Ok(_) => ok += 1,
            Err(Error::InvalidModel(msg)) => {
                assert!(!msg.is_empty(), "empty message for truncation at {len}");
                err += 1;
            }
            Err(other) => panic!("truncation to {len} bytes: unexpected error {other:?}"),
        }
    }
    assert!(ok >= 1, "the full untruncated fixture must still parse");
    assert!(err > 0, "truncation battery produced no rejections");
    assert!(Model::from_json(&base).is_ok());
}

// ---------------------------------------------------------------------------
// 2. Deterministic seeded mutation fuzz
// ---------------------------------------------------------------------------

#[test]
fn seeded_mutation_fuzz_is_never_a_panic() {
    let base = fixture_text();
    let mut rng = Lcg(LCG_SEED);
    let mut ok = 0usize;
    let mut err = 0usize;

    for i in 0..FUZZ_ITERATIONS {
        let bytes = mutate(i, base.as_bytes(), &mut rng);
        match from_bytes(&bytes) {
            Ok(_) => ok += 1,
            Err(Error::InvalidModel(msg)) => {
                assert!(!msg.is_empty(), "empty message in iteration {i}");
                err += 1;
            }
            Err(other) => panic!("iteration {i}: unexpected error {other:?}"),
        }
    }

    assert_eq!(
        ok + err,
        FUZZ_ITERATIONS,
        "every iteration must end in a verdict"
    );
    assert!(ok > 0, "corpus must include still-valid models");
    assert!(err > 0, "corpus must include rejected models");
}

// ---------------------------------------------------------------------------
// 3. Wrong types and absurd shapes
// ---------------------------------------------------------------------------

#[test]
fn wrong_top_level_types_are_invalid_model() {
    for raw in ["[]", "42", "\"str\"", "null", "{}"] {
        match Model::from_json(raw) {
            Err(Error::InvalidModel(msg)) => {
                assert!(!msg.is_empty(), "empty message for {raw:?}");
            }
            other => panic!("top-level {raw:?}: expected InvalidModel, got {other:?}"),
        }
    }
}

#[test]
fn wrong_nested_types_are_invalid_model() {
    // learner is not an object
    let mut v = fixture_value();
    v["learner"] = json!("a string, not an object");
    assert_invalid_model(&v.to_string(), "learner");

    // trees is not an array
    let mut v = fixture_value();
    v["learner"]["gradient_booster"]["model"]["trees"] = json!({"not": "an array"});
    assert_invalid_model(&v.to_string(), "trees");

    // a tree entry is not an object (tree_info kept consistent so validation
    // reaches the per-tree parse)
    let mut v = fixture_value();
    let model = &mut v["learner"]["gradient_booster"]["model"];
    model["trees"] = json!([42]);
    model["tree_info"] = json!([0]);
    assert_invalid_model(&v.to_string(), "trees[0]");
}

#[test]
fn deeply_nested_input_is_rejected_without_overflow() {
    // Absurd nesting must hit serde_json's recursion limit and surface as a
    // structured error, never a stack overflow.
    for depth in [129, 200, 5000] {
        let raw = "[".repeat(depth) + &"]".repeat(depth);
        match Model::from_json(&raw) {
            Err(Error::InvalidModel(msg)) => assert!(!msg.is_empty()),
            other => panic!("nesting depth {depth}: expected InvalidModel, got {other:?}"),
        }
    }
    // Unclosed deep nesting likewise.
    let raw = "[".repeat(5000);
    match Model::from_json(&raw) {
        Err(Error::InvalidModel(_)) => {}
        other => panic!("unclosed deep nesting: expected InvalidModel, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 4. Structured corruptions: each semantic error is caught with its message
// ---------------------------------------------------------------------------

#[test]
fn structured_corruptions_return_invalid_model() {
    // gbtree -> dart
    let mut v = fixture_value();
    v["learner"]["gradient_booster"]["name"] = json!("dart");
    assert_invalid_model(&v.to_string(), "gbtree");

    // split_type 0 -> 1 (categorical)
    let mut v = fixture_value();
    v["learner"]["gradient_booster"]["model"]["trees"][0]["split_type"][0] = json!(1);
    assert_invalid_model(&v.to_string(), "categorical");

    // split_indices -> 99999
    let mut v = fixture_value();
    v["learner"]["gradient_booster"]["model"]["trees"][0]["split_indices"][0] = json!(99999);
    assert_invalid_model(&v.to_string(), "out of range");

    // child id -> -7
    let mut v = fixture_value();
    v["learner"]["gradient_booster"]["model"]["trees"][0]["left_children"][0] = json!(-7);
    assert_invalid_model(&v.to_string(), "child");

    // drop a required tree field
    let mut v = fixture_value();
    v["learner"]["gradient_booster"]["model"]["trees"][0]
        .as_object_mut()
        .expect("tree is an object")
        .remove("split_conditions");
    assert_invalid_model(&v.to_string(), "split_conditions");
}

// ---------------------------------------------------------------------------
// 5. Objective and base_score discipline on the real fixture
// ---------------------------------------------------------------------------

#[test]
fn unsupported_objective_in_fixture_is_rejected() {
    let mut v = fixture_value();
    v["learner"]["objective"]["name"] = json!("reg:logistic");
    assert_invalid_model(&v.to_string(), "reg:logistic");

    // The supported list is closed: another unlisted objective is refused too.
    let mut v = fixture_value();
    v["learner"]["objective"]["name"] = json!("reg:tweedie");
    assert_invalid_model(&v.to_string(), "reg:tweedie");
}

#[test]
fn malformed_base_score_forms_are_invalid_model() {
    for bad in ["", "[]", "[", "abc", "[1.0"] {
        let mut v = fixture_value();
        v["learner"]["learner_model_param"]["base_score"] = json!(bad);
        match Model::from_json(&v.to_string()) {
            Err(Error::InvalidModel(msg)) => {
                assert!(msg.contains("base_score"), "{bad:?}: {msg}");
            }
            other => panic!("base_score {bad:?}: expected InvalidModel, got {other:?}"),
        }
    }
}

#[test]
fn out_of_range_binary_base_scores_are_invalid_model() {
    for bad in ["[0.0]", "[1.0]"] {
        let mut v = fixture_value();
        v["learner"]["learner_model_param"]["base_score"] = json!(bad);
        match Model::from_json(&v.to_string()) {
            Err(Error::InvalidModel(msg)) => {
                assert!(msg.contains("base_score"), "{bad:?}: {msg}");
            }
            other => panic!("base_score {bad:?}: expected InvalidModel, got {other:?}"),
        }
    }
}

#[test]
fn legacy_plain_base_score_still_parses() {
    let mut v = fixture_value();
    v["learner"]["learner_model_param"]["base_score"] = json!("0.5");
    let model = Model::from_json(&v.to_string()).expect("legacy plain base_score parses");
    assert_eq!(model.num_features(), 8);
    let out = Predictor::new(&model)
        .predict_one(&vec![0.0; model.num_features()])
        .expect("prediction works with legacy base_score");
    assert!(out.is_finite());
}

// ---------------------------------------------------------------------------
// 6. Prediction-input hardening
// ---------------------------------------------------------------------------

#[test]
fn wrong_row_widths_are_invalid_input() {
    let model = fixture_model();
    let width = model.num_features();
    assert!(width > 1, "fixture width: {width}");
    let predictor = Predictor::new(&model);

    let short = vec![0.0; width - 1];
    let long = vec![0.0; width + 1];
    let empty: Vec<f64> = Vec::new();

    for (label, bad) in [("short", &short), ("long", &long), ("empty", &empty)] {
        match predictor.predict_one(bad) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "{label}: {msg}");
            }
            other => panic!(
                "{label} row (len {}): expected InvalidInput, got {other:?}",
                bad.len()
            ),
        }
        match predictor.predict_one_multi(bad) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "{label}: {msg}");
            }
            other => panic!(
                "{label} row (len {}): expected InvalidInput, got {other:?}",
                bad.len()
            ),
        }
    }

    // One bad row fails the whole batch.
    let good = vec![0.0; width];
    let batch: Vec<&[f64]> = vec![&good, &good, &empty];
    match predictor.predict_batch(&batch) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("batch with a bad row: expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn special_value_rows_are_legal() {
    let model = fixture_model();
    let width = model.num_features();
    let predictor = Predictor::new(&model);

    // All-NaN row of the correct width: missing values everywhere are legal.
    let all_nan = vec![f64::NAN; width];
    let out = predictor
        .predict_one_multi(&all_nan)
        .expect("all-NaN row is legal");
    assert_eq!(out.len(), 1);
    assert!(
        out[0].is_finite(),
        "binary:logistic output must be a finite probability, got {out:?}"
    );
    assert!(predictor.predict_one(&all_nan).is_ok());

    // +/-inf feature values are compared, not special-cased.
    let mut mixed = vec![0.0; width];
    mixed[0] = f64::INFINITY;
    mixed[1] = f64::NEG_INFINITY;
    let out = predictor
        .predict_one_multi(&mixed)
        .expect("inf/-inf row is legal");
    assert!(
        out[0].is_finite(),
        "expected finite probability, got {out:?}"
    );
}

// ---------------------------------------------------------------------------
// 7. Handcrafted malformed corpus: variant discipline end to end
// ---------------------------------------------------------------------------

#[test]
fn handcrafted_malformed_corpus_returns_invalid_model() {
    let base = fixture_text();
    let half: String = String::from_utf8_lossy(&base.as_bytes()[..base.len() / 2]).into_owned();
    let cases: Vec<(&str, String)> = vec![
        ("empty", String::new()),
        ("whitespace", "   ".to_string()),
        ("open brace", "{".to_string()),
        ("not json", "not json".to_string()),
        ("dangling learner", "{\"learner\": }".to_string()),
        ("array", "[]".to_string()),
        ("number", "42".to_string()),
        ("string", "\"str\"".to_string()),
        ("null", "null".to_string()),
        ("empty object", "{}".to_string()),
        ("half truncation", half),
        ("trailing garbage", format!("{base}trailing garbage")),
    ];
    for (label, raw) in cases {
        match Model::from_json(&raw) {
            Err(Error::InvalidModel(msg)) => {
                assert!(!msg.is_empty(), "{label}: empty message");
            }
            other => panic!("{label}: expected InvalidModel, got {other:?}"),
        }
    }
}
