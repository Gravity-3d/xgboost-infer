//! Hardening battery: proves [`Model::from_str`] is a total function.
//!
//! Every input must yield `Ok` or a structured `Err` - never a panic - and
//! the error surface must stay disciplined:
//!
//! * malformed *models* -> [`Error::InvalidModel`]
//! * malformed *rows*   -> [`Error::InvalidInput`]
//! * unreadable *files* -> [`Error::Io`]
//!
//! The battery is adjunct to (not a duplicate of) the semantic unit tests in
//! `src/tests.rs` and the fixture checks in `tests/parity.rs`:
//!
//! 1. a truncation battery over **every** committed parity fixture,
//! 2. a seeded deterministic mutation fuzz over real fixture bytes,
//! 3. a guard-by-guard matrix of type-confused / semantically garbage
//!    handcrafted JSON, one probe per parser rejection path,
//! 4. prediction-input discipline on the real fixture models,
//! 5. unknown-field forward compatibility (extra keys are ignored).
//!
//! Fixture data is read-only here; only in-memory copies are mutated.

use std::fs;
use std::path::PathBuf;

use catboost_infer::{Error, Model, Predictor};
use serde_json::{json, Value};

const FIXTURES_DIR: &str = "tests/parity/fixtures";
const FUZZ_FIXTURE: &str = "binary";
const FUZZ_ITERATIONS: usize = 2000;
const LCG_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Minimal compact RMSE model with raw-JSON placeholders, so non-finite
/// literals (`1e999` -> +inf, `1e400`) can be injected verbatim: `json!`
/// cannot represent non-finite floats.
const RAW_TEMPLATE: &str = r#"{"features_info":{"float_features":[{"borders":%BORDERS%,"feature_index":0,"flat_feature_index":0,"nan_value_treatment":"AsIs"}]},"model_info":{"params":{"loss_function":{"type":"RMSE"}}},"oblivious_trees":[{"leaf_values":%LEAVES%,"splits":[{"border":%BORDER%,"float_feature_index":0,"split_type":"FloatFeature"}]}],"scale_and_bias":%SCALE_AND_BIAS%}"#;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fixtures_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURES_DIR)
}

fn fixture_cases() -> Vec<String> {
    let manifest_text =
        fs::read_to_string(fixtures_root().join("manifest.json")).expect("read fixtures manifest");
    let manifest: Value = serde_json::from_str(&manifest_text).expect("manifest is valid JSON");
    manifest
        .as_array()
        .expect("manifest is a JSON array")
        .iter()
        .map(|case| case["case"].as_str().expect("case name").to_string())
        .collect()
}

fn fixture_path(case: &str) -> PathBuf {
    fixtures_root().join(case).join("model.json")
}

fn fixture_text(case: &str) -> String {
    fs::read_to_string(fixture_path(case)).unwrap_or_else(|e| panic!("read fixture {case}: {e}"))
}

fn fixture_value(case: &str) -> Value {
    serde_json::from_str(&fixture_text(case)).expect("fixture model.json is valid JSON")
}

fn fixture_model(case: &str) -> Model {
    Model::from_file(fixture_path(case))
        .unwrap_or_else(|e| panic!("fixture {case}: load model: {e}"))
}

fn raw_model(borders: &str, border: &str, leaves: &str, scale_and_bias: &str) -> String {
    RAW_TEMPLATE
        .replace("%BORDERS%", borders)
        .replace("%BORDER%", border)
        .replace("%LEAVES%", leaves)
        .replace("%SCALE_AND_BIAS%", scale_and_bias)
}

/// Minimal valid one-feature RMSE model as a `Value`, mutated per case.
fn minimal() -> Value {
    json!({
        "features_info": {
            "float_features": [{
                "borders": [0.5],
                "feature_id": "",
                "feature_index": 0,
                "flat_feature_index": 0,
                "has_nans": false,
                "nan_value_treatment": "AsIs"
            }]
        },
        "model_info": {
            "params": { "loss_function": { "type": "RMSE" } }
        },
        "oblivious_trees": [{
            "leaf_values": [-1.0, 2.0],
            "leaf_weights": [1.0, 1.0],
            "splits": [{
                "border": 0.5,
                "float_feature_index": 0,
                "split_index": 0,
                "split_type": "FloatFeature"
            }]
        }],
        "scale_and_bias": [1, [0.0]]
    })
}

fn text(v: &Value) -> String {
    v.to_string()
}

/// Parse raw bytes through the public API. Byte-level mutations can split
/// multi-byte UTF-8 sequences; `from_str` takes `&str`, so invalid UTF-8 is
/// lossily converted. (Real callers hit the same boundary earlier:
/// `fs::read_to_string` fails with [`Error::Io`] before `from_str` runs.)
fn from_bytes(bytes: &[u8]) -> Result<Model, Error> {
    match String::from_utf8(bytes.to_vec()) {
        Ok(s) => Model::from_str(&s),
        Err(_) => Model::from_str(&String::from_utf8_lossy(bytes)),
    }
}

fn assert_invalid_model(raw: &str, needle: &str) {
    match Model::from_str(raw) {
        Err(Error::InvalidModel(msg)) => {
            assert!(msg.contains(needle), "want {needle:?} in message {msg:?}");
        }
        other => panic!("expected InvalidModel containing {needle:?}, got {other:?}"),
    }
}

/// A non-finite literal is either surfaced as an inf value (caught by the
/// parser's finite guard: the message mentions "finite") or refused by
/// serde_json outright ("not valid JSON"). Both paths are `InvalidModel`.
fn assert_non_finite_rejected(raw: &str) {
    match Model::from_str(raw) {
        Err(Error::InvalidModel(msg)) => {
            assert!(!msg.is_empty(), "empty message");
            assert!(
                msg.contains("finite") || msg.contains("not valid JSON"),
                "unexpected message for a non-finite literal: {msg}"
            );
        }
        other => panic!("expected InvalidModel for non-finite literal, got {other:?}"),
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
        _ => structured_corruption(base, (i / 6) % 6),
    }
}

/// Structured corruptions applied at the JSON level. The fixture is a frozen
/// build artifact whose shape is pinned by `tests/parity.rs`, so the direct
/// `Value` navigation below is safe.
fn structured_corruption(base: &[u8], kind: usize) -> Vec<u8> {
    let mut v: Value = serde_json::from_slice(base).expect("fixture parses as JSON");
    match kind {
        0 => {
            v["oblivious_trees"][0]["splits"][0]["split_type"] = json!("OneHotFeature");
        }
        1 => {
            v["oblivious_trees"][0]["leaf_values"] = json!([0.5]);
        }
        2 => {
            v["features_info"]["float_features"][0]["flat_feature_index"] = json!(999);
        }
        3 => {
            v["model_info"]["params"]["loss_function"]["type"] = json!("MultiClassOneVsAll");
        }
        4 => {
            v["oblivious_trees"][0]
                .as_object_mut()
                .expect("tree is an object")
                .remove("splits");
        }
        _ => {
            v["oblivious_trees"][0]["splits"][0]["border"] = json!(0.1);
        }
    }
    serde_json::to_vec(&v).expect("serialize mutated value")
}

// ---------------------------------------------------------------------------
// 1. Truncations: the parser stays total on every prefix of every fixture
// ---------------------------------------------------------------------------

#[test]
fn truncations_over_every_fixture_are_never_a_panic() {
    let cases = fixture_cases();
    assert!(
        cases.len() >= 9,
        "expected the committed fixture matrix, got {} cases",
        cases.len()
    );

    for case in &cases {
        let base = fixture_text(case);
        let n = base.len();
        assert!(n > 500, "fixture {case} unexpectedly small: {n} bytes");

        // Every 97th byte, all short prefixes, and the full untruncated input.
        let mut lengths: Vec<usize> = (0..n).step_by(97).collect();
        lengths.extend(0..n.min(40));
        lengths.push(n.saturating_sub(1));
        lengths.push(n);
        lengths.sort_unstable();
        lengths.dedup();

        let mut ok = 0usize;
        let mut err = 0usize;
        for len in lengths {
            if !base.is_char_boundary(len) {
                continue;
            }
            match from_bytes(&base.as_bytes()[..len]) {
                Ok(_) => {
                    // A prefix may only parse when it is already a complete
                    // JSON document (the dump plus trailing whitespace).
                    assert!(
                        serde_json::from_str::<Value>(&base[..len]).is_ok(),
                        "case {case}: prefix of {len} bytes parsed as a model but is not complete JSON"
                    );
                    ok += 1;
                }
                Err(Error::InvalidModel(msg)) => {
                    assert!(
                        !msg.is_empty(),
                        "case {case}: empty message for truncation at {len}"
                    );
                    err += 1;
                }
                Err(other) => {
                    panic!("case {case}: truncation to {len} bytes: unexpected error {other:?}")
                }
            }
        }
        assert!(ok >= 1, "case {case}: the untruncated fixture must parse");
        assert!(
            err > 0,
            "case {case}: truncation battery produced no rejections"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic seeded mutation fuzz over real fixture bytes
// ---------------------------------------------------------------------------

#[test]
fn seeded_mutation_fuzz_is_never_a_panic() {
    let base = fixture_text(FUZZ_FIXTURE);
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
// 3. Handcrafted garbage corpus and non-object top-level values
// ---------------------------------------------------------------------------

#[test]
fn empty_and_garbage_input_is_invalid_model() {
    let base = fixture_text("reg");
    let half: String = String::from_utf8_lossy(&base.as_bytes()[..base.len() / 2]).into_owned();
    let cases: Vec<(&str, String)> = vec![
        ("empty string", String::new()),
        ("whitespace only", "   \n\t ".to_string()),
        ("open brace", "{".to_string()),
        ("not json", "not json".to_string()),
        ("dangling value", "{\"oblivious_trees\": }".to_string()),
        ("half truncation", half),
        ("trailing garbage", format!("{base}trailing garbage")),
    ];
    for (label, raw) in cases {
        match Model::from_str(&raw) {
            Err(Error::InvalidModel(msg)) => {
                assert!(!msg.is_empty(), "{label}: empty message");
            }
            other => panic!("{label}: expected InvalidModel, got {other:?}"),
        }
    }

    // Trailing whitespace after a complete model is legal JSON.
    let padded = format!("{}  \n ", minimal());
    assert!(
        Model::from_str(&padded).is_ok(),
        "trailing whitespace after a complete model must be ignored"
    );
}

#[test]
fn non_object_top_level_values_are_invalid_model() {
    for raw in ["[]", "\"x\"", "5", "null", "true", "3.14"] {
        match Model::from_str(raw) {
            Err(Error::InvalidModel(msg)) => {
                assert!(msg.contains("object"), "{raw:?}: {msg}");
            }
            other => panic!("top-level {raw:?}: expected InvalidModel, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Parser-guard matrix: one probe per rejection path
// ---------------------------------------------------------------------------

#[test]
fn top_level_guards_are_invalid_model() {
    // missing `oblivious_trees` entirely
    let mut v = minimal();
    v.as_object_mut()
        .expect("root is an object")
        .remove("oblivious_trees");
    assert_invalid_model(&text(&v), "oblivious_trees");

    // a non-symmetric dump: `trees` instead of `oblivious_trees`
    let mut v = minimal();
    {
        let root = v.as_object_mut().expect("root is an object");
        root.remove("oblivious_trees");
        root.insert("trees".to_string(), json!([{}]));
    }
    assert_invalid_model(&text(&v), "non-symmetric");

    // `oblivious_trees` present but not an array
    let mut v = minimal();
    v["oblivious_trees"] = json!({"not": "an array"});
    assert_invalid_model(&text(&v), "must be an array");

    // empty `oblivious_trees`
    let mut v = minimal();
    v["oblivious_trees"] = json!([]);
    assert_invalid_model(&text(&v), "no trees");
}

#[test]
fn feature_table_guards_are_invalid_model() {
    // features_info missing / not an object
    let mut v = minimal();
    v.as_object_mut()
        .expect("root is an object")
        .remove("features_info");
    assert_invalid_model(&text(&v), "features_info");
    let mut v = minimal();
    v["features_info"] = json!("nope");
    assert_invalid_model(&text(&v), "features_info");

    // categorical features are rejected up front
    let mut v = minimal();
    v["features_info"]["categorical_features"] = json!([]);
    assert_invalid_model(&text(&v), "categorical");

    // float_features missing / not an array / empty / entry not an object
    let mut v = minimal();
    v["features_info"]
        .as_object_mut()
        .expect("features_info is an object")
        .remove("float_features");
    assert_invalid_model(&text(&v), "float_features");
    let mut v = minimal();
    v["features_info"]["float_features"] = json!("nope");
    assert_invalid_model(&text(&v), "must be an array");
    let mut v = minimal();
    v["features_info"]["float_features"] = json!([]);
    assert_invalid_model(&text(&v), "must not be empty");
    let mut v = minimal();
    v["features_info"]["float_features"] = json!([42]);
    assert_invalid_model(&text(&v), "must be an object");

    // feature_index: missing / wrong scalar types (string / null / array)
    let mut v = minimal();
    v["features_info"]["float_features"][0]
        .as_object_mut()
        .expect("feature is an object")
        .remove("feature_index");
    assert_invalid_model(&text(&v), "feature_index");
    for bad in [json!("0"), json!(null), json!([0])] {
        let mut v = minimal();
        v["features_info"]["float_features"][0]["feature_index"] = bad;
        assert_invalid_model(&text(&v), "feature_index");
    }

    // feature_index inconsistent with its array position
    let mut v = minimal();
    v["features_info"]["float_features"][0]["feature_index"] = json!(1);
    assert_invalid_model(&text(&v), "feature_index");

    // flat_feature_index out of range for one feature
    let mut v = minimal();
    v["features_info"]["float_features"][0]["flat_feature_index"] = json!(1);
    assert_invalid_model(&text(&v), "out of range");

    // duplicate flat_feature_index over two features
    let mut v = minimal();
    v["features_info"]["float_features"] = json!([
        { "borders": [0.5], "feature_index": 0, "flat_feature_index": 0, "nan_value_treatment": "AsIs" },
        { "borders": [0.5], "feature_index": 1, "flat_feature_index": 0, "nan_value_treatment": "AsIs" }
    ]);
    assert_invalid_model(&text(&v), "duplicate");

    // flat_feature_index inconsistent with feature_index
    let mut v = minimal();
    v["features_info"]["float_features"] = json!([
        { "borders": [0.5], "feature_index": 0, "flat_feature_index": 1, "nan_value_treatment": "AsIs" },
        { "borders": [0.5], "feature_index": 1, "flat_feature_index": 0, "nan_value_treatment": "AsIs" }
    ]);
    assert_invalid_model(&text(&v), "inconsistent");

    // borders: missing / not an array / non-number entries
    let mut v = minimal();
    v["features_info"]["float_features"][0]
        .as_object_mut()
        .expect("feature is an object")
        .remove("borders");
    assert_invalid_model(&text(&v), "borders");
    let mut v = minimal();
    v["features_info"]["float_features"][0]["borders"] = json!("nope");
    assert_invalid_model(&text(&v), "must be an array");
    for bad in [json!("0.5"), json!(null), json!([0.5])] {
        let mut v = minimal();
        v["features_info"]["float_features"][0]["borders"] = json!([bad]);
        assert_invalid_model(&text(&v), "must be a number");
    }

    // a border that is not f32-representable (0.1 needs more mantissa bits)
    let mut v = minimal();
    v["features_info"]["float_features"][0]["borders"] = json!([0.1]);
    assert_invalid_model(&text(&v), "f32");

    // unknown and non-string nan_value_treatment
    let mut v = minimal();
    v["features_info"]["float_features"][0]["nan_value_treatment"] = json!("SomeFutureTreatment");
    assert_invalid_model(&text(&v), "nan_value_treatment");
    let mut v = minimal();
    v["features_info"]["float_features"][0]["nan_value_treatment"] = json!(42);
    assert_invalid_model(&text(&v), "nan_value_treatment");
    let mut v = minimal();
    v["features_info"]["float_features"][0]["nan_value_treatment"] = json!(null);
    assert_invalid_model(&text(&v), "nan_value_treatment");
}

#[test]
fn objective_guards_are_invalid_model() {
    // model_info / params / loss_function must be present objects
    let mut v = minimal();
    v.as_object_mut()
        .expect("root is an object")
        .remove("model_info");
    assert_invalid_model(&text(&v), "model_info");
    let mut v = minimal();
    v["model_info"]
        .as_object_mut()
        .expect("model_info is an object")
        .remove("params");
    assert_invalid_model(&text(&v), "params");
    let mut v = minimal();
    v["model_info"]["params"]
        .as_object_mut()
        .expect("params is an object")
        .remove("loss_function");
    assert_invalid_model(&text(&v), "loss_function");

    // unsupported loss_function.type values
    for loss_type in ["Quantile", "MultiClassOneVsAll", "PairLogit"] {
        let mut v = minimal();
        v["model_info"]["params"]["loss_function"]["type"] = json!(loss_type);
        assert_invalid_model(&text(&v), "unsupported");
    }

    // loss_function.type missing / not a string
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]
        .as_object_mut()
        .expect("loss_function is an object")
        .remove("type");
    assert_invalid_model(&text(&v), "loss_function.type");
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!(42);
    assert_invalid_model(&text(&v), "loss_function.type");

    // Logloss: missing class_params / class_params not an object /
    // class_names missing / not an array / wrong arity (1 and 3)
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("Logloss");
    assert_invalid_model(&text(&v), "class_params");
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("Logloss");
    v["model_info"]["class_params"] = json!("nope");
    assert_invalid_model(&text(&v), "must be an object");
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("Logloss");
    v["model_info"]["class_params"] = json!({});
    assert_invalid_model(&text(&v), "class_names");
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("Logloss");
    v["model_info"]["class_params"] = json!({"class_names": "ab"});
    assert_invalid_model(&text(&v), "must be an array");
    for names in [["only"].as_slice(), ["no", "yes", "maybe"].as_slice()] {
        let mut v = minimal();
        v["model_info"]["params"]["loss_function"]["type"] = json!("Logloss");
        v["model_info"]["class_params"] = json!({ "class_names": names });
        assert_invalid_model(&text(&v), "exactly 2");
    }

    // MultiClass: missing class_params / class_names too short
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("MultiClass");
    assert_invalid_model(&text(&v), "class_params");
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("MultiClass");
    v["model_info"]["class_params"] = json!({"class_names": ["only"]});
    assert_invalid_model(&text(&v), "at least 2");

    // Positive control: MultiClass with exactly 2 class names is valid and
    // softmaxes over 2 outputs.
    let mut v = minimal();
    v["model_info"]["params"]["loss_function"]["type"] = json!("MultiClass");
    v["model_info"]["class_params"] = json!({"class_names": ["neg", "pos"]});
    v["oblivious_trees"][0]["leaf_values"] = json!([-1.0, 0.5, 1.0, 2.0]);
    v["scale_and_bias"] = json!([1, [0.0, 0.0]]);
    let model = Model::from_str(&text(&v)).expect("MultiClass with 2 class names is valid");
    assert_eq!(model.num_classes(), 2);
    let out = Predictor::new(&model)
        .predict_one_multi(&[1.0])
        .expect("multiclass prediction");
    assert_eq!(out.len(), 2);
    assert!(
        (out.iter().sum::<f64>() - 1.0).abs() < 1e-12,
        "softmax must sum to 1, got {out:?}"
    );
}

#[test]
fn tree_guards_are_invalid_model() {
    // tree entry not an object
    let mut v = minimal();
    v["oblivious_trees"] = json!([42]);
    assert_invalid_model(&text(&v), "must be an object");

    // splits: missing / not an array / entry not an object
    let mut v = minimal();
    v["oblivious_trees"][0]
        .as_object_mut()
        .expect("tree is an object")
        .remove("splits");
    assert_invalid_model(&text(&v), "splits");
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"] = json!("nope");
    assert_invalid_model(&text(&v), "must be an array");
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"] = json!([42]);
    assert_invalid_model(&text(&v), "must be an object");

    // split_type: missing / OneHotFeature / unknown string
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"][0]
        .as_object_mut()
        .expect("split is an object")
        .remove("split_type");
    assert_invalid_model(&text(&v), "split_type");
    for split_type in ["OneHotFeature", "SomeFutureSplitType"] {
        let mut v = minimal();
        v["oblivious_trees"][0]["splits"][0]["split_type"] = json!(split_type);
        assert_invalid_model(&text(&v), "split_type");
    }

    // float_feature_index: missing / out of range
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"][0]
        .as_object_mut()
        .expect("split is an object")
        .remove("float_feature_index");
    assert_invalid_model(&text(&v), "float_feature_index");
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"][0]["float_feature_index"] = json!(1);
    assert_invalid_model(&text(&v), "out of range");

    // border: missing / non-number
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"][0]
        .as_object_mut()
        .expect("split is an object")
        .remove("border");
    assert_invalid_model(&text(&v), "border");
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"][0]["border"] = json!("0.5");
    assert_invalid_model(&text(&v), "must be a number");

    // leaf_values: missing / not an array / wrong length / non-number entries
    let mut v = minimal();
    v["oblivious_trees"][0]
        .as_object_mut()
        .expect("tree is an object")
        .remove("leaf_values");
    assert_invalid_model(&text(&v), "leaf_values");
    let mut v = minimal();
    v["oblivious_trees"][0]["leaf_values"] = json!("nope");
    assert_invalid_model(&text(&v), "must be an array");
    let mut v = minimal();
    v["oblivious_trees"][0]["leaf_values"] = json!([-1.0]);
    assert_invalid_model(&text(&v), "leaf_values has length");
    let mut v = minimal();
    v["oblivious_trees"][0]["leaf_values"] = json!(["x", 0.0]);
    assert_invalid_model(&text(&v), "must be a number");
    let mut v = minimal();
    v["oblivious_trees"][0]["leaf_values"] = json!([null, 0.0]);
    assert_invalid_model(&text(&v), "must be a number");

    // absurd depth: 200 splits overflow the 2^depth leaf-count arithmetic
    let mut v = minimal();
    let splits: Vec<Value> = (0..200)
        .map(|_| json!({"border": 0.5, "float_feature_index": 0, "split_type": "FloatFeature"}))
        .collect();
    v["oblivious_trees"][0]["splits"] = json!(splits);
    assert_invalid_model(&text(&v), "overflows");

    // Positive controls: a depth-0 tree is a constant model, and leaf values
    // are f64 (only borders must be f32-representable), so 0.1 is legal.
    let mut v = minimal();
    v["oblivious_trees"][0]["splits"] = json!([]);
    v["oblivious_trees"][0]["leaf_values"] = json!([7.0]);
    let model = Model::from_str(&text(&v)).expect("depth-0 constant tree is valid");
    assert_eq!(Predictor::new(&model).predict_one(&[123.0]).unwrap(), 7.0);

    let mut v = minimal();
    v["oblivious_trees"][0]["leaf_values"] = json!([0.1, 2.0]);
    let model = Model::from_str(&text(&v)).expect("f64 leaf values are valid");
    assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), 0.1);
}

#[test]
fn non_finite_float_literals_are_invalid_model() {
    // Sanity: the template with finite values parses.
    let sane = raw_model("[0.5]", "0.5", "[-1.0, 2.0]", "[1, [0.0]]");
    assert!(
        Model::from_str(&sane).is_ok(),
        "raw template model must be valid"
    );

    // `1e999` / `1e400` parse to +inf (or are refused outright); every
    // placement - feature borders, split borders, leaf values, scale - must
    // end in a structured InvalidModel, never a panic.
    assert_non_finite_rejected(&raw_model("[1e999]", "0.5", "[-1.0, 2.0]", "[1, [0.0]]"));
    assert_non_finite_rejected(&raw_model("[0.5]", "1e400", "[-1.0, 2.0]", "[1, [0.0]]"));
    assert_non_finite_rejected(&raw_model("[0.5]", "0.5", "[-1.0, 1e999]", "[1, [0.0]]"));
    assert_non_finite_rejected(&raw_model("[0.5]", "0.5", "[-1.0, 2.0]", "[1e999, [0.0]]"));
}

#[test]
fn scale_and_bias_guards_are_invalid_model() {
    // Positive control: missing scale_and_bias falls back to scale 1 / bias 0.
    let mut v = minimal();
    v.as_object_mut()
        .expect("root is an object")
        .remove("scale_and_bias");
    let model = Model::from_str(&text(&v)).expect("missing scale_and_bias uses defaults");
    assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), -1.0);

    // not an array / wrong arity (1 and 3 elements)
    let mut v = minimal();
    v["scale_and_bias"] = json!("nope");
    assert_invalid_model(&text(&v), "scale_and_bias");
    let mut v = minimal();
    v["scale_and_bias"] = json!([1]);
    assert_invalid_model(&text(&v), "scale_and_bias");
    let mut v = minimal();
    v["scale_and_bias"] = json!([1, [0.0], 2]);
    assert_invalid_model(&text(&v), "scale_and_bias");

    // scale: string / null / array
    for bad in [json!("1"), json!(null), json!([1])] {
        let mut v = minimal();
        v["scale_and_bias"] = json!([bad, [0.0]]);
        assert_invalid_model(&text(&v), "scale_and_bias");
    }

    // bias: not an array / non-number entry
    let mut v = minimal();
    v["scale_and_bias"] = json!([1, "nope"]);
    assert_invalid_model(&text(&v), "scale_and_bias");
    let mut v = minimal();
    v["scale_and_bias"] = json!([1, ["x"]]);
    assert_invalid_model(&text(&v), "scale_and_bias");
}

// ---------------------------------------------------------------------------
// 5. Absurd nesting must hit serde_json's recursion limit, not the stack
// ---------------------------------------------------------------------------

#[test]
fn deeply_nested_json_is_rejected_without_overflow() {
    for depth in [129usize, 200, 5000] {
        let raw = "[".repeat(depth) + &"]".repeat(depth);
        match Model::from_str(&raw) {
            Err(Error::InvalidModel(msg)) => assert!(!msg.is_empty()),
            other => panic!("nesting depth {depth}: expected InvalidModel, got {other:?}"),
        }
    }
    // Unclosed deep nesting likewise.
    let raw = "[".repeat(5000);
    match Model::from_str(&raw) {
        Err(Error::InvalidModel(_)) => {}
        other => panic!("unclosed deep nesting: expected InvalidModel, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 6. Prediction-input hardening on the real fixture models
// ---------------------------------------------------------------------------

#[test]
fn wrong_row_widths_mention_both_counts() {
    let model = fixture_model("reg");
    let width = model.num_features();
    assert!(width > 1, "reg fixture width: {width}");
    let predictor = Predictor::new(&model);
    let expected = width.to_string();

    let short = vec![0.0; width - 1];
    let long = vec![0.0; width + 1];
    let empty: Vec<f64> = Vec::new();
    for (label, row) in [("short", &short), ("long", &long), ("empty", &empty)] {
        let got = row.len().to_string();
        match predictor.predict_one(row) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "{label}: {msg}");
                assert!(msg.contains(&got), "{label}: missing observed count: {msg}");
                assert!(
                    msg.contains(&expected),
                    "{label}: missing expected count: {msg}"
                );
            }
            other => panic!("{label} row: expected InvalidInput, got {other:?}"),
        }
        match predictor.predict_one_multi(row) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "{label}: {msg}");
                assert!(msg.contains(&got), "{label}: missing observed count: {msg}");
            }
            other => panic!("{label} multi row: expected InvalidInput, got {other:?}"),
        }
    }

    // A batch aborts with InvalidInput on the first malformed row; a
    // well-formed batch of the same shape still predicts.
    let good = vec![0.0; width];
    let bad_last: Vec<&[f64]> = vec![&good, &good, &short];
    assert!(matches!(
        predictor.predict_batch(&bad_last),
        Err(Error::InvalidInput(_))
    ));
    let bad_first: Vec<&[f64]> = vec![&empty, &good];
    assert!(matches!(
        predictor.predict_batch(&bad_first),
        Err(Error::InvalidInput(_))
    ));
    let good_batch: Vec<&[f64]> = vec![&good, &good];
    assert_eq!(predictor.predict_batch(&good_batch).unwrap().len(), 2);
}

#[test]
fn multiclass_fixture_rejects_the_scalar_predict_path() {
    let model = fixture_model("multiclass");
    assert_eq!(model.objective(), "MultiClass");
    assert_eq!(model.num_classes(), 3);
    let predictor = Predictor::new(&model);

    match predictor.predict_one(&[0.0, 0.0, 0.0]) {
        Err(Error::InvalidInput(msg)) => {
            assert!(msg.contains("predict_one_multi"), "{msg}");
        }
        other => {
            panic!("expected InvalidInput for scalar predict on a multiclass model, got {other:?}")
        }
    }

    let out = predictor
        .predict_one_multi(&[0.0, 0.0, 0.0])
        .expect("multiclass row of the right width");
    assert_eq!(out.len(), 3);
    assert!(
        (out.iter().sum::<f64>() - 1.0).abs() < 1e-6,
        "softmax must sum to 1, got {out:?}"
    );
}

// ---------------------------------------------------------------------------
// 7. Forward compatibility: unknown fields are ignored
// ---------------------------------------------------------------------------

#[test]
fn unknown_fields_are_forward_compatible() {
    let base_text = fixture_text("reg");
    let mut v = fixture_value("reg");
    v["unknown_top_level"] = json!({"added_in": "some_future_version"});
    v["features_info"]["future_info"] = json!(null);
    v["features_info"]["float_features"][0]["future_feature_field"] = json!(true);
    v["model_info"]["future_metadata"] = json!("anything");
    v["oblivious_trees"][0]
        .as_object_mut()
        .expect("tree is an object")
        .insert("future_leaf_field".to_string(), json!([1, 2, 3]));
    v["oblivious_trees"][0]["splits"][0]
        .as_object_mut()
        .expect("split is an object")
        .insert("future_split_field".to_string(), json!(7));

    let hardened = Model::from_str(&text(&v))
        .expect("extra unknown fields must be ignored (forward compatibility)");
    let reference = Model::from_str(&base_text).expect("reference fixture model");
    assert_eq!(hardened.num_features(), reference.num_features());
    assert_eq!(hardened.num_classes(), reference.num_classes());
    assert_eq!(hardened.num_trees(), reference.num_trees());
    assert_eq!(hardened.objective(), reference.objective());

    let a = Predictor::new(&reference);
    let b = Predictor::new(&hardened);
    let rows: [Vec<f64>; 3] = [
        vec![0.0, 0.0, 0.0],
        vec![1.5, -2.0, 0.5],
        vec![f64::NAN, 1.0, f64::INFINITY],
    ];
    for row in &rows {
        assert_eq!(
            b.predict_one(row).unwrap(),
            a.predict_one(row).unwrap(),
            "predictions must be identical for row {row:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. File loading keeps the Io error variant
// ---------------------------------------------------------------------------

#[test]
fn missing_model_file_is_an_io_error() {
    match Model::from_file("catboost-infer-hardening-no-such-file.json") {
        Err(Error::Io(_)) => {}
        other => panic!("expected Io error for a missing file, got {other:?}"),
    }
}
