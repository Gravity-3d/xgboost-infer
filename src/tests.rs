//! Unit tests for parsing, validation and prediction semantics.

use serde_json::{json, Value};

use crate::{Error, Model, Predictor};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn base_model(
    objective: &str,
    num_feature: u32,
    num_class: u32,
    base_score: &str,
    trees: Vec<Value>,
    tree_info: Option<Value>,
) -> Value {
    let num_trees = trees.len().to_string();
    let mut model = json!({
        "gbtree_model_param": {"num_parallel_tree": "1", "num_trees": num_trees},
        "iteration_indptr": [0],
        "trees": trees,
    });
    if let Some(info) = tree_info {
        model["tree_info"] = info;
    }
    json!({
        "learner": {
            "attributes": {},
            "feature_names": [],
            "feature_types": [],
            "learner_model_param": {
                "base_score": base_score,
                "boost_from_average": "0",
                "num_class": num_class.to_string(),
                "num_feature": num_feature.to_string(),
                "num_target": "1",
            },
            "objective": {"name": objective},
            "gradient_booster": {"name": "gbtree", "model": model},
        },
        "version": [3, 2, 0],
    })
}

/// Node 0 splits feature 0 at 0.5; left leaf (node 1) = -1.0, right leaf
/// (node 2) = 2.0; missing values go left.
fn one_split_tree() -> Value {
    json!({
        "left_children": [1, -1, -1],
        "right_children": [2, -1, -1],
        "default_left": [1, 0, 0],
        "split_indices": [0, 0, 0],
        "split_conditions": [0.5, -1.0, 2.0],
        "split_type": [0, 0, 0],
        "tree_param": {
            "num_deleted": "0",
            "num_feature": "2",
            "num_nodes": "3",
            "size_leaf_vector": "0",
        },
    })
}

/// Single-node tree whose root is a leaf with the given value.
fn leaf_tree(value: f64) -> Value {
    json!({
        "left_children": [-1],
        "right_children": [-1],
        "default_left": [0],
        "split_indices": [0],
        "split_conditions": [value],
        "split_type": [0],
        "tree_param": {
            "num_deleted": "0",
            "num_feature": "1",
            "num_nodes": "1",
            "size_leaf_vector": "0",
        },
    })
}

fn parse_value(value: &Value) -> Model {
    Model::from_json(&value.to_string()).expect("model should parse")
}

fn parse_err(value: &Value) -> String {
    match Model::from_json(&value.to_string()) {
        Err(Error::InvalidModel(msg)) => msg,
        other => panic!("expected InvalidModel, got {other:?}"),
    }
}

fn expect_invalid_model(value: &Value, needle: &str) {
    let msg = parse_err(value);
    assert!(
        msg.contains(needle),
        "expected InvalidModel message containing {needle:?}, got {msg:?}"
    );
}

fn remove_field(mut value: Value, path: &[&str]) -> Value {
    let mut cursor = &mut value;
    for key in &path[..path.len() - 1] {
        cursor = cursor
            .get_mut(*key)
            .unwrap_or_else(|| panic!("missing path segment {key}"));
    }
    cursor
        .as_object_mut()
        .expect("object parent")
        .remove(path[path.len() - 1]);
    value
}

fn remove_tree_field(mut value: Value, field: &str) -> Value {
    value["learner"]["gradient_booster"]["model"]["trees"][0]
        .as_object_mut()
        .expect("tree object")
        .remove(field);
    value
}

fn assert_close(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12,
        "got {got}, want {want} (diff {})",
        (got - want).abs()
    );
}

fn assert_slice_close(got: &[f64], want: &[f64]) {
    assert_eq!(
        got.len(),
        want.len(),
        "length mismatch: {got:?} vs {want:?}"
    );
    for (g, w) in got.iter().zip(want.iter()) {
        assert_close(*g, *w);
    }
}

fn softmax_ref(margins: &[f64]) -> Vec<f64> {
    let max = margins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = margins.iter().map(|m| (m - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

const MINIMAL_EXAMPLE: &str = r#"{"learner":{"learner_model_param":{"base_score":"[0.5]","num_class":"0","num_feature":"2"},"objective":{"name":"reg:squarederror"},"gradient_booster":{"name":"gbtree","model":{"tree_info":[0],"trees":[{"left_children":[1,-1,-1],"right_children":[2,-1,-1],"default_left":[1,0,0],"split_indices":[0,0,0],"split_conditions":[0.5,-1.0,2.0],"split_type":[0,0,0],"tree_param":{"num_nodes":"3"}}]}}},"version":[3,2,0]}"#;

// ---------------------------------------------------------------------------
// Minimal example and accessors
// ---------------------------------------------------------------------------

#[test]
fn minimal_example_from_brief() {
    let model = Model::from_json(MINIMAL_EXAMPLE).expect("minimal example parses");
    assert_eq!(model.num_features(), 2);
    assert_eq!(model.num_classes(), 0);
    assert_eq!(model.objective(), "reg:squarederror");

    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.25, 0.0]).unwrap(), -0.5);
    assert_eq!(predictor.predict_one(&[f64::NAN, 0.0]).unwrap(), -0.5);
    assert_eq!(predictor.predict_one(&[0.75, 0.0]).unwrap(), 2.5);
    assert_eq!(
        predictor.predict_one_multi(&[0.25, 0.0]).unwrap(),
        vec![-0.5]
    );
}

// ---------------------------------------------------------------------------
// Tree-walk semantics
// ---------------------------------------------------------------------------

#[test]
fn nan_routing_follows_default_left() {
    // default_left = 0 -> NaN goes right (leaf 2.0).
    let mut tree_right = one_split_tree();
    tree_right["default_left"] = json!([0, 0, 0]);
    let model = parse_value(&base_model(
        "reg:squarederror",
        2,
        0,
        "[0.0]",
        vec![tree_right],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[f64::NAN, 1.0]).unwrap(), 2.0);
    // NaN in an untested feature is irrelevant.
    assert_eq!(predictor.predict_one(&[0.25, f64::NAN]).unwrap(), -1.0);

    // default_left = 1 -> NaN goes left (leaf -1.0).
    let tree_left = one_split_tree();
    let model = parse_value(&base_model(
        "reg:squarederror",
        2,
        0,
        "[0.0]",
        vec![tree_left],
        None,
    ));
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[f64::NAN, 0.0]).unwrap(), -1.0);
}

#[test]
fn infinities_are_compared_normally() {
    let model = parse_value(&base_model(
        "reg:squarederror",
        2,
        0,
        "[0.0]",
        vec![one_split_tree()],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    assert_eq!(
        predictor.predict_one(&[f64::NEG_INFINITY, 0.0]).unwrap(),
        -1.0
    );
    assert_eq!(predictor.predict_one(&[f64::INFINITY, 0.0]).unwrap(), 2.0);
}

#[test]
fn threshold_equality_goes_right() {
    let model = parse_value(&base_model(
        "reg:squarederror",
        2,
        0,
        "[0.0]",
        vec![one_split_tree()],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    // Strict less-than: equality goes right.
    assert_eq!(predictor.predict_one(&[0.5, 0.0]).unwrap(), 2.0);
    // Just below the quantized threshold goes left.
    assert_eq!(predictor.predict_one(&[0.49, 0.0]).unwrap(), -1.0);
}

#[test]
fn inputs_and_thresholds_are_f32_quantized() {
    // Threshold 0.1 quantizes to 0.1_f32 = 0.10000000149011612. The input
    // 0.0999999999999 is strictly below 0.1 in f64, but rounds to the same
    // f32, so after quantization the comparison is equal -> right leaf.
    let tree = json!({
        "left_children": [1, -1, -1],
        "right_children": [2, -1, -1],
        "default_left": [0, 0, 0],
        "split_indices": [0, 0, 0],
        "split_conditions": [0.1, -1.0, 2.0],
        "split_type": [0, 0, 0],
        "tree_param": {"num_nodes": "3", "num_feature": "1", "size_leaf_vector": "0"},
    });
    let model = parse_value(&base_model(
        "reg:squarederror",
        1,
        0,
        "[0.0]",
        vec![tree],
        None,
    ));
    let predictor = Predictor::new(&model);
    // 0.0999999999999 is strictly below 0.1 in f64 but rounds to the same f32.
    assert_eq!((0.0999999999999_f64 as f32) as f64, (0.1_f64 as f32) as f64);
    assert_eq!(
        predictor.predict_one(&[0.0999999999999]).unwrap(),
        2.0,
        "quantized input equals quantized threshold, so equality goes right"
    );
    // Clearly below the threshold still goes left.
    assert_eq!(predictor.predict_one(&[0.099]).unwrap(), -1.0);
}

#[test]
fn leaf_values_are_f32_quantized() {
    let model = parse_value(&base_model(
        "reg:squarederror",
        1,
        0,
        "[0.0]",
        vec![leaf_tree(0.1)],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    let got = predictor.predict_one(&[0.0]).unwrap();
    assert_eq!(got, 0.1_f32 as f64);
    assert_ne!(got, 0.1_f64);
}

#[test]
fn missing_optional_tree_fields_default() {
    // No split_type, no tree_param, no tree_info -> numerical split, class 0.
    let tree = json!({
        "left_children": [1, -1, -1],
        "right_children": [2, -1, -1],
        "default_left": [0, 0, 0],
        "split_indices": [0, 0, 0],
        "split_conditions": [0.5, -1.0, 2.0],
    });
    let model = parse_value(&base_model(
        "reg:squarederror",
        1,
        0,
        "[0.5]",
        vec![tree],
        None,
    ));
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.25]).unwrap(), -0.5);
    assert_eq!(predictor.predict_one(&[0.75]).unwrap(), 2.5);
}

// ---------------------------------------------------------------------------
// Base scores and objectives
// ---------------------------------------------------------------------------

#[test]
fn reg_base_score_bracketed_and_legacy_plain() {
    let bracketed = parse_value(&base_model("reg:squarederror", 1, 0, "[0.5]", vec![], None));
    let legacy = parse_value(&base_model("reg:squarederror", 1, 0, "0.5", vec![], None));
    let scientific = parse_value(&base_model(
        "reg:squarederror",
        1,
        0,
        "[2.75E-1]",
        vec![],
        None,
    ));
    assert_close(Predictor::new(&bracketed).predict_one(&[1.0]).unwrap(), 0.5);
    assert_close(Predictor::new(&legacy).predict_one(&[1.0]).unwrap(), 0.5);
    assert_close(
        Predictor::new(&scientific).predict_one(&[1.0]).unwrap(),
        0.275,
    );
}

#[test]
fn zero_tree_models_are_legal() {
    for base in ["0.5", "[0.5]", "[-2.25]"] {
        let model = parse_value(&base_model(
            "reg:squarederror",
            2,
            0,
            base,
            vec![],
            Some(json!([])),
        ));
        let expected: f64 = match base {
            "0.5" | "[0.5]" => 0.5,
            _ => -2.25,
        };
        assert_close(
            Predictor::new(&model).predict_one(&[1.0, 2.0]).unwrap(),
            expected,
        );
    }

    // Empty trees array with tree_info omitted.
    let model = parse_value(&base_model("binary:logistic", 1, 0, "[0.25]", vec![], None));
    assert_close(
        Predictor::new(&model).predict_one_multi(&[0.0]).unwrap()[0],
        0.25,
    );
}

#[test]
fn binary_logistic_uses_logit_of_base_score() {
    for b in [0.25_f64, 0.5, 0.8] {
        let model = parse_value(&base_model(
            "binary:logistic",
            1,
            0,
            &format!("[{b}]"),
            vec![],
            None,
        ));
        let predictor = Predictor::new(&model);
        // Zero trees -> sigmoid(logit(b)) == b.
        assert_close(predictor.predict_one(&[0.0]).unwrap(), b);
    }

    // base 0.5 -> margin 0; one split tree -> margin -1 on left -> sigmoid(-1).
    let model = parse_value(&base_model(
        "binary:logistic",
        2,
        0,
        "[5.25E-1]",
        vec![one_split_tree()],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    let base_margin = (0.525_f64 / (1.0 - 0.525)).ln();
    let want_left = 1.0 / (1.0 + (-(base_margin - 1.0)).exp());
    let want_right = 1.0 / (1.0 + (-(base_margin + 2.0)).exp());
    assert_close(predictor.predict_one(&[0.25, 0.0]).unwrap(), want_left);
    assert_close(predictor.predict_one(&[0.75, 0.0]).unwrap(), want_right);
}

#[test]
fn binary_logistic_rejects_invalid_base_score() {
    for base in ["0", "1", "[-0.2]", "[1.5]", "[0.0]"] {
        let model = base_model("binary:logistic", 1, 0, base, vec![], None);
        expect_invalid_model(&model, "base_score");
    }
}

#[test]
fn softprob_broadcasts_single_base_score() {
    let model = parse_value(&base_model(
        "multi:softprob",
        2,
        3,
        "[0.5]",
        vec![],
        Some(json!([])),
    ));
    assert_eq!(model.num_classes(), 3);
    assert_eq!(model.objective(), "multi:softprob");
    let out = Predictor::new(&model)
        .predict_one_multi(&[1.0, 2.0])
        .unwrap();
    assert_slice_close(&out, &softmax_ref(&[0.5, 0.5, 0.5]));
    assert_slice_close(&out, &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
}

#[test]
fn softprob_vector_base_score_is_raw_margin() {
    let model = parse_value(&base_model(
        "multi:softprob",
        2,
        3,
        "[0.1,0.2,0.3]",
        vec![],
        Some(json!([])),
    ));
    let predictor = Predictor::new(&model);
    let out = predictor.predict_one_multi(&[0.0, 0.0]).unwrap();
    assert_slice_close(&out, &softmax_ref(&[0.1, 0.2, 0.3]));

    // Negative base margins are accepted verbatim (no logit transform).
    let model = parse_value(&base_model(
        "multi:softprob",
        1,
        2,
        "[-1.5,0.5]",
        vec![],
        None,
    ));
    let out = Predictor::new(&model).predict_one_multi(&[0.0]).unwrap();
    assert_slice_close(&out, &softmax_ref(&[-1.5, 0.5]));
}

#[test]
fn softprob_sums_trees_per_class() {
    // Classes: tree0 -> class 0 (+1.0), tree1 -> class 1 (+2.0),
    // tree2 -> class 0 (+0.5). Base [0.25, -0.25] -> margins [1.75, 1.75].
    let model = parse_value(&base_model(
        "multi:softprob",
        1,
        2,
        "[0.25,-0.25]",
        vec![leaf_tree(1.0), leaf_tree(2.0), leaf_tree(0.5)],
        Some(json!([0, 1, 0])),
    ));
    assert_eq!(model.num_classes(), 2);
    let out = Predictor::new(&model).predict_one_multi(&[0.0]).unwrap();
    assert_slice_close(&out, &softmax_ref(&[1.75, 1.75]));
    assert_slice_close(&out, &[0.5, 0.5]);

    // Without tree_info every tree belongs to class 0.
    let model = parse_value(&base_model(
        "multi:softprob",
        1,
        2,
        "[0.0,0.0]",
        vec![leaf_tree(1.0), leaf_tree(2.0)],
        None,
    ));
    let out = Predictor::new(&model).predict_one_multi(&[0.0]).unwrap();
    assert_slice_close(&out, &softmax_ref(&[3.0, 0.0]));
}

#[test]
fn softprob_validation_errors() {
    // num_class < 2
    expect_invalid_model(
        &base_model("multi:softprob", 1, 1, "[0.0]", vec![], None),
        "num_class",
    );
    expect_invalid_model(
        &base_model("multi:softprob", 1, 0, "[0.0]", vec![], None),
        "num_class",
    );
    // tree_info entry >= num_class
    expect_invalid_model(
        &base_model(
            "multi:softprob",
            1,
            2,
            "[0.0]",
            vec![leaf_tree(1.0), leaf_tree(1.0)],
            Some(json!([0, 2])),
        ),
        "tree_info",
    );
    // base_score vector length neither 1 nor num_class
    expect_invalid_model(
        &base_model("multi:softprob", 1, 3, "[0.1,0.2]", vec![], None),
        "base_score",
    );
}

#[test]
fn unsupported_objective_is_rejected() {
    expect_invalid_model(
        &base_model("reg:logistic", 1, 0, "[0.0]", vec![], None),
        "unsupported objective",
    );
    expect_invalid_model(
        &base_model("count:poisson", 1, 0, "[0.0]", vec![], None),
        "unsupported objective",
    );
}

// ---------------------------------------------------------------------------
// Batch API
// ---------------------------------------------------------------------------

#[test]
fn predict_batch_matches_single_predictions() {
    let model = parse_value(&base_model(
        "reg:squarederror",
        2,
        0,
        "[0.5]",
        vec![one_split_tree()],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    let r0 = [0.25, 0.0];
    let r1 = [0.75, 0.0];
    let out = predictor.predict_batch(&[&r0, &r1]).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0], vec![-0.5]);
    assert_eq!(out[1], vec![2.5]);

    // Empty batch is legal.
    let empty: Vec<&[f64]> = Vec::new();
    assert!(predictor.predict_batch(&empty).unwrap().is_empty());
}

#[test]
fn predict_batch_softprob_shape() {
    let model = parse_value(&base_model(
        "multi:softprob",
        1,
        2,
        "[0.0,0.0]",
        vec![leaf_tree(1.0), leaf_tree(0.0)],
        Some(json!([0, 1])),
    ));
    let predictor = Predictor::new(&model);
    let row = [0.0];
    let out = predictor.predict_batch(&[&row, &row]).unwrap();
    assert_eq!(out.len(), 2);
    for probs in &out {
        assert_eq!(probs.len(), 2);
        assert_slice_close(probs, &softmax_ref(&[1.0, 0.0]));
    }
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

#[test]
fn wrong_row_length_returns_invalid_input() {
    let model = parse_value(&base_model(
        "reg:squarederror",
        2,
        0,
        "[0.0]",
        vec![one_split_tree()],
        Some(json!([0])),
    ));
    let predictor = Predictor::new(&model);
    for bad in [vec![0.0], vec![0.0, 0.0, 0.0], vec![]] {
        match predictor.predict_one(&bad) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "unexpected message: {msg}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        match predictor.predict_one_multi(&bad) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "unexpected message: {msg}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
    // Batch fails as soon as one row is malformed.
    let good = [0.25, 0.0];
    let bad = [0.25];
    match predictor.predict_batch(&[&good, &bad]) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature")),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn softprob_scalar_predict_is_rejected() {
    let model = parse_value(&base_model("multi:softprob", 1, 2, "[0.0]", vec![], None));
    let predictor = Predictor::new(&model);
    match predictor.predict_one(&[0.0]) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("multi:softprob")),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn from_file_reports_io_errors() {
    let err = Model::from_file("definitely/not/a/real/model.json").unwrap_err();
    assert!(
        matches!(err, Error::Io(_)),
        "expected Io error, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Model validation / rejection
// ---------------------------------------------------------------------------

#[test]
fn rejects_non_gbtree_booster() {
    for booster in ["dart", "gblinear"] {
        let mut value = base_model("reg:squarederror", 1, 0, "[0.0]", vec![], None);
        value["learner"]["gradient_booster"]["name"] = json!(booster);
        expect_invalid_model(&value, "only gbtree is supported in v0.1");
    }
}

#[test]
fn rejects_categorical_splits() {
    let mut tree = one_split_tree();
    tree["split_type"] = json!([1, 0, 0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "categorical splits are not supported in v0.1");

    // Categorical flag on a leaf still rejects ("any split_type != 0 anywhere").
    let mut tree = one_split_tree();
    tree["split_type"] = json!([0, 0, 1]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "categorical splits are not supported in v0.1");
}

#[test]
fn rejects_malformed_json() {
    for raw in ["", "{", "not json", "{\"learner\": }", "[]"] {
        match Model::from_json(raw) {
            Err(Error::InvalidModel(msg)) => {
                assert!(!msg.is_empty(), "empty error message for {raw:?}");
            }
            other => panic!("expected InvalidModel for {raw:?}, got {other:?}"),
        }
    }
    match Model::from_json("{") {
        Err(Error::InvalidModel(msg)) => assert!(msg.contains("malformed JSON")),
        other => panic!("expected InvalidModel, got {other:?}"),
    }
}

#[test]
fn rejects_missing_required_fields() {
    let sample = base_model(
        "reg:squarederror",
        2,
        0,
        "[0.5]",
        vec![one_split_tree()],
        Some(json!([0])),
    );

    for (path, needle) in [
        (vec!["learner"], "learner"),
        (
            vec!["learner", "learner_model_param"],
            "learner_model_param",
        ),
        (
            vec!["learner", "learner_model_param", "base_score"],
            "base_score",
        ),
        (
            vec!["learner", "learner_model_param", "num_feature"],
            "num_feature",
        ),
        (vec!["learner", "objective"], "objective"),
        (vec!["learner", "objective", "name"], "name"),
        (vec!["learner", "gradient_booster"], "gradient_booster"),
        (
            vec!["learner", "gradient_booster", "name"],
            "gradient_booster.name",
        ),
        (vec!["learner", "gradient_booster", "model"], "model"),
        (
            vec!["learner", "gradient_booster", "model", "trees"],
            "trees",
        ),
    ] {
        let mutated = remove_field(sample.clone(), &path);
        expect_invalid_model(&mutated, needle);
    }

    for field in [
        "left_children",
        "right_children",
        "default_left",
        "split_indices",
        "split_conditions",
    ] {
        let mutated = remove_tree_field(sample.clone(), field);
        expect_invalid_model(&mutated, field);
    }
}

#[test]
fn rejects_wrong_param_types() {
    let mut value = base_model("reg:squarederror", 2, 0, "[0.5]", vec![], None);
    value["learner"]["learner_model_param"]["num_feature"] = json!("abc");
    expect_invalid_model(&value, "num_feature");

    let mut value = base_model("reg:squarederror", 2, 0, "[0.5]", vec![], None);
    value["learner"]["learner_model_param"]["num_feature"] = json!(0);
    expect_invalid_model(&value, "num_feature");

    let mut value = base_model("reg:squarederror", 2, 0, "[0.5]", vec![], None);
    value["learner"]["objective"]["name"] = json!(42);
    expect_invalid_model(&value, "learner.objective.name");

    let mut value = base_model("reg:squarederror", 2, 0, "[0.5]", vec![], None);
    value["learner"]["learner_model_param"]["base_score"] = json!("[abc]");
    expect_invalid_model(&value, "base_score");

    let mut value = base_model("reg:squarederror", 2, 0, "[0.5]", vec![], None);
    value["learner"]["learner_model_param"]["base_score"] = json!("[]");
    expect_invalid_model(&value, "base_score");
}

#[test]
fn rejects_malformed_base_score_forms() {
    for base in ["", "   ", "[]", "[", "abc", "[1.0", "[0.5]extra"] {
        let value = base_model("reg:squarederror", 1, 0, base, vec![], None);
        expect_invalid_model(&value, "base_score");
    }
    // Legacy plain form still parses.
    let value = base_model("reg:squarederror", 1, 0, "0.5", vec![], None);
    assert!(Model::from_json(&value.to_string()).is_ok());
}

#[test]
fn rejects_parallel_array_length_mismatch() {
    let mut tree = one_split_tree();
    tree["right_children"] = json!([2, -1]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "right_children");

    let mut tree = one_split_tree();
    tree["default_left"] = json!([1, 0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "default_left");

    let mut tree = one_split_tree();
    tree["split_indices"] = json!([0, 0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "split_indices");

    let mut tree = one_split_tree();
    tree["split_conditions"] = json!([0.5, -1.0, 2.0, 3.0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "split_conditions");

    let mut tree = one_split_tree();
    tree["split_type"] = json!([0, 0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "split_type");

    // Empty node arrays are rejected.
    let tree = json!({
        "left_children": [],
        "right_children": [],
        "default_left": [],
        "split_indices": [],
        "split_conditions": [],
    });
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "no nodes");

    // tree_info length must match trees.
    let value = base_model(
        "reg:squarederror",
        2,
        0,
        "[0.0]",
        vec![one_split_tree()],
        Some(json!([0, 0])),
    );
    expect_invalid_model(&value, "tree_info");

    // tree_param.num_nodes must match the actual array length.
    let mut tree = one_split_tree();
    tree["tree_param"]["num_nodes"] = json!("5");
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "num_nodes");
}

#[test]
fn rejects_split_index_out_of_range() {
    let mut tree = one_split_tree();
    tree["split_indices"] = json!([2, 0, 0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "num_feature");

    let mut tree = one_split_tree();
    tree["split_indices"] = json!([-1, 0, 0]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "negative");

    assert!(Model::from_json(MINIMAL_EXAMPLE).is_ok());
}

#[test]
fn rejects_bad_child_references() {
    // Child id beyond node count.
    let mut tree = one_split_tree();
    tree["right_children"] = json!([9, -1, -1]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "out of range");

    // Negative child id other than -1.
    let mut tree = one_split_tree();
    tree["left_children"] = json!([-2, -1, -1]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "invalid child id");

    // Only one side is -1: not a leaf, not a valid internal node.
    let mut tree = one_split_tree();
    tree["right_children"] = json!([-1, -1, -1]);
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "only one child");

    // Cycle back to the root must be rejected (evaluation would not terminate).
    let tree = json!({
        "left_children": [1, 0, -1],
        "right_children": [2, 0, -1],
        "default_left": [0, 0, 0],
        "split_indices": [0, 0, 0],
        "split_conditions": [0.5, 0.5, 2.0],
        "split_type": [0, 0, 0],
    });
    let value = base_model("reg:squarederror", 1, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "cycle");
}

#[test]
fn rejects_vector_leaves() {
    let mut tree = one_split_tree();
    tree["tree_param"]["size_leaf_vector"] = json!("2");
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    expect_invalid_model(&value, "size_leaf_vector");

    // "0" and "1" (and missing tree_param) are accepted.
    for slv in [json!("0"), json!("1"), json!(0), json!(1)] {
        let mut tree = one_split_tree();
        tree["tree_param"]["size_leaf_vector"] = slv;
        let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
        assert!(Model::from_json(&value.to_string()).is_ok());
    }
    let mut tree = one_split_tree();
    tree.as_object_mut().unwrap().remove("tree_param");
    let value = base_model("reg:squarederror", 2, 0, "[0.0]", vec![tree], None);
    assert!(Model::from_json(&value.to_string()).is_ok());
}

#[test]
fn tolerates_unknown_fields_everywhere() {
    let mut value = base_model(
        "reg:squarederror",
        2,
        0,
        "[0.5]",
        vec![one_split_tree()],
        Some(json!([0])),
    );
    value["future_top_level"] = json!({"x": 1});
    value["learner"]["attributes"] = json!({"best_iteration": "3"});
    value["learner"]["feature_names"] = json!(["a", "b"]);
    value["learner"]["feature_types"] = json!(["float", "float"]);
    value["learner"]["objective"]["future_param"] = json!("whatever");
    value["learner"]["gradient_booster"]["future"] = json!([1, 2, 3]);
    value["learner"]["gradient_booster"]["model"]["future"] = json!(null);
    value["learner"]["gradient_booster"]["model"]["trees"][0]["future"] = json!(true);
    let model = Model::from_json(&value.to_string()).expect("unknown fields tolerated");
    assert_eq!(
        Predictor::new(&model).predict_one(&[0.25, 0.0]).unwrap(),
        -0.5
    );
}

#[test]
fn rejects_non_finite_base_score() {
    for base in ["inf", "[inf]", "[1.0,inf]", "NaN", "[NaN]", "[5.0E-1,-inf]"] {
        let value = base_model("reg:squarederror", 1, 0, base, vec![], None);
        expect_invalid_model(&value, "base_score");
    }
}
