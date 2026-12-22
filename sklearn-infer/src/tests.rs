use crate::model::PackedNode;
use crate::{ClassLabel, Error, Kind, Model, Predictor, Task};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

/// Envelope object for a model of `kind` with `n_features` inputs.
fn envelope(kind: &str, n_features: usize) -> Value {
    json!({
        "format": "sklearn-infer/1",
        "kind": kind,
        "n_features": n_features,
        "feature_names": null,
    })
}

/// TREE object from parallel arrays (values rows are `Vec<Vec<f64>>`).
#[allow(clippy::too_many_arguments)]
fn tree(
    left: &[i64],
    right: &[i64],
    feature: &[i64],
    threshold: &[f64],
    missing: &[bool],
    values: Vec<Vec<f64>>,
) -> Value {
    json!({
        "left": left,
        "right": right,
        "feature": feature,
        "threshold": threshold,
        "missing_go_to_left": missing,
        "values": values,
    })
}

/// A one-node constant tree with the given value row.
fn leaf_tree(values: Vec<f64>) -> Value {
    tree(&[-1], &[-1], &[-1], &[-2.0], &[false], vec![values])
}

/// A single-split tree on `feature` with threshold `threshold`.
#[allow(clippy::too_many_arguments)]
fn split_tree(
    feature: i64,
    threshold: f64,
    missing_left: bool,
    left_values: Vec<f64>,
    right_values: Vec<f64>,
) -> Value {
    tree(
        &[1, -1, -1],
        &[2, -1, -1],
        &[feature, -1, -1],
        &[threshold, -2.0, -2.0],
        &[missing_left, false, false],
        vec![vec![0.0; left_values.len()], left_values, right_values],
    )
}

fn parse(value: &Value) -> Model {
    Model::from_json(&value.to_string()).expect("valid test model")
}

fn assert_invalid_model(value: &Value, needle: &str) {
    let text = value.to_string();
    match Model::from_json(&text) {
        Err(Error::InvalidModel(msg)) => {
            assert!(msg.contains(needle), "want {needle:?} in message {msg:?}");
        }
        other => panic!("expected InvalidModel containing {needle:?}, got {other:?}"),
    }
}

fn expect_invalid_input<T: std::fmt::Debug>(result: Result<T, Error>, needle: &str) {
    match result {
        Err(Error::InvalidInput(msg)) => {
            assert!(msg.contains(needle), "want {needle:?} in message {msg:?}");
        }
        other => panic!("expected InvalidInput containing {needle:?}, got {other:?}"),
    }
}

fn dt_cls_json() -> Value {
    let mut model = envelope("decision_tree", 1);
    model["task"] = json!("classification");
    model["classes"] = json!([0, 1]);
    model["tree"] = split_tree(0, 0.5, false, vec![0.75, 0.25], vec![0.2, 0.8]);
    model
}

fn dt_reg_json() -> Value {
    let mut model = envelope("decision_tree", 1);
    model["task"] = json!("regression");
    model["tree"] = split_tree(0, 1.5, false, vec![2.5], vec![-3.0]);
    model
}

fn rf_cls_json() -> Value {
    let mut model = envelope("random_forest", 1);
    model["task"] = json!("classification");
    model["classes"] = json!([0, 1]);
    model["trees"] = json!([
        leaf_tree(vec![0.1, 0.9]),
        leaf_tree(vec![0.2, 0.8]),
        leaf_tree(vec![0.3, 0.7]),
    ]);
    model
}

fn rf_reg_json() -> Value {
    let mut model = envelope("random_forest", 1);
    model["task"] = json!("regression");
    model["trees"] = json!([
        split_tree(0, 0.0, false, vec![1.0], vec![3.0]),
        leaf_tree(vec![5.0]),
    ]);
    model
}

// ---------------------------------------------------------------------------
// Tree layout / routing
// ---------------------------------------------------------------------------

#[test]
fn packed_node_is_24_bytes() {
    assert_eq!(std::mem::size_of::<PackedNode>(), 24);
}

#[test]
fn decision_tree_classification_routing_and_proba() {
    let model = parse(&dt_cls_json());
    assert_eq!(model.kind(), Kind::DecisionTree);
    assert_eq!(model.task(), Some(Task::Classification));
    assert_eq!(model.num_features(), 1);
    assert_eq!(model.num_classes(), 2);
    assert_eq!(model.num_trees(), 1);
    let predictor = Predictor::new(&model);

    // Equality goes LEFT (x32 <= threshold).
    assert_eq!(
        predictor.predict_proba_one(&[0.5]).unwrap(),
        vec![0.75, 0.25]
    );
    assert_eq!(predictor.predict_one(&[0.5]).unwrap(), 0.0);
    assert_eq!(
        predictor.predict_proba_one(&[0.4999]).unwrap(),
        vec![0.75, 0.25]
    );
    // Strictly above goes RIGHT.
    assert_eq!(
        predictor.predict_proba_one(&[0.5001]).unwrap(),
        vec![0.2, 0.8]
    );
    assert_eq!(predictor.predict_one(&[0.5001]).unwrap(), 1.0);
    assert_eq!(
        predictor.predict_one_label(&[0.5]).unwrap(),
        ClassLabel::Number(serde_json::Number::from(0))
    );
}

#[test]
fn decision_tree_missing_go_to_left_and_tie_argmax() {
    // missing_go_to_left = true: NaN goes LEFT, even though x32 <= threshold
    // would send it RIGHT.
    let mut value = envelope("decision_tree", 1);
    value["task"] = json!("classification");
    value["classes"] = json!([10, 20]);
    value["tree"] = split_tree(0, 0.5, true, vec![0.5, 0.5], vec![0.25, 0.75]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    // NaN routes left; the leaf ties [0.5, 0.5], argmax-first picks class 0.
    assert_eq!(
        predictor.predict_proba_one(&[f64::NAN]).unwrap(),
        vec![0.5, 0.5]
    );
    assert_eq!(predictor.predict_one(&[f64::NAN]).unwrap(), 10.0);
    assert_eq!(predictor.predict_one(&[0.9]).unwrap(), 20.0);

    // missing_go_to_left = false: NaN goes RIGHT.
    let model = parse(&dt_cls_json());
    let predictor = Predictor::new(&model);
    assert_eq!(
        predictor.predict_proba_one(&[f64::NAN]).unwrap(),
        vec![0.2, 0.8]
    );
    assert_eq!(predictor.predict_one(&[f64::NAN]).unwrap(), 1.0);
}

#[test]
fn decision_tree_f32_input_cast_with_unquantized_threshold() {
    // Threshold 0.1 is f64: unquantized. Input 0.1 casts to x32 =
    // 0.10000000149011612 > 0.1, so it goes RIGHT even though the raw f64
    // 0.1 would satisfy 0.1 <= 0.1.
    assert!((0.1f64 as f32) as f64 > 0.1);
    let mut value = envelope("decision_tree", 1);
    value["task"] = json!("classification");
    value["classes"] = json!([0, 1]);
    value["tree"] = split_tree(0, 0.1, false, vec![1.0, 0.0], vec![0.0, 1.0]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_proba_one(&[0.1]).unwrap(), vec![0.0, 1.0]);

    // Threshold 0.30000000000000004 stays unquantized: 0.3 casts to
    // 0.30000001192092896 > 0.30000000000000004 -> RIGHT; an f32-rounded
    // threshold (0.30000001192092896) would route LEFT on equality.
    let mut value = envelope("decision_tree", 1);
    value["task"] = json!("classification");
    value["classes"] = json!([0, 1]);
    value["tree"] = split_tree(
        0,
        0.30000000000000004,
        false,
        vec![1.0, 0.0],
        vec![0.0, 1.0],
    );
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_proba_one(&[0.3]).unwrap(), vec![0.0, 1.0]);

    // Exact f32 tie still routes LEFT: 0.5 == 0.5.
    let mut value = envelope("decision_tree", 1);
    value["task"] = json!("classification");
    value["classes"] = json!([0, 1]);
    value["tree"] = split_tree(0, 0.5, false, vec![1.0, 0.0], vec![0.0, 1.0]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_proba_one(&[0.5]).unwrap(), vec![1.0, 0.0]);
}

#[test]
fn decision_tree_two_feature_split_on_feature_index() {
    // Root (node 0) splits feature 1 at 2.0; its right child (node 2) splits
    // feature 0 at 0.0.
    let mut value = envelope("decision_tree", 2);
    value["task"] = json!("regression");
    value["tree"] = tree(
        &[1, -1, 3, -1, -1],
        &[2, -1, 4, -1, -1],
        &[1, -1, 0, -1, -1],
        &[2.0, -2.0, 0.0, -2.0, -2.0],
        &[false, false, false, false, false],
        vec![vec![0.0], vec![7.0], vec![0.0], vec![9.0], vec![11.0]],
    );
    let model = parse(&value);
    assert_eq!(model.num_features(), 2);
    let predictor = Predictor::new(&model);
    // feature 1 <= 2.0 -> node 1 (leaf 7.0).
    assert_eq!(predictor.predict_one(&[100.0, 2.0]).unwrap(), 7.0);
    // feature 1 > 2.0 -> node 2: feature 0 <= 0.0 -> leaf 9.0 (equality LEFT).
    assert_eq!(predictor.predict_one(&[0.0, 2.5]).unwrap(), 9.0);
    assert_eq!(predictor.predict_one(&[-100.0, 2.5]).unwrap(), 9.0);
    // feature 0 > 0.0 -> leaf 11.0.
    assert_eq!(predictor.predict_one(&[0.5, 2.5]).unwrap(), 11.0);
    assert_eq!(predictor.predict_one(&[1.0, -100.0]).unwrap(), 7.0);
}

#[test]
fn decision_tree_regression_leaf_mean() {
    let model = parse(&dt_reg_json());
    assert_eq!(model.task(), Some(Task::Regression));
    assert_eq!(model.num_classes(), 1);
    assert!(model.classes().is_empty());
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[1.5]).unwrap(), 2.5);
    assert_eq!(predictor.predict_one(&[1.6]).unwrap(), -3.0);
    // Regression accepts NaN and routes RIGHT (missing_go_to_left=false).
    assert_eq!(predictor.predict_one(&[f64::NAN]).unwrap(), -3.0);
    expect_invalid_input(predictor.predict_proba_one(&[0.0]), "predict_proba");
    expect_invalid_input(predictor.predict_one_label(&[0.0]), "classifiers");
}

// ---------------------------------------------------------------------------
// random_forest / extra_trees (schema 4.5)
// ---------------------------------------------------------------------------

#[test]
fn random_forest_classification_sum_then_one_divide() {
    let model = parse(&rf_cls_json());
    let predictor = Predictor::new(&model);
    let proba = predictor.predict_proba_one(&[0.0]).unwrap();
    // Sum in estimator order, then ONE divide at the end.
    assert_eq!(proba[0], (0.1 + 0.2 + 0.3) / 3.0);
    assert_eq!(proba[1], (0.9 + 0.8 + 0.7) / 3.0);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1.0);
    // Batch path is bit-identical.
    assert_eq!(predictor.predict_batch(&[&[0.0]]).unwrap(), vec![1.0]);
}

#[test]
fn random_forest_classification_tie_uses_argmax_first() {
    let mut value = envelope("random_forest", 1);
    value["task"] = json!("classification");
    value["classes"] = json!([0, 1]);
    value["trees"] = json!([
        split_tree(0, 0.5, false, vec![1.0, 0.0], vec![0.0, 1.0]),
        split_tree(0, 0.5, false, vec![0.0, 1.0], vec![1.0, 0.0]),
    ]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    // Row 0.0: tree0 left [1,0], tree1 left [0,1] -> sum [1,1] / 2 = [0.5, 0.5].
    let proba = predictor.predict_proba_one(&[0.0]).unwrap();
    assert_eq!(proba, vec![0.5, 0.5]);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 0.0);
    // Row 1.0: tree0 right [0,1], tree1 right [1,0] -> same tie -> class 0.
    assert_eq!(predictor.predict_one(&[1.0]).unwrap(), 0.0);
}

#[test]
fn random_forest_regression_average_with_nan_routing() {
    let model = parse(&rf_reg_json());
    let predictor = Predictor::new(&model);
    // Tree0: feature0 <= 0 -> 1.0 else 3.0; tree1 is constant 5.0.
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), (1.0 + 5.0) / 2.0);
    assert_eq!(predictor.predict_one(&[-1.0]).unwrap(), 3.0);
    assert_eq!(predictor.predict_one(&[0.5]).unwrap(), (3.0 + 5.0) / 2.0);
    // NaN routes right in tree0 (missing_go_to_left=false).
    assert_eq!(
        predictor.predict_one(&[f64::NAN]).unwrap(),
        (3.0 + 5.0) / 2.0
    );
}

#[test]
fn extra_trees_classification_and_regression() {
    // Classification: single tree proba row as-is, NaN via missing_go_to_left.
    let mut value = envelope("extra_trees", 1);
    value["task"] = json!("classification");
    value["classes"] = json!([0, 1, 2]);
    value["trees"] = json!([split_tree(
        0,
        0.5,
        false,
        vec![0.6, 0.3, 0.1],
        vec![0.1, 0.2, 0.7]
    )]);
    let model = parse(&value);
    assert_eq!(model.kind(), Kind::ExtraTrees);
    assert_eq!(model.num_classes(), 3);
    let predictor = Predictor::new(&model);
    assert_eq!(
        predictor.predict_proba_one(&[0.5]).unwrap(),
        vec![0.6, 0.3, 0.1]
    );
    assert_eq!(predictor.predict_one(&[0.5]).unwrap(), 0.0);
    assert_eq!(
        predictor.predict_proba_one(&[f64::NAN]).unwrap(),
        vec![0.1, 0.2, 0.7]
    );
    assert_eq!(predictor.predict_one(&[f64::NAN]).unwrap(), 2.0);

    // Regression with missing_go_to_left = true.
    let mut value = envelope("extra_trees", 1);
    value["task"] = json!("regression");
    value["trees"] = json!([split_tree(0, 0.0, true, vec![10.0], vec![20.0])]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[f64::NAN]).unwrap(), 10.0);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 10.0);
    assert_eq!(predictor.predict_one(&[0.1]).unwrap(), 20.0);
}

// ---------------------------------------------------------------------------
// Labels, batching, input validation
// ---------------------------------------------------------------------------

#[test]
fn string_class_labels_preserved() {
    let mut value = dt_cls_json();
    value["classes"] = json!(["cat", "dog"]);
    let model = parse(&value);
    assert_eq!(model.classes()[0], ClassLabel::String("cat".to_string()));
    assert!(model.classes()[0].is_string());
    assert_eq!(model.classes()[0].as_f64(), None);
    let predictor = Predictor::new(&model);
    expect_invalid_input(predictor.predict_one(&[0.0]), "predict_one_label");
    assert_eq!(
        predictor.predict_one_label(&[0.0]).unwrap(),
        ClassLabel::String("cat".to_string())
    );
    assert_eq!(
        predictor.predict_one_label(&[1.0]).unwrap(),
        ClassLabel::String("dog".to_string())
    );
    assert_eq!(predictor.predict_proba_one(&[1.0]).unwrap(), vec![0.2, 0.8]);
}

#[test]
fn numeric_class_labels_keep_exact_json_form() {
    let mut value = dt_cls_json();
    value["classes"] = json!([-1, 2]);
    let model = parse(&value);
    assert_eq!(model.classes()[0].to_string(), "-1");
    assert_eq!(model.classes()[1].to_string(), "2");
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), -1.0);
    assert_eq!(predictor.predict_one(&[1.0]).unwrap(), 2.0);
}

#[test]
fn batch_and_into_apis_match_per_row() {
    let model = parse(&dt_cls_json());
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 3] = [&[0.0], &[0.5], &[1.0]];
    let scalar = predictor.predict_batch(&rows).unwrap();
    assert_eq!(scalar, vec![0.0, 0.0, 1.0]);

    let proba = predictor.predict_proba_batch(&rows).unwrap();
    assert_eq!(
        proba,
        vec![vec![0.75, 0.25], vec![0.75, 0.25], vec![0.2, 0.8]]
    );

    // Flat into-buffer: only the leading slots are written.
    let mut flat = [9.0f64; 8];
    let written = predictor
        .predict_proba_batch_into(&rows, &mut flat)
        .unwrap();
    assert_eq!(written, 6);
    assert_eq!(&flat[..6], &[0.75, 0.25, 0.75, 0.25, 0.2, 0.8]);
    assert_eq!(&flat[6..], &[9.0, 9.0]);

    let mut proba_one = [9.0f64; 3];
    assert_eq!(
        predictor
            .predict_proba_one_into(&[0.0], &mut proba_one)
            .unwrap(),
        2
    );
    assert_eq!(&proba_one[..2], &[0.75, 0.25]);
    assert_eq!(proba_one[2], 9.0);

    let mut out = [9.0f64; 2];
    assert_eq!(predictor.predict_one_into(&[1.0], &mut out).unwrap(), 1);
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], 9.0);

    // Empty batch.
    assert!(predictor.predict_batch(&[]).unwrap().is_empty());
    assert!(predictor.predict_proba_batch(&[]).unwrap().is_empty());
    let mut empty_out: [f64; 0] = [];
    assert_eq!(
        predictor.predict_batch_into(&[], &mut empty_out).unwrap(),
        0
    );
}

#[test]
fn buffer_too_small_and_validation_before_writes() {
    let model = parse(&dt_cls_json());
    let predictor = Predictor::new(&model);
    expect_invalid_input(predictor.predict_one_into(&[0.0], &mut []), "output buffer");
    expect_invalid_input(
        predictor.predict_proba_one_into(&[0.0], &mut [0.0]),
        "output buffer",
    );
    let rows: [&[f64]; 2] = [&[0.0], &[1.0]];
    expect_invalid_input(
        predictor.predict_batch_into(&rows, &mut [0.0]),
        "batch produces 2",
    );
    expect_invalid_input(
        predictor.predict_proba_batch_into(&rows, &mut [0.0; 3]),
        "batch produces 4",
    );

    // A malformed row anywhere aborts before any output slot is written.
    let bad_rows: [&[f64]; 3] = [&[0.0], &[0.0], &[0.0, 1.0]];
    let mut out = [9.0f64; 3];
    expect_invalid_input(
        predictor.predict_batch_into(&bad_rows, &mut out),
        "features",
    );
    assert_eq!(out, [9.0, 9.0, 9.0]);
}

#[test]
fn wrong_row_width_mentions_both_counts() {
    let model = parse(&rf_reg_json());
    let predictor = Predictor::new(&model);
    for row in [vec![], vec![0.0, 1.0]] {
        let got = row.len().to_string();
        match predictor.predict_one(&row) {
            Err(Error::InvalidInput(msg)) => {
                assert!(msg.contains("feature"), "{msg}");
                assert!(msg.contains(&got), "{msg}");
                assert!(msg.contains('1'), "{msg}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
    expect_invalid_input(predictor.predict_batch(&[&[0.0, 0.0]]), "features");
}

#[test]
fn nan_and_inf_acceptance_matrix_for_trees_forests() {
    let model = parse(&dt_cls_json());
    let predictor = Predictor::new(&model);
    // NaN accepted by trees/forests.
    assert!(predictor.predict_one(&[f64::NAN]).is_ok());
    // +/-inf rejected by trees/forests.
    expect_invalid_input(predictor.predict_one(&[f64::INFINITY]), "infinity");
    expect_invalid_input(predictor.predict_one(&[f64::NEG_INFINITY]), "infinity");
    expect_invalid_input(
        predictor.predict_batch(&[&[0.0], &[f64::INFINITY]]),
        "infinity",
    );
    expect_invalid_input(predictor.predict_proba_one(&[f64::INFINITY]), "infinity");

    let model = parse(&rf_cls_json());
    let predictor = Predictor::new(&model);
    assert!(predictor.predict_one(&[f64::NAN]).is_ok());
    expect_invalid_input(predictor.predict_one(&[f64::INFINITY]), "infinity");

    let mut extra = envelope("extra_trees", 1);
    extra["task"] = json!("regression");
    extra["trees"] = json!([leaf_tree(vec![1.0])]);
    let model = parse(&extra);
    let predictor = Predictor::new(&model);
    assert!(predictor.predict_one(&[f64::NAN]).is_ok());
    expect_invalid_input(predictor.predict_one(&[f64::NEG_INFINITY]), "infinity");
}

// ---------------------------------------------------------------------------
// Parser guards (InvalidModel)
// ---------------------------------------------------------------------------

#[test]
fn envelope_guards() {
    assert_invalid_model(&json!([]), "object");
    match Model::from_json("{not json") {
        Err(Error::InvalidModel(msg)) => assert!(msg.contains("not valid JSON"), "{msg}"),
        other => panic!("expected InvalidModel, got {other:?}"),
    }

    let mut value = dt_cls_json();
    value["format"] = json!("sklearn-infer/2");
    assert_invalid_model(&value, "unsupported model format");

    let mut value = dt_cls_json();
    value.as_object_mut().unwrap().remove("format");
    assert_invalid_model(&value, "format");

    let mut value = dt_cls_json();
    value.as_object_mut().unwrap().remove("kind");
    assert_invalid_model(&value, "kind");

    let mut value = dt_cls_json();
    value["kind"] = json!("svm");
    assert_invalid_model(&value, "supported kinds");

    let mut value = dt_cls_json();
    value["kind"] = json!("hist_gradient_boosting_classifier");
    assert_invalid_model(&value, "HistGradientBoosting");

    let mut value = dt_cls_json();
    value["kind"] = json!("bagging_classifier");
    assert_invalid_model(&value, "Bagging");

    let mut value = dt_cls_json();
    value["n_features"] = json!(0);
    assert_invalid_model(&value, "at least 1");

    let mut value = dt_cls_json();
    value["n_features"] = json!("one");
    assert_invalid_model(&value, "n_features");

    let mut value = dt_cls_json();
    value["task"] = json!("clustering");
    assert_invalid_model(&value, "task");

    let mut value = dt_cls_json();
    value.as_object_mut().unwrap().remove("task");
    assert_invalid_model(&value, "task");
}

#[test]
fn feature_names_guards() {
    let mut value = dt_cls_json();
    value["feature_names"] = json!(["only", "two"]);
    assert_invalid_model(&value, "feature_names");

    let mut value = dt_cls_json();
    value["feature_names"] = json!([1]);
    assert_invalid_model(&value, "must be a string");

    let mut value = dt_cls_json();
    value["n_features"] = json!(2);
    value["feature_names"] = json!(["x", "x"]);
    value["tree"] = tree(
        &[1, -1, -1],
        &[2, -1, -1],
        &[0, -1, -1],
        &[0.5, -2.0, -2.0],
        &[false, false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    assert_invalid_model(&value, "duplicate feature name");

    // Positive: feature names parse and are exposed.
    let mut value = dt_cls_json();
    value["feature_names"] = json!(["f0"]);
    let model = parse(&value);
    assert_eq!(model.feature_names().len(), 1);
    assert_eq!(model.feature_names()[0], "f0");
}

#[test]
fn class_label_guards() {
    let mut value = dt_cls_json();
    value.as_object_mut().unwrap().remove("classes");
    assert_invalid_model(&value, "classes");

    let mut value = dt_cls_json();
    value["classes"] = json!([1]);
    assert_invalid_model(&value, "at least 2");

    let mut value = dt_cls_json();
    value["classes"] = json!([1, 1]);
    assert_invalid_model(&value, "duplicate class label");

    let mut value = dt_cls_json();
    value["classes"] = json!([true, 2]);
    assert_invalid_model(&value, "number or a string");

    let mut value = dt_cls_json();
    value["classes"] = json!([null, "a"]);
    assert_invalid_model(&value, "number or a string");
}

#[test]
fn decision_tree_tree_guards() {
    let mut value = dt_cls_json();
    value.as_object_mut().unwrap().remove("tree");
    assert_invalid_model(&value, "tree");

    let mut value = dt_cls_json();
    value["tree"] = json!([]);
    assert_invalid_model(&value, "must be an object");

    // Unequal parallel arrays.
    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1, -1],
        &[2, -1],
        &[0, -1, -1],
        &[0.5, -2.0, -2.0],
        &[false, false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    assert_invalid_model(&value, "expected 3");

    // Leaf feature marker must be -1 (or -2); -2 is accepted defensively.
    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1, -1],
        &[2, -1, -1],
        &[0, -1, -1],
        &[0.5, -2.0, -2.0],
        &[false, false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    let model = parse(&value);
    assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), 0.0);
    value["tree"]["feature"] = json!([0, -2, -1]);
    let model = parse(&value);
    assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), 0.0);

    let mut value = dt_cls_json();
    value["tree"]["feature"] = json!([0, 0, -1]);
    assert_invalid_model(&value, "leaf node 1");

    // One-sided leaf.
    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1, -1],
        &[-1, -1, -1],
        &[0, -1, -1],
        &[0.5, -2.0, -2.0],
        &[false, false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    assert_invalid_model(&value, "only one child");

    // Child out of range.
    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1, -1],
        &[7, -1, -1],
        &[0, -1, -1],
        &[0.5, -2.0, -2.0],
        &[false, false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    assert_invalid_model(&value, "out of range");

    // Split feature out of range for n_features.
    let mut value = dt_cls_json();
    value["tree"]["feature"] = json!([1, -1, -1]);
    assert_invalid_model(&value, "out of range for n_features = 1");

    // Shared child / cycle.
    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1, -1],
        &[1, -1, -1],
        &[0, -1, -1],
        &[0.5, -2.0, -2.0],
        &[false, false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
    );
    assert_invalid_model(&value, "reached more than once");

    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1],
        &[0, -1],
        &[0, -1],
        &[0.5, -2.0],
        &[false, false],
        vec![vec![0.0, 0.0], vec![1.0, 0.0]],
    );
    assert_invalid_model(&value, "reached more than once");

    // Unreachable node.
    let mut value = dt_cls_json();
    value["tree"] = tree(
        &[1, -1, -1, -1],
        &[2, -1, -1, -1],
        &[0, -1, -1, -1],
        &[0.5, -2.0, -2.0, -2.0],
        &[false, false, false, false],
        vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![0.5, 0.5],
        ],
    );
    assert_invalid_model(&value, "unreachable from root 0");

    // Empty tree.
    let mut value = dt_cls_json();
    value["tree"] = json!({
        "left": [],
        "right": [],
        "feature": [],
        "threshold": [],
        "missing_go_to_left": [],
        "values": [],
    });
    assert_invalid_model(&value, "no nodes");

    // Wrong value row width (K=2 expected).
    let mut value = dt_cls_json();
    value["tree"]["values"] = json!([[0.0], [1.0], [0.0]]);
    assert_invalid_model(&value, "expected 2 value columns");

    // Non-boolean missing flag.
    let mut value = dt_cls_json();
    value["tree"]["missing_go_to_left"] = json!([0, false, false]);
    assert_invalid_model(&value, "must be a boolean");

    // Non-numeric threshold cell.
    let mut value = dt_cls_json();
    value["tree"]["threshold"] = json!(["0.5", -2.0, -2.0]);
    assert_invalid_model(&value, "must be a number");
}

#[test]
fn regression_value_row_width_is_one() {
    let mut value = dt_reg_json();
    value["tree"]["values"] = json!([[0.0, 0.0], [2.5, 1.0], [-3.0, 1.0]]);
    assert_invalid_model(&value, "expected 1 value columns");
}

#[test]
fn forest_guards() {
    let mut value = rf_cls_json();
    value["trees"] = json!([]);
    assert_invalid_model(&value, "at least one tree");

    let mut value = rf_cls_json();
    value["trees"] = json!([leaf_tree(vec![0.5, 0.5]), leaf_tree(vec![0.5])]);
    assert_invalid_model(&value, "expected 2 value columns");

    let mut value = rf_cls_json();
    value.as_object_mut().unwrap().remove("trees");
    assert_invalid_model(&value, "trees");
}

#[test]
fn extra_keys_are_forward_compatible() {
    let mut value = dt_cls_json();
    value["future_top_level"] = json!({"anything": [1, 2, 3]});
    value["tree"]["future_node_field"] = json!(true);
    value["tree"]["iso_depth_term"] = json!([0.0, 0.0, 0.0]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 0.0);
    assert_eq!(predictor.predict_one(&[1.0]).unwrap(), 1.0);
}

#[test]
fn non_finite_json_literals_are_invalid_model() {
    let template = r#"{"format":"sklearn-infer/1","kind":"decision_tree","task":"regression","n_features":1,"feature_names":null,"tree":{"left":[1,-1,-1],"right":[2,-1,-1],"feature":[0,-1,-1],"threshold":%THRESHOLD%,"missing_go_to_left":[false,false,false],"values":%VALUES%}}"#;
    // Sanity: the finite template parses.
    let sane = template
        .replace("%THRESHOLD%", "[0.5,-2.0,-2.0]")
        .replace("%VALUES%", "[[0.0],[1.0],[2.0]]");
    assert!(Model::from_json(&sane).is_ok());

    for (threshold, values) in [
        ("[1e999,-2.0,-2.0]", "[[0.0],[1.0],[2.0]]"),
        ("[0.5,-2.0,-2.0]", "[[0.0],[1e999],[2.0]]"),
    ] {
        let raw = template
            .replace("%THRESHOLD%", threshold)
            .replace("%VALUES%", values);
        match Model::from_json(&raw) {
            Err(Error::InvalidModel(msg)) => {
                assert!(
                    msg.contains("finite") || msg.contains("not valid JSON"),
                    "unexpected message: {msg}"
                );
            }
            other => panic!("expected InvalidModel for non-finite literal, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// isolation_forest (schema 4.10)
// ---------------------------------------------------------------------------

/// Single-split isolation tree with the given leaf depth terms.
fn iso_split_tree(
    feature: i64,
    threshold: f64,
    missing_left: bool,
    left_term: f64,
    right_term: f64,
) -> Value {
    json!({
        "left": [1, -1, -1],
        "right": [2, -1, -1],
        "feature": [feature, -1, -1],
        "threshold": [threshold, -2.0, -2.0],
        "missing_go_to_left": [missing_left, false, false],
        "values": [[0.0], [1.0], [1.0]],
        "iso_depth_term": [0.0, left_term, right_term],
    })
}

fn iso_model(
    n_features: usize,
    trees: Vec<Value>,
    estimator_features: Value,
    denominator: f64,
    offset: f64,
) -> Value {
    let mut model = envelope("isolation_forest", n_features);
    model["trees"] = json!(trees);
    model["estimator_features"] = estimator_features;
    model["denominator"] = json!(denominator);
    model["offset"] = json!(offset);
    model
}

#[test]
fn isolation_forest_score_decision_predict() {
    let trees = vec![
        iso_split_tree(0, 0.0, false, 1.0, 2.0),
        iso_split_tree(1, 0.5, false, 1.5, 2.5),
    ];
    let value = iso_model(2, trees.clone(), json!(null), 2.0, 0.5);
    let model = parse(&value);
    assert_eq!(model.kind(), Kind::IsolationForest);
    assert_eq!(model.task(), None);
    assert!(!model.is_classifier());
    assert!(!model.is_regressor());
    assert_eq!(model.num_classes(), 1);
    assert_eq!(model.num_trees(), 2);
    let predictor = Predictor::new(&model);

    // Row [0.0, 0.0]: tree0 left (0.0 <= 0.0) -> 1.0; tree1 left -> 1.5.
    let expected_score = -(2.0f64.powf(-((1.0 + 1.5) / 2.0)));
    let score = predictor.score_samples_one(&[0.0, 0.0]).unwrap();
    assert_eq!(score, expected_score);
    assert_eq!(
        predictor.decision_function_one(&[0.0, 0.0]).unwrap(),
        vec![expected_score - 0.5]
    );
    assert_eq!(predictor.predict_one(&[0.0, 0.0]).unwrap(), -1.0);

    // Equality on the second tree's threshold goes LEFT: [0.0, 0.5] ties
    // both roots and matches [0.0, 0.0].
    assert_eq!(
        predictor.score_samples_one(&[0.0, 0.5]).unwrap(),
        expected_score
    );

    // -inf routes LEFT in both trees (same terms as the all-left row).
    assert_eq!(
        predictor
            .score_samples_one(&[f64::NEG_INFINITY, f64::NEG_INFINITY])
            .unwrap(),
        expected_score
    );

    // offset = -0.5 (sklearn contamination="auto"): decision = score + 0.5.
    let flipped = parse(&iso_model(2, trees.clone(), json!(null), 2.0, -0.5));
    let flipped_predictor = Predictor::new(&flipped);
    let flipped_decision = expected_score + 0.5;
    assert!(flipped_decision > 0.0);
    assert_eq!(
        flipped_predictor
            .decision_function_one(&[0.0, 0.0])
            .unwrap(),
        vec![flipped_decision]
    );
    assert_eq!(flipped_predictor.predict_one(&[0.0, 0.0]).unwrap(), 1.0);

    // +inf routes RIGHT in both trees: terms 2.0 + 2.5.
    let inf_score = -(2.0f64.powf(-((2.0 + 2.5) / 2.0)));
    assert_eq!(
        predictor
            .score_samples_one(&[f64::INFINITY, f64::INFINITY])
            .unwrap(),
        inf_score
    );
    assert!(inf_score - 0.5 < 0.0);
    assert_eq!(
        predictor
            .predict_one(&[f64::INFINITY, f64::INFINITY])
            .unwrap(),
        -1.0
    );
    assert!(inf_score + 0.5 > 0.0);
    assert_eq!(
        flipped_predictor
            .predict_one(&[f64::INFINITY, f64::INFINITY])
            .unwrap(),
        1.0
    );

    // NaN routing follows missing_go_to_left per node: tree0 true -> left
    // (1.0), tree1 false -> right (2.5).
    let nan_trees = vec![
        iso_split_tree(0, 0.0, true, 1.0, 2.0),
        iso_split_tree(1, 0.5, false, 1.5, 2.5),
    ];
    let nan_model = parse(&iso_model(2, nan_trees, json!(null), 2.0, 0.5));
    let nan_predictor = Predictor::new(&nan_model);
    let nan_score = -(2.0f64.powf(-((1.0 + 2.5) / 2.0)));
    assert_eq!(
        nan_predictor
            .score_samples_one(&[f64::NAN, f64::NAN])
            .unwrap(),
        nan_score
    );

    // Kinds without probabilities / labels reject those entry points.
    expect_invalid_input(predictor.predict_proba_one(&[0.0, 0.0]), "predict_proba");
    expect_invalid_input(predictor.predict_one_label(&[0.0, 0.0]), "classifiers");
}

#[test]
fn isolation_forest_estimator_features_remap() {
    // Tree 0 sees only feature 2 (local 0 -> global 2); tree 1 sees features
    // [1, 0] (local 0 -> global 1, local 1 -> global 0).
    let trees = vec![
        iso_split_tree(0, 1.0, false, 1.0, 2.0),
        iso_split_tree(1, 0.5, false, 1.5, 2.5),
    ];
    let value = iso_model(3, trees, json!([[2], [1, 0]]), 4.0, 0.0);
    let model = parse(&value);
    let predictor = Predictor::new(&model);

    // Row [0.25, 0.0, 5.0]: tree0 global feature 2 = 5.0 > 1.0 -> right (2.0);
    // tree1 local 1 -> global feature 0 = 0.25 <= 0.5 -> left (1.5).
    let expected = -(2.0f64.powf(-((2.0 + 1.5) / 4.0)));
    assert_eq!(
        predictor.score_samples_one(&[0.25, 0.0, 5.0]).unwrap(),
        expected
    );
    assert_eq!(
        predictor.decision_function_one(&[0.25, 0.0, 5.0]).unwrap(),
        vec![expected]
    );

    // Row [0.25, 0.0, -5.0]: tree0 left (1.0) + tree1 left (1.5).
    let left_left = -(2.0f64.powf(-((1.0 + 1.5) / 4.0)));
    assert_eq!(
        predictor.score_samples_one(&[0.25, 0.0, -5.0]).unwrap(),
        left_left
    );

    // Row [10.0, 0.0, 5.0]: tree0 right (2.0) + tree1 right (2.5).
    let right_right = -(2.0f64.powf(-((2.0 + 2.5) / 4.0)));
    assert_eq!(
        predictor.score_samples_one(&[10.0, 0.0, 5.0]).unwrap(),
        right_right
    );
}

#[test]
fn isolation_forest_batch_and_into_apis() {
    let trees = vec![
        iso_split_tree(0, 0.0, false, 1.0, 2.0),
        iso_split_tree(1, 0.5, false, 1.5, 2.5),
    ];
    let model = parse(&iso_model(2, trees, json!(null), 2.0, -0.4));
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 2] = [&[0.0, 0.0], &[1.0, 1.0]];
    // Row 0: score - offset = -0.42045 + 0.4 < 0 -> -1. Row 1:
    // -0.21022 + 0.4 >= 0 -> +1.
    assert_eq!(predictor.predict_batch(&rows).unwrap(), vec![-1.0, 1.0]);
    assert_eq!(
        predictor.predict_batch(&rows).unwrap()[1],
        predictor.predict_one(&[1.0, 1.0]).unwrap()
    );

    let scores = predictor.score_samples_batch(&rows).unwrap();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0], predictor.score_samples_one(&[0.0, 0.0]).unwrap());
    assert_eq!(scores[1], predictor.score_samples_one(&[1.0, 1.0]).unwrap());

    let decisions = predictor.decision_function_batch(&rows).unwrap();
    assert_eq!(decisions[0], vec![scores[0] + 0.4]);
    assert_eq!(decisions[1], vec![scores[1] + 0.4]);

    let mut flat = [9.0f64; 4];
    assert_eq!(
        predictor
            .score_samples_batch_into(&rows, &mut flat)
            .unwrap(),
        2
    );
    assert_eq!(&flat[..2], &scores[..]);
    assert_eq!(&flat[2..], &[9.0, 9.0]);

    let mut decision_flat = [9.0f64; 4];
    assert_eq!(
        predictor
            .decision_function_batch_into(&rows, &mut decision_flat)
            .unwrap(),
        2
    );
    assert_eq!(decision_flat[0], scores[0] + 0.4);
    assert_eq!(decision_flat[1], scores[1] + 0.4);
    assert_eq!(&decision_flat[2..], &[9.0, 9.0]);

    let mut one = [9.0f64; 2];
    assert_eq!(
        predictor
            .score_samples_one_into(&[1.0, 1.0], &mut one)
            .unwrap(),
        1
    );
    assert_eq!(one[0], scores[1]);
    assert_eq!(one[1], 9.0);
    assert_eq!(
        predictor
            .decision_function_one_into(&[1.0, 1.0], &mut one)
            .unwrap(),
        1
    );
    assert_eq!(one[0], scores[1] + 0.4);

    expect_invalid_input(
        predictor.decision_function_one_into(&[1.0, 1.0], &mut []),
        "output buffer",
    );
    expect_invalid_input(
        predictor.score_samples_one_into(&[1.0, 1.0], &mut []),
        "output buffer",
    );
    expect_invalid_input(
        predictor.score_samples_batch_into(&rows, &mut [0.0]),
        "batch produces 2",
    );
}

#[test]
fn isolation_forest_guards() {
    let base_trees = || vec![iso_split_tree(0, 0.0, false, 1.0, 2.0)];

    // Missing / mis-sized iso_depth_term.
    let mut t = iso_split_tree(0, 0.0, false, 1.0, 2.0);
    t.as_object_mut().unwrap().remove("iso_depth_term");
    assert_invalid_model(
        &iso_model(2, vec![t], json!(null), 1.0, 0.5),
        "iso_depth_term",
    );

    let mut t = iso_split_tree(0, 0.0, false, 1.0, 2.0);
    t["iso_depth_term"] = json!([0.0, 1.0]);
    assert_invalid_model(
        &iso_model(2, vec![t], json!(null), 1.0, 0.5),
        "iso_depth_term",
    );

    // estimator_features shape errors.
    let trees = base_trees();
    assert_invalid_model(
        &iso_model(2, trees.clone(), json!([[0], [1]]), 1.0, 0.5),
        "estimator_features",
    );
    assert_invalid_model(
        &iso_model(2, trees.clone(), json!([[5]]), 1.0, 0.5),
        "out of range for n_features",
    );
    assert_invalid_model(
        &iso_model(2, trees.clone(), json!([null]), 1.0, 0.5),
        "must be an array of feature indices",
    );
    assert_invalid_model(
        &iso_model(2, trees.clone(), json!([[]]), 1.0, 0.5),
        "must not be empty",
    );
    // Local feature 1 is out of range for an estimator_features entry of
    // length 1.
    let mut local_one = iso_split_tree(1, 0.0, false, 1.0, 2.0);
    local_one["feature"] = json!([1, -1, -1]);
    assert_invalid_model(
        &iso_model(2, vec![local_one], json!([[0]]), 1.0, 0.5),
        "estimator_features entry of length 1",
    );

    // denominator / offset guards.
    assert_invalid_model(
        &iso_model(2, trees.clone(), json!(null), 0.0, 0.5),
        "positive",
    );
    assert_invalid_model(
        &iso_model(2, trees.clone(), json!(null), -1.0, 0.5),
        "positive",
    );
    let mut no_den = iso_model(2, trees.clone(), json!(null), 1.0, 0.5);
    no_den.as_object_mut().unwrap().remove("denominator");
    assert_invalid_model(&no_den, "denominator");
    let mut no_offset = iso_model(2, trees.clone(), json!(null), 1.0, 0.5);
    no_offset.as_object_mut().unwrap().remove("offset");
    assert_invalid_model(&no_offset, "offset");

    // Empty trees.
    assert_invalid_model(
        &iso_model(2, vec![], json!(null), 1.0, 0.5),
        "at least one tree",
    );

    // values rows must still have uniform width.
    let mut t = iso_split_tree(0, 0.0, false, 1.0, 2.0);
    t["values"] = json!([[0.0], [1.0], [1.0, 2.0]]);
    assert_invalid_model(
        &iso_model(2, vec![t], json!(null), 1.0, 0.5),
        "uniform row length",
    );

    // Non-finite binary literal in iso_depth_term.
    let raw = r#"{"format":"sklearn-infer/1","kind":"isolation_forest","n_features":1,"feature_names":null,"trees":[{"left":[-1],"right":[-1],"feature":[-1],"threshold":[-2.0],"missing_go_to_left":[false],"values":[[0.0]],"iso_depth_term":[1e999]}],"estimator_features":null,"denominator":1.0,"offset":0.5}"#;
    match Model::from_json(raw) {
        Err(Error::InvalidModel(msg)) => {
            assert!(
                msg.contains("finite") || msg.contains("not valid JSON"),
                "{msg}"
            );
        }
        other => panic!("expected InvalidModel, got {other:?}"),
    }
}

#[test]
fn decision_and_score_unsupported_on_non_isolation_kinds() {
    let model = parse(&dt_cls_json());
    let predictor = Predictor::new(&model);
    expect_invalid_input(predictor.decision_function_one(&[0.0]), "decision_function");
    expect_invalid_input(predictor.score_samples_one(&[0.0]), "score_samples");
    expect_invalid_input(
        predictor.decision_function_batch(&[&[0.0]]),
        "decision_function",
    );
    expect_invalid_input(predictor.score_samples_batch(&[&[0.0]]), "score_samples");

    let model = parse(&rf_reg_json());
    let predictor = Predictor::new(&model);
    expect_invalid_input(predictor.decision_function_one(&[0.0]), "decision_function");
    expect_invalid_input(predictor.score_samples_one(&[0.0]), "score_samples");
}

// ---------------------------------------------------------------------------
// gradient_boosting_classifier (schema 4.6)
// ---------------------------------------------------------------------------

fn gbc_model(
    n_features: usize,
    classes: Vec<i64>,
    loss: &str,
    learning_rate: f64,
    init_prior: Vec<f64>,
    stages: Vec<Vec<Value>>,
) -> Value {
    let mut model = envelope("gradient_boosting_classifier", n_features);
    model["classes"] = json!(classes);
    model["loss"] = json!(loss);
    model["learning_rate"] = json!(learning_rate);
    model["init_prior"] = json!(init_prior);
    model["trees"] = json!(stages);
    model
}

fn test_expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

#[test]
fn gradient_boosting_classifier_binary_log_loss() {
    let value = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.25, 0.75],
        vec![vec![split_tree(0, 0.5, false, vec![-1.0], vec![2.0])]],
    );
    let model = parse(&value);
    assert_eq!(model.kind(), Kind::GradientBoostingClassifier);
    assert_eq!(model.task(), Some(Task::Classification));
    assert_eq!(model.loss(), Some("log_loss"));
    assert_eq!(model.num_classes(), 2);
    assert_eq!(model.num_trees(), 1);
    let predictor = Predictor::new(&model);

    // init_raw = logit(clip(0.75)) = ln(3); raw = init + lr * leaf_mean.
    let init = (0.75f64 / 0.25f64).ln();
    let raw_left = init + -0.1;
    let raw_right = init + 0.1 * 2.0;

    // Equality on the split threshold goes LEFT.
    assert_eq!(
        predictor.decision_function_one(&[0.5]).unwrap(),
        vec![raw_left]
    );
    assert_eq!(
        predictor.decision_function_one(&[0.0]).unwrap(),
        vec![raw_left]
    );
    assert_eq!(
        predictor.decision_function_one(&[2.0]).unwrap(),
        vec![raw_right]
    );

    // Proba: [1 - expit(raw), expit(raw)].
    let p_left = test_expit(raw_left);
    assert_eq!(
        predictor.predict_proba_one(&[0.0]).unwrap(),
        vec![1.0 - p_left, p_left]
    );
    let p_right = test_expit(raw_right);
    assert_eq!(
        predictor.predict_proba_one(&[2.0]).unwrap(),
        vec![1.0 - p_right, p_right]
    );
    assert!((p_left + (1.0 - p_left) - 1.0).abs() < 1e-12);

    // Predict: raw >= 0 -> classes[1] else classes[0].
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1.0);
    assert_eq!(predictor.predict_one(&[2.0]).unwrap(), 1.0);
    assert_eq!(
        predictor.predict_one_label(&[0.0]).unwrap(),
        ClassLabel::Number(serde_json::Number::from(1))
    );

    // Negative init prior (p1 = 0.1 -> ln(1/9)) pushes raw below zero.
    let negative = parse(&gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.5,
        vec![0.9, 0.1],
        vec![vec![split_tree(0, 0.5, false, vec![-2.0], vec![1.0])]],
    ));
    let negative_predictor = Predictor::new(&negative);
    let neg_init = (0.1f64 / 0.9f64).ln();
    let neg_right_raw = neg_init + 0.5 * 1.0;
    assert!(neg_right_raw < 0.0);
    assert_eq!(
        negative_predictor.decision_function_one(&[1.0]).unwrap(),
        vec![neg_right_raw]
    );
    assert_eq!(negative_predictor.predict_one(&[1.0]).unwrap(), 0.0);
    assert_eq!(
        negative_predictor
            .predict_one_label(&[1.0])
            .unwrap()
            .as_f64(),
        Some(0.0)
    );
}

#[test]
fn gradient_boosting_classifier_binary_clips_prior_to_f32_epsilon() {
    const EPS: f64 = 1.1920928955078125e-07;
    let value = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        1.0,
        vec![1.0, 0.0],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    let expected = (EPS / (1.0 - EPS)).ln();
    assert_eq!(
        predictor.decision_function_one(&[0.0]).unwrap(),
        vec![expected]
    );
    assert!(expected < -15.0);

    // Same clipping for exponential: 0.5 * logit(clip(p1)).
    let value = gbc_model(
        1,
        vec![0, 1],
        "exponential",
        1.0,
        vec![1.0, 0.0],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    let expected = 0.5 * (EPS / (1.0 - EPS)).ln();
    assert_eq!(
        predictor.decision_function_one(&[0.0]).unwrap(),
        vec![expected]
    );
}

#[test]
fn gradient_boosting_classifier_multiclass_log_loss() {
    // 2 features, 3 classes, 2 stages (stage-major, K trees per stage).
    let value = gbc_model(
        2,
        vec![0, 1, 2],
        "log_loss",
        0.5,
        vec![0.2, 0.3, 0.5],
        vec![
            vec![
                split_tree(0, 0.5, false, vec![1.0], vec![-1.0]),
                leaf_tree(vec![0.5]),
                split_tree(1, 0.0, false, vec![-0.5], vec![2.0]),
            ],
            vec![
                leaf_tree(vec![0.25]),
                split_tree(0, 0.5, false, vec![0.0], vec![1.5]),
                leaf_tree(vec![-1.0]),
            ],
        ],
    );
    let model = parse(&value);
    assert_eq!(model.loss(), Some("log_loss"));
    assert_eq!(model.num_classes(), 3);
    assert_eq!(model.num_trees(), 6);
    let predictor = Predictor::new(&model);

    // Row [0.0, 1.0].
    let logs = [(0.2f64).ln(), (0.3f64).ln(), (0.5f64).ln()];
    let mean = (logs[0] + logs[1] + logs[2]) / 3.0;
    let mut raw = [logs[0] - mean, logs[1] - mean, logs[2] - mean];
    // Stage 0: class0 left (1.0), class1 leaf (0.5), class2 right (2.0).
    raw[0] += 0.5 * 1.0;
    raw[1] += 0.5 * 0.5;
    raw[2] += 0.5 * 2.0;
    // Stage 1: class0 leaf (0.25), class1 left (0.0), class2 leaf (-1.0).
    raw[0] += 0.5 * 0.25;
    raw[1] += 0.5 * 0.0;
    raw[2] += -0.5;

    assert_eq!(
        predictor.decision_function_one(&[0.0, 1.0]).unwrap(),
        raw.to_vec()
    );

    let max = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = raw.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let expected_proba: Vec<f64> = exps.iter().map(|e| e / sum).collect();
    let proba = predictor.predict_proba_one(&[0.0, 1.0]).unwrap();
    assert_eq!(proba, expected_proba);
    assert!((proba.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // argmax-first over raw: class 2 is the largest raw score.
    assert_eq!(argmax(&raw), 2);
    assert_eq!(predictor.predict_one(&[0.0, 1.0]).unwrap(), 2.0);
    assert_eq!(
        predictor
            .predict_one_label(&[0.0, 1.0])
            .unwrap()
            .to_string(),
        "2"
    );

    // Row [1.0, 0.0]: class0 right (-1.0), class1 right (1.5) in stage 1,
    // class2 left (-0.5).
    let mut raw2 = [logs[0] - mean, logs[1] - mean, logs[2] - mean];
    raw2[0] += -0.5;
    raw2[1] += 0.5 * 0.5;
    raw2[2] += 0.5 * -0.5;
    raw2[0] += 0.5 * 0.25;
    raw2[1] += 0.5 * 1.5;
    raw2[2] += -0.5;
    assert_eq!(
        predictor.decision_function_one(&[1.0, 0.0]).unwrap(),
        raw2.to_vec()
    );
    let best = argmax(&raw2);
    let expected_label = [0.0, 1.0, 2.0][best];
    assert_eq!(predictor.predict_one(&[1.0, 0.0]).unwrap(), expected_label);
}

#[test]
fn gradient_boosting_classifier_exponential_binary() {
    // init_prior [0.5, 0.5] -> init_raw = 0.5 * logit(0.5) = 0.0.
    let value = gbc_model(
        1,
        vec![0, 1],
        "exponential",
        1.0,
        vec![0.5, 0.5],
        vec![vec![split_tree(0, 0.0, false, vec![-1.0], vec![2.0])]],
    );
    let model = parse(&value);
    assert_eq!(model.loss(), Some("exponential"));
    let predictor = Predictor::new(&model);

    // Row [1.0] -> leaf 2.0 -> raw = 0.0 + 1.0 * 2.0 = 2.0.
    assert_eq!(predictor.decision_function_one(&[1.0]).unwrap(), vec![2.0]);
    let p_right = test_expit(2.0 * 2.0);
    assert_eq!(
        predictor.predict_proba_one(&[1.0]).unwrap(),
        vec![1.0 - p_right, p_right]
    );
    assert_eq!(predictor.predict_one(&[1.0]).unwrap(), 1.0);

    // Row [-1.0] -> leaf -1.0 -> raw = -1.0; proba uses expit(2 * raw).
    assert_eq!(
        predictor.decision_function_one(&[-1.0]).unwrap(),
        vec![-1.0]
    );
    let p_left = test_expit(-2.0);
    assert_eq!(
        predictor.predict_proba_one(&[-1.0]).unwrap(),
        vec![1.0 - p_left, p_left]
    );
    // raw = -1.0 < 0 -> classes[0].
    assert_eq!(predictor.predict_one(&[-1.0]).unwrap(), 0.0);

    // Non-zero prior: init_raw = 0.5 * logit(0.75) = 0.5 * ln(3).
    let nonzero = parse(&gbc_model(
        1,
        vec![0, 1],
        "exponential",
        1.0,
        vec![0.25, 0.75],
        vec![vec![leaf_tree(vec![0.0])]],
    ));
    let predictor = Predictor::new(&nonzero);
    let init = 0.5 * (0.75f64 / 0.25f64).ln();
    assert_eq!(predictor.decision_function_one(&[0.0]).unwrap(), vec![init]);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1.0);
}

#[test]
fn gradient_boosting_classifier_rejects_nan_and_inf() {
    let value = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.5])]],
    );
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    expect_invalid_input(
        predictor.predict_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(
        predictor.predict_proba_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(
        predictor.decision_function_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(predictor.predict_one(&[f64::INFINITY]), "infinity");
    expect_invalid_input(
        predictor.predict_proba_one(&[f64::NEG_INFINITY]),
        "infinity",
    );
    expect_invalid_input(
        predictor.predict_batch(&[&[0.0], &[f64::NAN]]),
        "does not accept missing values",
    );
    expect_invalid_input(
        predictor.predict_proba_batch(&[&[f64::INFINITY]]),
        "infinity",
    );
}

#[test]
fn gradient_boosting_classifier_batch_apis() {
    let model = parse(&gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.25, 0.75],
        vec![vec![split_tree(0, 0.5, false, vec![-1.0], vec![2.0])]],
    ));
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 2] = [&[0.0], &[2.0]];
    let init = (0.75f64 / 0.25f64).ln();
    let raw_left = init + -0.1;
    let raw_right = init + 0.1 * 2.0;

    assert_eq!(predictor.predict_batch(&rows).unwrap(), vec![1.0, 1.0]);
    assert_eq!(
        predictor.decision_function_batch(&rows).unwrap(),
        vec![vec![raw_left], vec![raw_right]]
    );
    let mut decision_flat = [9.0f64; 4];
    assert_eq!(
        predictor
            .decision_function_batch_into(&rows, &mut decision_flat)
            .unwrap(),
        2
    );
    assert_eq!(&decision_flat[..2], &[raw_left, raw_right]);
    assert_eq!(&decision_flat[2..], &[9.0, 9.0]);

    let p_left = test_expit(raw_left);
    let p_right = test_expit(raw_right);
    let proba = predictor.predict_proba_batch(&rows).unwrap();
    assert_eq!(
        proba,
        vec![vec![1.0 - p_left, p_left], vec![1.0 - p_right, p_right]]
    );
    let mut proba_flat = [9.0f64; 6];
    assert_eq!(
        predictor
            .predict_proba_batch_into(&rows, &mut proba_flat)
            .unwrap(),
        4
    );
    assert_eq!(
        &proba_flat[..4],
        &[1.0 - p_left, p_left, 1.0 - p_right, p_right]
    );
    assert_eq!(&proba_flat[4..], &[9.0, 9.0]);

    let mut proba_one = [9.0f64; 3];
    assert_eq!(
        predictor
            .predict_proba_one_into(&[0.0], &mut proba_one)
            .unwrap(),
        2
    );
    assert_eq!(&proba_one[..2], &[1.0 - p_left, p_left]);
    assert_eq!(proba_one[2], 9.0);

    let mut decision_one = [9.0f64; 2];
    assert_eq!(
        predictor
            .decision_function_one_into(&[2.0], &mut decision_one)
            .unwrap(),
        1
    );
    assert_eq!(decision_one[0], raw_right);
    assert_eq!(decision_one[1], 9.0);

    expect_invalid_input(
        predictor.decision_function_one_into(&[0.0], &mut []),
        "output buffer",
    );
    expect_invalid_input(
        predictor.predict_proba_one_into(&[0.0], &mut [0.0]),
        "output buffer",
    );
    expect_invalid_input(
        predictor.decision_function_batch_into(&rows, &mut [0.0]),
        "batch produces 2",
    );
}

#[test]
fn gradient_boosting_classifier_multiclass_decision_batch_width() {
    let value = gbc_model(
        1,
        vec![0, 1, 2],
        "log_loss",
        0.5,
        vec![0.2, 0.3, 0.5],
        vec![vec![
            leaf_tree(vec![1.0]),
            leaf_tree(vec![2.0]),
            leaf_tree(vec![3.0]),
        ]],
    );
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 2] = [&[0.0], &[1.0]];
    let batch = predictor.decision_function_batch(&rows).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].len(), 3);
    assert_eq!(batch[0], batch[1]);
    let mut flat = [9.0f64; 8];
    assert_eq!(
        predictor
            .decision_function_batch_into(&rows, &mut flat)
            .unwrap(),
        6
    );
    assert_eq!(&flat[6..], &[9.0, 9.0]);
    let single = predictor.decision_function_one(&[0.0]).unwrap();
    assert_eq!(&flat[..3], &single[..]);
    expect_invalid_input(
        predictor.decision_function_batch_into(&rows, &mut [0.0; 5]),
        "batch produces 6",
    );
}

#[test]
fn gradient_boosting_classifier_guards() {
    // exponential is binary-only.
    let exp_multi = gbc_model(
        1,
        vec![0, 1, 2],
        "exponential",
        0.1,
        vec![0.2, 0.3, 0.5],
        vec![vec![
            leaf_tree(vec![0.0]),
            leaf_tree(vec![0.0]),
            leaf_tree(vec![0.0]),
        ]],
    );
    assert_invalid_model(&exp_multi, "exponential");
    assert_invalid_model(&exp_multi, "binary");

    // unknown loss with HistGradientBoosting guidance.
    let bad_loss = gbc_model(
        1,
        vec![0, 1],
        "hinge",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    assert_invalid_model(&bad_loss, "unsupported");
    assert_invalid_model(&bad_loss, "log_loss");

    // init_prior wrong length / non-number.
    let bad_prior = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    assert_invalid_model(&bad_prior, "init_prior");
    let mut non_number = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    non_number["init_prior"] = json!([0.5, "x"]);
    assert_invalid_model(&non_number, "must be a number");

    // binary stage must have exactly 1 tree.
    let two_trees = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0]), leaf_tree(vec![0.0])]],
    );
    assert_invalid_model(&two_trees, "expected 1");

    // multiclass stage must have K trees.
    let short_stage = gbc_model(
        1,
        vec![0, 1, 2],
        "log_loss",
        0.1,
        vec![0.2, 0.3, 0.5],
        vec![vec![leaf_tree(vec![0.0]), leaf_tree(vec![0.0])]],
    );
    assert_invalid_model(&short_stage, "expected 3");

    // empty stages.
    let no_stages = gbc_model(1, vec![0, 1], "log_loss", 0.1, vec![0.5, 0.5], vec![]);
    assert_invalid_model(&no_stages, "at least one boosting stage");

    // tree values must be scalar (row length 1).
    let wide_values = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0, 1.0])]],
    );
    assert_invalid_model(&wide_values, "expected 1 value columns");

    // learning_rate missing / non-numeric.
    let mut no_lr = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    no_lr.as_object_mut().unwrap().remove("learning_rate");
    assert_invalid_model(&no_lr, "learning_rate");
    let mut bad_lr = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    bad_lr["learning_rate"] = json!("fast");
    assert_invalid_model(&bad_lr, "learning_rate");

    // classes are required.
    let mut no_classes = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.5, 0.5],
        vec![vec![leaf_tree(vec![0.0])]],
    );
    no_classes.as_object_mut().unwrap().remove("classes");
    assert_invalid_model(&no_classes, "classes");
}

/// Argmax-first helper for expected-value computation in tests.
fn argmax(values: &[f64]) -> usize {
    let mut best = 0usize;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// gradient_boosting_regressor (schema 4.7)
// ---------------------------------------------------------------------------

fn gbr_model(
    n_features: usize,
    loss: &str,
    learning_rate: f64,
    init_constant: f64,
    trees: Vec<Value>,
) -> Value {
    let mut model = envelope("gradient_boosting_regressor", n_features);
    model["loss"] = json!(loss);
    model["learning_rate"] = json!(learning_rate);
    model["init_constant"] = json!(init_constant);
    model["trees"] = json!(trees);
    model
}

fn gbr_two_stage_model(loss: &str) -> Value {
    gbr_model(
        1,
        loss,
        0.1,
        1.5,
        vec![
            split_tree(0, 0.5, false, vec![-1.0], vec![2.0]),
            leaf_tree(vec![3.0]),
        ],
    )
}

#[test]
fn gradient_boosting_regressor_raw_identity_all_losses() {
    for loss in ["squared_error", "absolute_error", "huber", "quantile"] {
        let value = gbr_two_stage_model(loss);
        let model = parse(&value);
        assert_eq!(model.kind(), Kind::GradientBoostingRegressor);
        assert_eq!(model.task(), Some(Task::Regression));
        assert_eq!(model.loss(), Some(loss));
        assert_eq!(model.num_classes(), 1);
        assert_eq!(model.num_trees(), 2);
        assert!(model.classes().is_empty());
        let predictor = Predictor::new(&model);

        // Row [0.0]: tree0 left -> -1.0; tree1 -> 3.0.
        // raw = init_constant + lr * leaf0 + lr * leaf1, in stage order.
        let mut left_expected = 1.5;
        left_expected -= 0.1;
        left_expected += 0.3;
        assert_eq!(predictor.predict_one(&[0.0]).unwrap(), left_expected);
        // Row [1.0]: tree0 right -> 2.0.
        let mut right_expected = 1.5;
        right_expected += 0.2;
        right_expected += 0.3;
        assert_eq!(predictor.predict_one(&[1.0]).unwrap(), right_expected);
        // Equality goes LEFT.
        assert_eq!(predictor.predict_one(&[0.5]).unwrap(), left_expected);
        // NaN rejected for GBR (schema 4.3), unlike plain trees.
        expect_invalid_input(
            predictor.predict_one(&[f64::NAN]),
            "does not accept missing values",
        );
    }

    // Unsupported loss names are rejected with guidance.
    let bad = gbr_two_stage_model("poisson");
    assert_invalid_model(&bad, "unsupported");
    assert_invalid_model(&bad, "gradient_boosting_regressor");
    assert_invalid_model(&bad, "quantile");
}

#[test]
fn gradient_boosting_regressor_identity_no_clipping() {
    // Raw output is returned unchanged, even far outside any probability
    // range.
    let value = gbr_model(1, "huber", 0.5, 1000.0, vec![leaf_tree(vec![400.0])]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1000.0 + 0.5 * 400.0);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1200.0);
    // GBR decision_function is the identity output (same as predict).
    assert_eq!(
        predictor.decision_function_one(&[0.0]).unwrap(),
        vec![1200.0]
    );

    let negative = gbr_model(
        1,
        "absolute_error",
        1.0,
        -50.0,
        vec![leaf_tree(vec![-25.0])],
    );
    let model = parse(&negative);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[3.0]).unwrap(), -75.0);
    assert_eq!(
        predictor.decision_function_one(&[3.0]).unwrap(),
        vec![-75.0]
    );

    // No proba / score_samples / labels for GBR.
    expect_invalid_input(predictor.predict_proba_one(&[0.0]), "predict_proba");
    expect_invalid_input(predictor.score_samples_one(&[0.0]), "score_samples");
    expect_invalid_input(predictor.predict_one_label(&[0.0]), "classifiers");
}

#[test]
fn gradient_boosting_regressor_rejects_nan_and_inf() {
    let model = parse(&gbr_two_stage_model("squared"));
    let predictor = Predictor::new(&model);
    expect_invalid_input(predictor.predict_one(&[f64::NAN]), "NaN");
    expect_invalid_input(predictor.predict_one(&[f64::INFINITY]), "infinity");
    expect_invalid_input(predictor.predict_one(&[f64::NEG_INFINITY]), "infinity");
    expect_invalid_input(
        predictor.predict_batch(&[&[0.0], &[f64::NAN]]),
        "does not accept missing values",
    );
}

#[test]
fn gradient_boosting_regressor_batch_and_into() {
    let model = parse(&gbr_two_stage_model("squared"));
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 2] = [&[0.0], &[1.0]];
    let left = predictor.predict_one(&[0.0]).unwrap();
    let right = predictor.predict_one(&[1.0]).unwrap();
    assert_eq!(predictor.predict_batch(&rows).unwrap(), vec![left, right]);

    let mut flat = [9.0f64; 4];
    assert_eq!(predictor.predict_batch_into(&rows, &mut flat).unwrap(), 2);
    assert_eq!(&flat[..2], &[left, right]);
    assert_eq!(&flat[2..], &[9.0, 9.0]);

    let mut out = [9.0f64; 2];
    assert_eq!(predictor.predict_one_into(&[1.0], &mut out).unwrap(), 1);
    assert_eq!(out[0], right);
    assert_eq!(out[1], 9.0);

    expect_invalid_input(
        predictor.predict_batch_into(&rows, &mut [0.0]),
        "batch produces 2",
    );
}

#[test]
fn gradient_boosting_regressor_guards() {
    let mut no_trees = gbr_two_stage_model("squared");
    no_trees.as_object_mut().unwrap().remove("trees");
    assert_invalid_model(&no_trees, "trees");

    let empty = gbr_model(1, "squared", 0.1, 0.0, vec![]);
    assert_invalid_model(&empty, "at least one tree");

    let mut no_lr = gbr_two_stage_model("squared");
    no_lr.as_object_mut().unwrap().remove("learning_rate");
    assert_invalid_model(&no_lr, "learning_rate");

    let mut no_init = gbr_two_stage_model("squared");
    no_init.as_object_mut().unwrap().remove("init_constant");
    assert_invalid_model(&no_init, "init_constant");

    let mut bad_init = gbr_two_stage_model("squared");
    bad_init["init_constant"] = json!("zero");
    assert_invalid_model(&bad_init, "init_constant");

    // Regression trees carry scalar leaf values.
    let wide = gbr_model(1, "squared", 0.1, 0.0, vec![leaf_tree(vec![1.0, 2.0])]);
    assert_invalid_model(&wide, "expected 1 value columns");

    // Non-finite raw literal in init_constant.
    let raw = r#"{"format":"sklearn-infer/1","kind":"gradient_boosting_regressor","n_features":1,"feature_names":null,"loss":"squared","learning_rate":0.1,"init_constant":1e999,"trees":[{"left":[-1],"right":[-1],"feature":[-1],"threshold":[-2.0],"missing_go_to_left":[false],"values":[[0.0]]}]}"#;
    match Model::from_json(raw) {
        Err(Error::InvalidModel(msg)) => {
            assert!(
                msg.contains("finite") || msg.contains("not valid JSON"),
                "{msg}"
            );
        }
        other => panic!("expected InvalidModel, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// adaboost_classifier (schema 4.8) / adaboost_regressor (schema 4.9)
// ---------------------------------------------------------------------------

fn ada_cls_model(
    n_features: usize,
    classes: Vec<i64>,
    weights: Vec<f64>,
    trees: Vec<Value>,
) -> Value {
    let mut model = envelope("adaboost_classifier", n_features);
    model["classes"] = json!(classes);
    model["weights"] = json!(weights);
    model["trees"] = json!(trees);
    model
}

fn ada_reg_model(n_features: usize, weights: Vec<f64>, trees: Vec<Value>) -> Value {
    let mut model = envelope("adaboost_regressor", n_features);
    model["weights"] = json!(weights);
    model["trees"] = json!(trees);
    model
}

fn ada_binary_split_trees() -> Vec<Value> {
    vec![
        leaf_tree(vec![0.9, 0.1]),
        leaf_tree(vec![0.2, 0.8]),
        split_tree(0, 0.5, false, vec![0.7, 0.3], vec![0.1, 0.9]),
    ]
}

#[test]
fn adaboost_classifier_binary_decision_proba_predict() {
    // weights [1.0, 2.0, 0.5]; trees predict [0, 1, split].
    let value = ada_cls_model(1, vec![0, 1], vec![1.0, 2.0, 0.5], ada_binary_split_trees());
    let model = parse(&value);
    assert_eq!(model.kind(), Kind::AdaBoostClassifier);
    assert_eq!(model.task(), Some(Task::Classification));
    assert_eq!(model.num_classes(), 2);
    assert_eq!(model.num_trees(), 3);
    let predictor = Predictor::new(&model);
    let norm = 1.0 + 2.0 + 0.5;

    // Row [0.0]: split tree goes left (pred 0) -> A0 = 1.0 + 0.5, A1 = 2.0.
    // Schema 4.8: acc0 = A0 - A1, acc1 = A1 - A0; d = -(acc0/norm) + (acc1/norm).
    let acc0_left = 1.5f64 - 2.0f64;
    let acc1_left = 2.0f64 - 1.5f64;
    let d_left = -(acc0_left / norm) + (acc1_left / norm);
    assert_eq!(
        predictor.decision_function_one(&[0.0]).unwrap(),
        vec![d_left]
    );
    let p1 = test_expit(d_left);
    assert_eq!(
        predictor.predict_proba_one(&[0.0]).unwrap(),
        vec![1.0 - p1, p1]
    );
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1.0);

    // Row [1.0]: split tree goes right (pred 1) -> A0 = 1.0, A1 = 2.0 + 0.5.
    let acc0_right = 1.0f64 - 2.5f64;
    let acc1_right = 2.5f64 - 1.0f64;
    let d_right = -(acc0_right / norm) + (acc1_right / norm);
    assert_eq!(
        predictor.decision_function_one(&[1.0]).unwrap(),
        vec![d_right]
    );
    let p1_right = test_expit(d_right);
    assert_eq!(
        predictor.predict_proba_one(&[1.0]).unwrap(),
        vec![1.0 - p1_right, p1_right]
    );
    assert_eq!(predictor.predict_one(&[1.0]).unwrap(), 1.0);

    // Row [0.5] ties the split threshold -> LEFT, same as [0.0].
    assert_eq!(
        predictor.decision_function_one(&[0.5]).unwrap(),
        vec![d_left]
    );

    // Weights tilted toward class 0 -> negative decision -> classes[0].
    let tilted = parse(&ada_cls_model(
        1,
        vec![0, 1],
        vec![2.0, 1.0, 0.5],
        ada_binary_split_trees(),
    ));
    let tilted_predictor = Predictor::new(&tilted);
    let tilted_norm = 2.0 + 1.0 + 0.5;
    // Row [0.0]: A0 = 2.0 + 0.5, A1 = 1.0 -> acc0 = 1.5, acc1 = -1.5.
    let acc0_tilted = 2.5f64 - 1.0f64;
    let acc1_tilted = 1.0f64 - 2.5f64;
    let d_tilted = -(acc0_tilted / tilted_norm) + (acc1_tilted / tilted_norm);
    assert!(d_tilted < 0.0);
    assert_eq!(
        tilted_predictor.decision_function_one(&[0.0]).unwrap(),
        vec![d_tilted]
    );
    assert_eq!(tilted_predictor.predict_one(&[0.0]).unwrap(), 0.0);
    assert_eq!(
        tilted_predictor
            .predict_one_label(&[0.0])
            .unwrap()
            .to_string(),
        "0"
    );

    // Strict d > 0: when d == 0.0 exactly the prediction is classes[0].
    let tie = parse(&ada_cls_model(
        1,
        vec![10, 20],
        vec![1.0, 1.0],
        vec![leaf_tree(vec![0.9, 0.1]), leaf_tree(vec![0.2, 0.8])],
    ));
    let tie_predictor = Predictor::new(&tie);
    assert_eq!(
        tie_predictor.decision_function_one(&[0.0]).unwrap(),
        vec![0.0]
    );
    assert_eq!(
        tie_predictor.predict_proba_one(&[0.0]).unwrap(),
        vec![0.5, 0.5]
    );
    assert_eq!(tie_predictor.predict_one(&[0.0]).unwrap(), 10.0);
}

#[test]
fn adaboost_classifier_multiclass_decision_proba_predict() {
    // weights [1.0, 2.0, 0.5]; per-tree argmax predictions [0, 2, 1].
    let value = ada_cls_model(
        1,
        vec![0, 1, 2],
        vec![1.0, 2.0, 0.5],
        vec![
            leaf_tree(vec![0.9, 0.05, 0.05]),
            leaf_tree(vec![0.1, 0.1, 0.8]),
            leaf_tree(vec![0.2, 0.7, 0.1]),
        ],
    );
    let model = parse(&value);
    assert_eq!(model.num_classes(), 3);
    let predictor = Predictor::new(&model);
    let norm = 3.5;
    // Pin accumulation per estimator in order:
    //   tree0 (+1, -0.5, -0.5), tree1 (-1, -1, +2), tree2 (-0.25, +0.5, -0.25)
    //   => acc = [-0.25, -1.0, 1.25]; decision = acc / 3.5.
    let expected_decision = vec![-0.25 / norm, -1.0 / norm, 1.25 / norm];
    let decision = predictor.decision_function_one(&[0.0]).unwrap();
    assert_eq!(decision, expected_decision);

    // Proba: max-shift softmax over decision / (K - 1).
    let scaled: Vec<f64> = expected_decision.iter().map(|d| d / 2.0).collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|value| (value - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let expected_proba: Vec<f64> = exps.iter().map(|e| e / sum).collect();
    let proba = predictor.predict_proba_one(&[0.0]).unwrap();
    assert_eq!(proba, expected_proba);
    assert!((proba.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // argmax-first over decision -> class 2.
    assert_eq!(argmax(&expected_decision), 2);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 2.0);
    assert_eq!(
        predictor.predict_one_label(&[0.0]).unwrap().to_string(),
        "2"
    );
}

#[test]
fn adaboost_classifier_batch_and_into_apis() {
    // weights [1.5, 2.0, 0.5] (norm 4.0): row [0.0] -> A0=2.0, A1=2.0 -> d=0.0
    // (class 0, strict >); row [1.0] -> A0=1.5, A1=2.5 -> acc0=-1.0, acc1=1.0,
    // d = -(-1.0/4.0) + (1.0/4.0) = 0.5 (class 1).
    let value = ada_cls_model(1, vec![0, 1], vec![1.5, 2.0, 0.5], ada_binary_split_trees());
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 2] = [&[0.0], &[1.0]];
    let d0 = -((2.0f64 - 2.0f64) / 4.0) + ((2.0f64 - 2.0f64) / 4.0);
    let d1 = -((1.5f64 - 2.5f64) / 4.0) + ((2.5f64 - 1.5f64) / 4.0);
    assert_eq!(d0, 0.0);
    assert_eq!(d1, 0.5);

    assert_eq!(predictor.predict_batch(&rows).unwrap(), vec![0.0, 1.0]);
    assert_eq!(
        predictor.decision_function_batch(&rows).unwrap(),
        vec![vec![d0], vec![d1]]
    );
    let mut decision_flat = [9.0f64; 4];
    assert_eq!(
        predictor
            .decision_function_batch_into(&rows, &mut decision_flat)
            .unwrap(),
        2
    );
    assert_eq!(&decision_flat[..2], &[d0, d1]);
    assert_eq!(&decision_flat[2..], &[9.0, 9.0]);

    let p1 = test_expit(d1);
    let proba = predictor.predict_proba_batch(&rows).unwrap();
    assert_eq!(proba, vec![vec![0.5, 0.5], vec![1.0 - p1, p1]]);
    let mut proba_flat = [9.0f64; 6];
    assert_eq!(
        predictor
            .predict_proba_batch_into(&rows, &mut proba_flat)
            .unwrap(),
        4
    );
    assert_eq!(&proba_flat[..4], &[0.5, 0.5, 1.0 - p1, p1]);
    assert_eq!(&proba_flat[4..], &[9.0, 9.0]);

    let mut proba_one = [9.0f64; 3];
    assert_eq!(
        predictor
            .predict_proba_one_into(&[0.0], &mut proba_one)
            .unwrap(),
        2
    );
    assert_eq!(&proba_one[..2], &[0.5, 0.5]);
    assert_eq!(proba_one[2], 9.0);

    let mut decision_one = [9.0f64; 2];
    assert_eq!(
        predictor
            .decision_function_one_into(&[1.0], &mut decision_one)
            .unwrap(),
        1
    );
    assert_eq!(decision_one[0], d1);
    assert_eq!(decision_one[1], 9.0);

    expect_invalid_input(
        predictor.predict_proba_one_into(&[0.0], &mut [0.0]),
        "output buffer",
    );
    expect_invalid_input(
        predictor.decision_function_batch_into(&rows, &mut [0.0]),
        "batch produces 2",
    );

    // Multiclass decision batch has width K = 3.
    let multi = parse(&ada_cls_model(
        1,
        vec![0, 1, 2],
        vec![1.0, 2.0, 0.5],
        vec![
            leaf_tree(vec![0.9, 0.05, 0.05]),
            leaf_tree(vec![0.1, 0.1, 0.8]),
            leaf_tree(vec![0.2, 0.7, 0.1]),
        ],
    ));
    let multi_predictor = Predictor::new(&multi);
    let batch = multi_predictor.decision_function_batch(&rows).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].len(), 3);
    assert_eq!(batch[0], batch[1]);
    let mut flat = [9.0f64; 8];
    assert_eq!(
        multi_predictor
            .decision_function_batch_into(&rows, &mut flat)
            .unwrap(),
        6
    );
    assert_eq!(&flat[6..], &[9.0, 9.0]);
    expect_invalid_input(
        multi_predictor.decision_function_batch_into(&rows, &mut [0.0; 5]),
        "batch produces 6",
    );
}

#[test]
fn adaboost_classifier_rejects_nan_and_inf() {
    let model = parse(&ada_cls_model(
        1,
        vec![0, 1],
        vec![1.0, 1.0],
        vec![leaf_tree(vec![0.9, 0.1]), leaf_tree(vec![0.2, 0.8])],
    ));
    let predictor = Predictor::new(&model);
    expect_invalid_input(
        predictor.predict_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(
        predictor.predict_proba_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(
        predictor.decision_function_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(predictor.predict_one(&[f64::INFINITY]), "infinity");
    expect_invalid_input(
        predictor.predict_proba_one(&[f64::NEG_INFINITY]),
        "infinity",
    );
    expect_invalid_input(
        predictor.predict_batch(&[&[0.0], &[f64::NAN]]),
        "does not accept missing values",
    );
}

#[test]
fn adaboost_regressor_weighted_median() {
    // Weights [1, 1, 2], predictions [10, 1, 5]: sorted (1, w=1), (5, w=2),
    // (10, w=1); cumsum 1, 3, 4; total 4; threshold 2 -> first >= 2 is 5.0.
    let value = ada_reg_model(
        1,
        vec![1.0, 1.0, 2.0],
        vec![
            leaf_tree(vec![10.0]),
            leaf_tree(vec![1.0]),
            leaf_tree(vec![5.0]),
        ],
    );
    let model = parse(&value);
    assert_eq!(model.kind(), Kind::AdaBoostRegressor);
    assert_eq!(model.task(), Some(Task::Regression));
    assert_eq!(model.num_classes(), 1);
    assert_eq!(model.num_trees(), 3);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 5.0);

    // Weights [1, 1, 1], predictions [3, 1, 2]: sorted (1,1), (2,1), (3,1);
    // cumsum 1, 2, 3; total 3; threshold 1.5 -> first >= 1.5 is 2.0.
    let value = ada_reg_model(
        1,
        vec![1.0, 1.0, 1.0],
        vec![
            leaf_tree(vec![3.0]),
            leaf_tree(vec![1.0]),
            leaf_tree(vec![2.0]),
        ],
    );
    let model = parse(&value);
    assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), 2.0);

    // Exact boundary: cumsum == 0.5 * total selects that index (>=).
    // Weights [1, 1], predictions [5, 1]: sorted (1,1), (5,1); cumsum 1, 2;
    // total 2; threshold 1 -> 1.0, regardless of estimator order.
    for trees in [
        vec![leaf_tree(vec![5.0]), leaf_tree(vec![1.0])],
        vec![leaf_tree(vec![1.0]), leaf_tree(vec![5.0])],
    ] {
        let value = ada_reg_model(1, vec![1.0, 1.0], trees);
        let model = parse(&value);
        assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), 1.0);
    }

    // Tied predictions: weights [0.5, 0.5, 1.0], predictions [2, 9, 2]:
    // sorted (2, 0.5), (2, 0.5), (9, 1); cumsum 0.5, 1.0, 2.0; total 2;
    // threshold 1.0 -> 2.0.
    let value = ada_reg_model(
        1,
        vec![0.5, 0.5, 1.0],
        vec![
            leaf_tree(vec![2.0]),
            leaf_tree(vec![9.0]),
            leaf_tree(vec![2.0]),
        ],
    );
    let model = parse(&value);
    assert_eq!(Predictor::new(&model).predict_one(&[0.0]).unwrap(), 2.0);

    // Per-row tree predictions follow routing: weights [3, 1, 2], trees
    // [split f0 <= 0 -> 1.0 else 10.0, 5.0, 2.0].
    // Row [0.5]: preds [10, 5, 2] -> sorted (2,2), (5,1), (10,3);
    // cumsum 2, 3, 6; total 6; threshold 3 -> 5.0.
    // Row [-1.0]/[0.0]: preds [1, 5, 2] -> sorted (1,3), (2,2), (5,1);
    // cumsum 3, 5, 6; total 6; threshold 3 -> 1.0 (first cumsum == 3).
    let value = ada_reg_model(
        1,
        vec![3.0, 1.0, 2.0],
        vec![
            split_tree(0, 0.0, false, vec![1.0], vec![10.0]),
            leaf_tree(vec![5.0]),
            leaf_tree(vec![2.0]),
        ],
    );
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(predictor.predict_one(&[0.5]).unwrap(), 5.0);
    assert_eq!(predictor.predict_one(&[-1.0]).unwrap(), 1.0);
    assert_eq!(predictor.predict_one(&[0.0]).unwrap(), 1.0);

    // Batch agrees with per-row prediction and supports into-buffers.
    let rows: [&[f64]; 2] = [&[0.0], &[0.5]];
    assert_eq!(predictor.predict_batch(&rows).unwrap(), vec![1.0, 5.0]);
    let mut flat = [9.0f64; 4];
    assert_eq!(predictor.predict_batch_into(&rows, &mut flat).unwrap(), 2);
    assert_eq!(&flat[..2], &[1.0, 5.0]);
    assert_eq!(&flat[2..], &[9.0, 9.0]);
    expect_invalid_input(
        predictor.predict_batch_into(&rows, &mut [0.0]),
        "batch produces 2",
    );

    // AdaBoost regressor rejects NaN and inf and has no probability /
    // decision outputs.
    expect_invalid_input(
        predictor.predict_one(&[f64::NAN]),
        "does not accept missing values",
    );
    expect_invalid_input(predictor.predict_one(&[f64::INFINITY]), "infinity");
    expect_invalid_input(predictor.predict_proba_one(&[0.0]), "predict_proba");
    expect_invalid_input(predictor.decision_function_one(&[0.0]), "decision_function");
    expect_invalid_input(predictor.score_samples_one(&[0.0]), "score_samples");
    expect_invalid_input(predictor.predict_one_label(&[0.0]), "classifiers");
}

#[test]
fn adaboost_guards() {
    let reg_tree = || vec![leaf_tree(vec![1.0])];
    let cls_tree = || vec![leaf_tree(vec![0.9, 0.1])];

    // trees / weights length mismatch.
    assert_invalid_model(
        &ada_cls_model(1, vec![0, 1], vec![1.0, 2.0], cls_tree()),
        "length 1",
    );
    assert_invalid_model(&ada_reg_model(1, vec![1.0], vec![]), "length 0");

    // weights guards.
    assert_invalid_model(
        &ada_cls_model(1, vec![0, 1], vec![], vec![]),
        "at least one estimator weight",
    );
    assert_invalid_model(
        &ada_cls_model(1, vec![0, 1], vec![0.0], cls_tree()),
        "must be a positive estimator weight",
    );
    assert_invalid_model(
        &ada_reg_model(1, vec![-1.0], reg_tree()),
        "must be a positive estimator weight",
    );
    let mut non_number = ada_reg_model(1, vec![1.0], reg_tree());
    non_number["weights"] = json!(["heavy"]);
    assert_invalid_model(&non_number, "must be a number");
    let mut no_weights = ada_reg_model(1, vec![1.0], reg_tree());
    no_weights.as_object_mut().unwrap().remove("weights");
    assert_invalid_model(&no_weights, "weights");
    let mut no_trees = ada_cls_model(1, vec![0, 1], vec![1.0], cls_tree());
    no_trees.as_object_mut().unwrap().remove("trees");
    assert_invalid_model(&no_trees, "trees");

    // classes guards for the classifier.
    let mut no_classes = ada_cls_model(1, vec![0, 1], vec![1.0], cls_tree());
    no_classes.as_object_mut().unwrap().remove("classes");
    assert_invalid_model(&no_classes, "classes");
    assert_invalid_model(
        &ada_cls_model(1, vec![0], vec![1.0], cls_tree()),
        "at least 2",
    );

    // Value row widths: classifier trees carry K proportions, regressor
    // trees carry one leaf value.
    assert_invalid_model(
        &ada_cls_model(1, vec![0, 1], vec![1.0], vec![leaf_tree(vec![1.0])]),
        "expected 2 value columns",
    );
    assert_invalid_model(
        &ada_reg_model(1, vec![1.0], vec![leaf_tree(vec![1.0, 2.0])]),
        "expected 1 value columns",
    );
}

// ---------------------------------------------------------------------------
// Named-feature API (schema 5, sibling named.rs pattern)
// ---------------------------------------------------------------------------

#[test]
fn named_feature_api_resolves_pairs_and_absent_names() {
    let mut value = envelope("decision_tree", 2);
    value["task"] = json!("classification");
    value["feature_names"] = json!(["age", "income"]);
    value["classes"] = json!([0, 1]);
    // Root splits feature 1 ("income") at 100.0.
    value["tree"] = split_tree(1, 100.0, false, vec![0.8, 0.2], vec![0.1, 0.9]);
    let model = parse(&value);
    assert_eq!(model.feature_names(), ["age", "income"]);
    let predictor = Predictor::new(&model);

    // Pairs may arrive in any order.
    let left = predictor
        .predict_proba_one_named(&[("income", 100.0), ("age", 5.0)])
        .unwrap();
    assert_eq!(left, vec![0.8, 0.2]);
    let right = predictor
        .predict_proba_one_named(&[("age", 5.0), ("income", 200.0)])
        .unwrap();
    assert_eq!(right, vec![0.1, 0.9]);
    assert_eq!(
        predictor
            .predict_one_named(&[("income", 100.0), ("age", 5.0)])
            .unwrap(),
        0.0
    );
    assert_eq!(
        predictor
            .predict_one_named(&[("age", 5.0), ("income", 200.0)])
            .unwrap(),
        1.0
    );
    assert_eq!(
        predictor
            .predict_one_label_named(&[("income", 200.0), ("age", 5.0)])
            .unwrap()
            .to_string(),
        "1"
    );

    // Absent names become NaN: same result as the positional row with NaN in
    // that slot (this tree routes NaN right since missing_go_to_left=false).
    let absent = predictor.predict_proba_one_named(&[("age", 5.0)]).unwrap();
    assert_eq!(
        absent,
        predictor.predict_proba_one(&[5.0, f64::NAN]).unwrap()
    );
    assert_eq!(absent, vec![0.1, 0.9]);
    assert_eq!(
        predictor.predict_proba_one_named(&[]).unwrap(),
        predictor.predict_proba_one(&[f64::NAN, f64::NAN]).unwrap()
    );

    // Unknown / duplicate names are InvalidInput.
    expect_invalid_input(
        predictor.predict_one_named(&[("height", 1.0)]),
        "unknown feature name",
    );
    expect_invalid_input(
        predictor.predict_one_named(&[("income", 1.0), ("income", 2.0)]),
        "duplicate feature name",
    );
    expect_invalid_input(
        predictor.predict_proba_one_named(&[("height", 1.0)]),
        "unknown feature name",
    );

    // Models without feature names reject named prediction.
    let unnamed = parse(&dt_cls_json());
    let unnamed_predictor = Predictor::new(&unnamed);
    expect_invalid_input(
        unnamed_predictor.predict_one_named(&[("age", 1.0)]),
        "feature_names",
    );
    expect_invalid_input(
        unnamed_predictor.predict_proba_one_named(&[]),
        "feature_names",
    );
}

#[test]
fn named_api_delegates_to_decision_and_score_paths() {
    // gradient_boosting_classifier: decision_function and predict_proba.
    let mut value = gbc_model(
        1,
        vec![0, 1],
        "log_loss",
        0.1,
        vec![0.25, 0.75],
        vec![vec![split_tree(0, 0.5, false, vec![-1.0], vec![2.0])]],
    );
    value["feature_names"] = json!(["f0"]);
    let model = parse(&value);
    let predictor = Predictor::new(&model);
    assert_eq!(
        predictor
            .decision_function_one_named(&[("f0", 0.0)])
            .unwrap(),
        predictor.decision_function_one(&[0.0]).unwrap()
    );
    assert_eq!(
        predictor.predict_proba_one_named(&[("f0", 2.0)]).unwrap(),
        predictor.predict_proba_one(&[2.0]).unwrap()
    );
    assert_eq!(
        predictor.predict_one_named(&[("f0", 2.0)]).unwrap(),
        predictor.predict_one(&[2.0]).unwrap()
    );
    assert_eq!(
        predictor.predict_one_label_named(&[("f0", 2.0)]).unwrap(),
        ClassLabel::Number(serde_json::Number::from(1))
    );
    // GBC rejects missing values, so an absent feature (-> NaN) is rejected
    // by the delegated positional call.
    expect_invalid_input(
        predictor.decision_function_one_named(&[]),
        "does not accept missing values",
    );

    // isolation_forest: score_samples named (inf accepted).
    let mut iso = iso_model(
        2,
        vec![iso_split_tree(0, 0.0, false, 1.0, 2.0)],
        json!(null),
        2.0,
        0.5,
    );
    iso["feature_names"] = json!(["a", "b"]);
    let iso_parsed = parse(&iso);
    let iso_predictor = Predictor::new(&iso_parsed);
    assert_eq!(
        iso_predictor
            .score_samples_one_named(&[("b", 0.0), ("a", f64::INFINITY)])
            .unwrap(),
        iso_predictor
            .score_samples_one(&[f64::INFINITY, 0.0])
            .unwrap()
    );
    assert_eq!(
        iso_predictor
            .decision_function_one_named(&[("a", 0.0), ("b", 0.0)])
            .unwrap(),
        iso_predictor.decision_function_one(&[0.0, 0.0]).unwrap()
    );
}
