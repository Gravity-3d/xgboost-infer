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
