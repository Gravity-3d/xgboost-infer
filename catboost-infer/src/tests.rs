use crate::{Error, Model, Predictor};
use serde_json::{json, Value};

fn float_feature(index: usize, borders: &[f64], treatment: &str) -> Value {
    json!({
        "borders": borders,
        "feature_id": "",
        "feature_index": index,
        "flat_feature_index": index,
        "has_nans": false,
        "nan_value_treatment": treatment,
    })
}

fn float_split(feature: usize, border: f64) -> Value {
    json!({
        "border": border,
        "float_feature_index": feature,
        "split_index": 0,
        "split_type": "FloatFeature",
    })
}

fn tree(splits: Vec<Value>, leaf_values: Vec<f64>) -> Value {
    let leaf_weights = vec![1.0; leaf_values.len()];
    json!({
        "leaf_values": leaf_values,
        "leaf_weights": leaf_weights,
        "splits": splits,
    })
}

fn build_model(
    objective: &str,
    features: Vec<Value>,
    trees: Vec<Value>,
    scale: f64,
    bias: Vec<f64>,
    class_names: Option<Vec<i64>>,
) -> String {
    let mut model_info = json!({
        "params": {
            "loss_function": { "type": objective, "params": {} }
        }
    });
    if let Some(names) = class_names {
        model_info
            .as_object_mut()
            .expect("model_info is an object")
            .insert("class_params".to_string(), json!({ "class_names": names }));
    }
    json!({
        "features_info": { "float_features": features },
        "model_info": model_info,
        "oblivious_trees": trees,
        "scale_and_bias": [scale, bias],
    })
    .to_string()
}

fn parse_model(text: &str) -> Model {
    Model::from_str(text).expect("valid test model")
}

fn scalar_model(
    features: Vec<Value>,
    splits: Vec<Value>,
    leaves: Vec<f64>,
    scale: f64,
    bias: f64,
) -> Model {
    parse_model(&build_model(
        "RMSE",
        features,
        vec![tree(splits, leaves)],
        scale,
        vec![bias],
        None,
    ))
}

fn predict_one(model: &Model, row: &[f64]) -> f64 {
    Predictor::new(model).predict_one(row).expect("prediction")
}

fn assert_invalid_model(text: &str, needle: &str) {
    match Model::from_str(text) {
        Err(Error::InvalidModel(message)) => {
            assert!(
                message
                    .to_ascii_lowercase()
                    .contains(&needle.to_ascii_lowercase()),
                "expected message containing {needle:?}, got {message:?}"
            );
        }
        other => panic!("expected InvalidModel, got {other:?}"),
    }
}

#[test]
fn lsb_first_leaf_indexing() {
    let model = scalar_model(
        vec![
            float_feature(0, &[0.5], "AsIs"),
            float_feature(1, &[0.5], "AsIs"),
        ],
        vec![float_split(0, 0.5), float_split(1, 0.5)],
        vec![-10.0, 1.0, 2.0, 3.0],
        1.0,
        0.0,
    );
    // Level 0 (feature 0) is bit 0; level 1 (feature 1) is bit 1. An MSB-first
    // interpretation would swap the middle two outcomes.
    assert_eq!(predict_one(&model, &[0.0, 0.0]), -10.0);
    assert_eq!(predict_one(&model, &[1.0, 0.0]), 1.0);
    assert_eq!(predict_one(&model, &[0.0, 1.0]), 2.0);
    assert_eq!(predict_one(&model, &[1.0, 1.0]), 3.0);
}

#[test]
fn border_comparison_is_strict_and_f32_quantized() {
    let model = scalar_model(
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    let next_up = f32::from_bits(0.5f32.to_bits() + 1) as f64;
    let next_down = f32::from_bits(0.5f32.to_bits() - 1) as f64;
    // Equality with the border takes bit 0 (strict `>`).
    assert_eq!(predict_one(&model, &[0.5]), -1.0);
    // Sub-f32 f64 wiggles collapse to 0.5f32 and still take bit 0.
    assert_eq!(predict_one(&model, &[0.5 + 1e-12]), -1.0);
    assert_eq!(predict_one(&model, &[0.5 - 1e-12]), -1.0);
    // Adjacent f32 values straddle the border.
    assert_eq!(predict_one(&model, &[next_up]), 2.0);
    assert_eq!(predict_one(&model, &[next_down]), -1.0);
    assert_eq!(predict_one(&model, &[0.5 + 1e-6]), 2.0);
}

#[test]
fn nan_treatment_routing() {
    let as_is = scalar_model(
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    assert_eq!(predict_one(&as_is, &[f64::NAN]), -1.0);

    let as_false = scalar_model(
        vec![float_feature(0, &[0.5], "AsFalse")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    assert_eq!(predict_one(&as_false, &[f64::NAN]), -1.0);

    let as_true = scalar_model(
        vec![float_feature(0, &[0.5], "AsTrue")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    assert_eq!(predict_one(&as_true, &[f64::NAN]), 2.0);
    assert_eq!(predict_one(&as_true, &[0.0]), -1.0);
}

#[test]
fn infinities_follow_ieee_comparison() {
    let model = scalar_model(
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    assert_eq!(predict_one(&model, &[f64::INFINITY]), 2.0);
    assert_eq!(predict_one(&model, &[f64::NEG_INFINITY]), -1.0);
}

#[test]
fn multiclass_leaf_major_layout_and_softmax() {
    let model = parse_model(&build_model(
        "MultiClass",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(
            vec![float_split(0, 0.5)],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        )],
        1.0,
        vec![0.0, 0.0, 0.0],
        Some(vec![10, 20, 30]),
    ));
    assert_eq!(model.objective(), "MultiClass");
    assert_eq!(model.num_classes(), 3);
    assert_eq!(model.num_features(), 1);
    assert_eq!(model.num_trees(), 1);

    let predictor = Predictor::new(&model);
    let left = predictor.predict_one_multi(&[0.0]).unwrap();
    assert_eq!(left.len(), 3);
    for value in &left {
        assert!((*value - 1.0 / 3.0).abs() < 1e-12);
    }
    assert!((left.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let right = predictor.predict_one_multi(&[1.0]).unwrap();
    let raw: [f64; 3] = [1.0, 2.0, 3.0];
    let max = 3.0;
    let exp: Vec<f64> = raw.iter().map(|value| (value - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    for (got, want) in right.iter().zip(exp.iter()) {
        assert!((*got - want / sum).abs() < 1e-12);
    }
    assert!((right.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    // Leaf-major layout: leaf 1 values are [1, 2, 3], not class-major.
    assert!(right[0] < right[1] && right[1] < right[2]);

    assert!(matches!(
        predictor.predict_one(&[0.0]),
        Err(Error::InvalidInput(message)) if message.contains("predict_one_multi")
    ));
    let batch = predictor.predict_batch(&[&[0.0], &[1.0]]).unwrap();
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|row| row.len() == 3));
}

#[test]
fn scale_bias_and_logloss_objective() {
    let reg = scalar_model(
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        2.5,
        -0.25,
    );
    assert_eq!(predict_one(&reg, &[0.0]), -2.75);
    assert_eq!(predict_one(&reg, &[1.0]), 4.75);

    let binary = parse_model(&build_model(
        "Logloss",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(0, 0.5)], vec![-0.5, 0.5])],
        1.0,
        vec![0.0],
        Some(vec![0, 1]),
    ));
    assert_eq!(binary.objective(), "Logloss");
    assert_eq!(binary.num_classes(), 1);
    let predictor = Predictor::new(&binary);
    let left = predictor.predict_one(&[0.0]).unwrap();
    let right = predictor.predict_one(&[1.0]).unwrap();
    let expected_left = 1.0 / (1.0 + 0.5f64.exp());
    let expected_right = 1.0 / (1.0 + (-0.5f64).exp());
    assert!((left - expected_left).abs() < 1e-12);
    assert!((right - expected_right).abs() < 1e-12);
    let multi = predictor.predict_one_multi(&[0.0]).unwrap();
    assert_eq!(multi.len(), 1);
    assert!((multi[0] - expected_left).abs() < 1e-12);
    let batch = predictor.predict_batch(&[&[0.0], &[1.0]]).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].len(), 1);
}

#[test]
fn integer_scale_and_bias_numbers_parse() {
    let text = r#"{
      "features_info": {
        "float_features": [
          {
            "borders": [0.5],
            "feature_id": "",
            "feature_index": 0,
            "flat_feature_index": 0,
            "has_nans": false,
            "nan_value_treatment": "AsIs"
          }
        ]
      },
      "model_info": { "params": { "loss_function": { "type": "RMSE" } } },
      "oblivious_trees": [
        {
          "leaf_values": [-1, 2],
          "leaf_weights": [1, 1],
          "splits": [
            {
              "border": 0.5,
              "float_feature_index": 0,
              "split_index": 0,
              "split_type": "FloatFeature"
            }
          ]
        }
      ],
      "scale_and_bias": [1, [0]]
    }"#;
    let model = parse_model(text);
    assert_eq!(predict_one(&model, &[0.0]), -1.0);
    assert_eq!(predict_one(&model, &[1.0]), 2.0);
}

#[test]
fn from_json_alias_matches_from_str() {
    let text = build_model(
        "RMSE",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    let from_str = Model::from_str(&text).expect("from_str");
    let from_json = Model::from_json(&text).expect("from_json");
    assert_eq!(from_str.num_features(), from_json.num_features());
    assert_eq!(from_str.num_classes(), from_json.num_classes());
    assert_eq!(from_str.objective(), from_json.objective());
    assert_eq!(from_str.num_trees(), from_json.num_trees());
}

#[test]
fn clean_rejections_for_unsupported_models() {
    assert_invalid_model("not json at all", "not valid json");
    assert_invalid_model("[1, 2, 3]", "top-level JSON value must be an object");

    let non_oblivious = json!({
        "features_info": { "float_features": [float_feature(0, &[0.5], "AsIs")] },
        "model_info": { "params": { "loss_function": { "type": "RMSE" } } },
        "trees": [],
        "scale_and_bias": [1, [0]],
    })
    .to_string();
    assert_invalid_model(&non_oblivious, "oblivious");

    let categorical = json!({
        "features_info": {
            "float_features": [float_feature(0, &[0.5], "AsIs")],
            "categorical_features": [],
        },
        "model_info": { "params": { "loss_function": { "type": "RMSE" } } },
        "oblivious_trees": [tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        "scale_and_bias": [1, [0]],
    })
    .to_string();
    assert_invalid_model(&categorical, "categorical");

    let one_hot = json!({
        "features_info": { "float_features": [float_feature(0, &[0.5], "AsIs")] },
        "model_info": { "params": { "loss_function": { "type": "RMSE" } } },
        "oblivious_trees": [{
            "leaf_values": [-1.0, 2.0],
            "leaf_weights": [1.0, 1.0],
            "splits": [{
                "border": 0.5,
                "cat_feature_index": 0,
                "float_feature_index": 0,
                "split_index": 0,
                "split_type": "OneHotFeature",
                "value": 1,
            }],
        }],
        "scale_and_bias": [1, [0]],
    })
    .to_string();
    assert_invalid_model(&one_hot, "split_type");

    let quantile = build_model(
        "Quantile",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&quantile, "unsupported loss_function");

    let bad_leaves = build_model(
        "RMSE",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&bad_leaves, "leaf_values");

    let bad_feature = build_model(
        "RMSE",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(1, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&bad_feature, "out of range");

    let empty_trees = build_model(
        "RMSE",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&empty_trees, "no trees");

    let non_f32_border = build_model(
        "RMSE",
        vec![float_feature(0, &[0.1], "AsIs")],
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&non_f32_border, "f32");

    let non_f32_split_border = build_model(
        "RMSE",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(0, 0.1)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&non_f32_split_border, "f32");

    let bad_logloss = build_model(
        "Logloss",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        Some(vec![0, 1, 2]),
    );
    assert_invalid_model(&bad_logloss, "class_names");

    let multi_no_classes = build_model(
        "MultiClass",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(
            vec![float_split(0, 0.5)],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        )],
        1.0,
        vec![0.0, 0.0, 0.0],
        None,
    );
    assert_invalid_model(&multi_no_classes, "class_params");

    let mut duplicate_flat = vec![
        float_feature(0, &[0.5], "AsIs"),
        float_feature(1, &[0.5], "AsIs"),
    ];
    duplicate_flat[1]["flat_feature_index"] = json!(0);
    let duplicate = build_model(
        "RMSE",
        duplicate_flat,
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&duplicate, "duplicate");

    let mut swapped_flat = vec![
        float_feature(0, &[0.5], "AsIs"),
        float_feature(1, &[0.5], "AsIs"),
    ];
    swapped_flat[0]["flat_feature_index"] = json!(1);
    swapped_flat[1]["flat_feature_index"] = json!(0);
    let inconsistent_flat = build_model(
        "RMSE",
        swapped_flat,
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&inconsistent_flat, "inconsistent");

    let mut out_of_range_flat = vec![float_feature(0, &[0.5], "AsIs")];
    out_of_range_flat[0]["flat_feature_index"] = json!(5);
    let out_of_range = build_model(
        "RMSE",
        out_of_range_flat,
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&out_of_range, "flat_feature_index");

    let mut inconsistent_feature = vec![float_feature(0, &[0.5], "AsIs")];
    inconsistent_feature[0]["feature_index"] = json!(3);
    let inconsistent = build_model(
        "RMSE",
        inconsistent_feature,
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&inconsistent, "feature_index");

    let bad_treatment = build_model(
        "RMSE",
        vec![float_feature(0, &[0.5], "Nope")],
        vec![tree(vec![float_split(0, 0.5)], vec![-1.0, 2.0])],
        1.0,
        vec![0.0],
        None,
    );
    assert_invalid_model(&bad_treatment, "nan_value_treatment");
}

#[test]
fn wrong_row_width_is_invalid_input_on_every_path() {
    let scalar = scalar_model(
        vec![
            float_feature(0, &[0.5], "AsIs"),
            float_feature(1, &[0.5], "AsIs"),
        ],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    let predictor = Predictor::new(&scalar);
    let rows: [&[f64]; 3] = [&[], &[0.0], &[0.0, 0.0, 0.0]];
    for row in rows {
        assert!(matches!(
            predictor.predict_one(row),
            Err(Error::InvalidInput(message)) if message.contains("feature")
        ));
        assert!(matches!(
            predictor.predict_one_multi(row),
            Err(Error::InvalidInput(message)) if message.contains("feature")
        ));
        assert!(matches!(
            predictor.predict_batch(&[row]),
            Err(Error::InvalidInput(message)) if message.contains("feature")
        ));
    }
    assert_eq!(predictor.predict_one(&[0.0, 0.0]).unwrap(), -1.0);
    assert_eq!(
        predictor.predict_one_multi(&[0.0, 0.0]).unwrap(),
        vec![-1.0]
    );

    let multi = parse_model(&build_model(
        "MultiClass",
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![tree(
            vec![float_split(0, 0.5)],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        )],
        1.0,
        vec![0.0, 0.0, 0.0],
        Some(vec![0, 1, 2]),
    ));
    let multi_predictor = Predictor::new(&multi);
    assert!(matches!(
        multi_predictor.predict_one(&[0.2]),
        Err(Error::InvalidInput(message)) if message.contains("predict_one_multi")
    ));
    assert!(matches!(
        multi_predictor.predict_one_multi(&[0.2, 0.3]),
        Err(Error::InvalidInput(message)) if message.contains("feature")
    ));
}

fn multiclass_into_model() -> Model {
    parse_model(&build_model(
        "MultiClass",
        vec![
            float_feature(0, &[0.5, -0.25], "AsTrue"),
            float_feature(1, &[0.0], "AsIs"),
        ],
        vec![
            tree(
                vec![float_split(0, 0.5), float_split(1, 0.0)],
                vec![
                    0.0, 0.5, -0.5, 0.25, 1.0, 0.75, -1.0, 0.1, 2.0, 0.3, -0.2, 0.9,
                ],
            ),
            tree(
                vec![float_split(0, -0.25)],
                vec![1.0, -1.0, 2.0, 0.5, 0.0, -0.75],
            ),
        ],
        1.25,
        vec![0.1, -0.2, 0.3],
        Some(vec![0, 1, 2]),
    ))
}

fn deep_into_model() -> Model {
    let features = vec![
        float_feature(0, &[0.5], "AsIs"),
        float_feature(1, &[-1.0], "AsFalse"),
        float_feature(2, &[2.0], "AsTrue"),
    ];
    let mut splits = Vec::new();
    for level in 0..6 {
        let feature = level % 3;
        let border = match feature {
            0 => 0.5,
            1 => -1.0,
            _ => 2.0,
        };
        splits.push(float_split(feature, border));
    }
    let leaves: Vec<f64> = (0..64).map(|i| (i as f64) * 0.125 - 3.0).collect();
    parse_model(&build_model(
        "RMSE",
        features,
        vec![tree(splits, leaves)],
        0.75,
        vec![0.5],
        None,
    ))
}

#[test]
fn predict_one_into_and_batch_into_match_vec_apis_bitwise() {
    let model = multiclass_into_model();
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 5] = [
        &[0.0, 1.0],
        &[1.0, -1.0],
        &[f64::NAN, 0.0],
        &[0.25, f64::INFINITY],
        &[-0.5, -2.0],
    ];
    for row in rows {
        let expected = predictor.predict_one_multi(row).unwrap();
        assert_eq!(expected.len(), 3);
        let mut out = [f64::NAN; 5];
        let written = predictor.predict_one_into(row, &mut out).unwrap();
        assert_eq!(written, 3);
        for (got, want) in out[..3].iter().zip(expected.iter()) {
            assert_eq!(got.to_bits(), want.to_bits(), "row {row:?}");
        }
        assert!(out[3].is_nan() && out[4].is_nan());
    }
    let expected_batch = predictor.predict_batch(&rows).unwrap();
    let mut flat = vec![f64::NAN; rows.len() * 3];
    let written = predictor.predict_batch_into(&rows, &mut flat).unwrap();
    assert_eq!(written, rows.len() * 3);
    for (got_row, want_row) in flat.chunks_exact(3).zip(expected_batch.iter()) {
        for (got, want) in got_row.iter().zip(want_row.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    let deep = deep_into_model();
    let dp = Predictor::new(&deep);
    let deep_rows: [&[f64]; 4] = [
        &[0.0, 0.0, 0.0],
        &[1.0, 2.0, 3.0],
        &[f64::NAN, -1.0, 2.0],
        &[0.5, f64::NEG_INFINITY, f64::INFINITY],
    ];
    let want_deep = dp.predict_batch(&deep_rows).unwrap();
    let mut deep_flat = vec![0.0; deep_rows.len()];
    assert_eq!(
        dp.predict_batch_into(&deep_rows, &mut deep_flat).unwrap(),
        deep_rows.len()
    );
    for (i, (got, want)) in deep_flat.iter().zip(want_deep.iter()).enumerate() {
        assert_eq!(got.to_bits(), want[0].to_bits(), "deep row {i}");
    }
    let want_single = dp.predict_one(&[1.0, 2.0, 3.0]).unwrap();
    let mut one = [0.0f64; 1];
    assert_eq!(dp.predict_one_into(&[1.0, 2.0, 3.0], &mut one).unwrap(), 1);
    assert_eq!(one[0].to_bits(), want_single.to_bits());
}

#[test]
fn into_apis_report_invalid_input_without_panicking() {
    let model = multiclass_into_model();
    let predictor = Predictor::new(&model);
    let mut out = [0.0f64; 3];
    match predictor.predict_one_into(&[], &mut out) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    match predictor.predict_one_into(&[0.0, 0.0, 0.0], &mut out) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    let mut small = [0.0f64; 2];
    match predictor.predict_one_into(&[0.0, 0.0], &mut small) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("output"), "{msg}"),
        other => panic!("expected InvalidInput for small out, got {other:?}"),
    }
    let rows: [&[f64]; 2] = [&[0.0, 1.0], &[1.0, 0.0]];
    let mut one_short = [0.0f64; 5];
    assert!(matches!(
        predictor.predict_batch_into(&rows, &mut one_short),
        Err(Error::InvalidInput(msg)) if msg.contains("output")
    ));
    let bad_last: [&[f64]; 3] = [&[0.0, 1.0], &[1.0, 0.0], &[0.0]];
    let mut empty: [f64; 0] = [];
    match predictor.predict_batch_into(&bad_last, &mut empty) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("expected InvalidInput for bad row, got {other:?}"),
    }
    let bad_first: [&[f64]; 2] = [&[0.0], &[1.0, 0.0]];
    let mut big = [0.0f64; 12];
    assert!(matches!(
        predictor.predict_batch_into(&bad_first, &mut big),
        Err(Error::InvalidInput(msg)) if msg.contains("feature")
    ));
    let empty_rows: [&[f64]; 0] = [];
    let mut none = [0.0f64; 0];
    assert_eq!(
        predictor
            .predict_batch_into(&empty_rows, &mut none)
            .unwrap(),
        0
    );

    let scalar = scalar_model(
        vec![float_feature(0, &[0.5], "AsIs")],
        vec![float_split(0, 0.5)],
        vec![-1.0, 2.0],
        1.0,
        0.0,
    );
    let sp = Predictor::new(&scalar);
    let mut one = [0.0f64; 1];
    assert_eq!(sp.predict_one_into(&[0.0], &mut one).unwrap(), 1);
    assert_eq!(one[0].to_bits(), (-1.0f64).to_bits());
    let mut no_out: [f64; 0] = [];
    assert!(matches!(
        sp.predict_one_into(&[0.0], &mut no_out),
        Err(Error::InvalidInput(msg)) if msg.contains("output")
    ));
}

#[test]
fn batch_into_matches_sequential_row_loop_bitwise() {
    let model = multiclass_into_model();
    let predictor = Predictor::new(&model);
    let data: Vec<[f64; 2]> = (0..90)
        .map(|i| {
            let a = if i % 17 == 0 {
                f64::NAN
            } else {
                (i as f64 - 31.0) / 6.0
            };
            let b = if i % 19 == 0 {
                f64::INFINITY
            } else {
                (i as f64 - 20.0) / 9.0
            };
            [a, b]
        })
        .collect();
    let rows: Vec<&[f64]> = data.iter().map(|row| &row[..]).collect();
    let mut flat = vec![f64::NAN; rows.len() * 3];
    let written = predictor.predict_batch_into(&rows, &mut flat).unwrap();
    assert_eq!(written, rows.len() * 3);
    for (index, row) in rows.iter().enumerate() {
        let want = predictor.predict_one_multi(row).unwrap();
        let got = &flat[index * 3..index * 3 + 3];
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "row {index}");
        }
    }

    let deep = deep_into_model();
    let dp = Predictor::new(&deep);
    let deep_data: Vec<[f64; 3]> = (0..80)
        .map(|i| {
            let a = if i % 13 == 0 {
                f64::NAN
            } else {
                (i as f64 - 40.0) / 5.0
            };
            let b = if i % 7 == 0 {
                f64::NEG_INFINITY
            } else {
                (i as f64) / 4.0 - 8.0
            };
            let c = if i % 11 == 0 {
                2.0
            } else {
                (i as f64 - 25.0) / 3.0
            };
            [a, b, c]
        })
        .collect();
    let deep_rows: Vec<&[f64]> = deep_data.iter().map(|row| &row[..]).collect();
    let mut deep_flat = vec![0.0; deep_rows.len()];
    assert_eq!(
        dp.predict_batch_into(&deep_rows, &mut deep_flat).unwrap(),
        deep_rows.len()
    );
    for (index, row) in deep_rows.iter().enumerate() {
        let want = dp.predict_one(row).unwrap();
        assert_eq!(
            deep_flat[index].to_bits(),
            want.to_bits(),
            "deep row {index}"
        );
    }
}
