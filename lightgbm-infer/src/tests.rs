use crate::{Error, Model, Predictor};

fn regression_model(tree: &str) -> String {
    format!(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nobjective=regression\n\nTree=0\n{tree}"
    )
}

fn one_split(threshold: &str, decision_type: &str) -> String {
    regression_model(&format!(
        "num_leaves=2\nsplit_feature=0\nthreshold={threshold}\ndecision_type={decision_type}\nleft_child=-1\nright_child=-2\nleaf_value=-1 2\n"
    ))
}

fn predict(model_text: &str, row: &[f64]) -> f64 {
    let model = Model::from_str(model_text).expect("valid test model");
    Predictor::new(&model).predict_one(row).expect("prediction")
}

#[test]
fn numerical_threshold_equality_and_magic_threshold() {
    let ordinary = one_split("0.5", "2");
    assert_eq!(predict(&ordinary, &[0.5]), -1.0);
    assert_eq!(predict(&ordinary, &[0.5000000000000001]), 2.0);

    let magic_threshold = "-1.0000000180025095e-35";
    let magic = one_split(magic_threshold, "2");
    let threshold: f64 = magic_threshold.parse().unwrap();
    assert_eq!(predict(&magic, &[threshold]), 2.0);
    assert_eq!(predict(&magic, &[-1.1e-35]), -1.0);
}

#[test]
fn nan_missing_type_and_default_left() {
    // missing_type 0 substitutes zero, rather than following default_left.
    assert_eq!(predict(&one_split("-1.0", "2"), &[f64::NAN]), 2.0);
    // missing_type 2 uses default_left (both false and true are covered).
    assert_eq!(predict(&one_split("-1.0", "10"), &[f64::NAN]), -1.0);
    assert_eq!(predict(&one_split("0.5", "8"), &[f64::NAN]), 2.0);
}

fn categorical_model(decision_type: &str) -> String {
    regression_model(&format!(
        "num_leaves=2\nsplit_feature=0\nthreshold=0\ndecision_type={decision_type}\nleft_child=-1\nright_child=-2\nleaf_value=-1 2\ncat_boundaries=0 1\ncat_threshold=5\n"
    ))
}

#[test]
fn categorical_bitset_unseen_and_nan() {
    let model = categorical_model("1");
    assert_eq!(predict(&model, &[0.0]), -1.0);
    assert_eq!(predict(&model, &[1.0]), 2.0);
    assert_eq!(predict(&model, &[2.0]), -1.0);
    assert_eq!(predict(&model, &[3.0]), 2.0);
    assert_eq!(predict(&model, &[32.0]), 2.0);
    assert_eq!(predict(&model, &[f64::NAN]), 2.0);
    assert_eq!(predict(&categorical_model("3"), &[f64::NAN]), -1.0);
}

#[test]
fn categorical_words_are_assigned_by_node_index() {
    // The path visits node 2 before node 1. Node 1 owns word 0 and node 2
    // owns word 1, irrespective of that walk order.
    let text = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=2\nobjective=regression\n\nTree=0\nnum_leaves=4\nsplit_feature=0 2 1\nthreshold=0 0 0\ndecision_type=2 1 1\nleft_child=2 -3 1\nright_child=-1 -4 -2\nleaf_value=10 20 30 40\ncat_boundaries=0 1 2\ncat_threshold=1 2\n";
    assert_eq!(predict(text, &[0.0, 1.0, 0.0]), 30.0);
}

fn constant_tree(index: usize, value: f64) -> String {
    format!(
        "Tree={index}\nnum_leaves=2\nsplit_feature=0\nthreshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value={value} {value}\n\n"
    )
}

#[test]
fn multiclass_class_striding_and_scalar_error() {
    let text = format!(
        "tree\nversion=v4\nnum_class=2\nnum_tree_per_iteration=2\nmax_feature_idx=0\nobjective=multiclass num_class:2\n\n{}{}{}{}",
        constant_tree(0, 1.0),
        constant_tree(1, 3.0),
        constant_tree(2, 2.0),
        constant_tree(3, 5.0)
    );
    let model = Model::from_str(&text).expect("valid multiclass model");
    assert_eq!(model.num_classes(), 2);
    let predictor = Predictor::new(&model);
    let out = predictor.predict_one_multi(&[0.0]).unwrap();
    let expected0 = 1.0 / (1.0 + 5.0f64.exp());
    assert!((out[0] - expected0).abs() < 1e-12);
    assert!((out[1] - (1.0 - expected0)).abs() < 1e-12);
    assert!(matches!(
        predictor.predict_one(&[0.0]),
        Err(Error::InvalidInput(message)) if message.contains("predict_one_multi")
    ));
    let batch = predictor.predict_batch(&[&[0.0], &[1.0]]).unwrap();
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|row| row.len() == 2));
}

#[test]
fn malformed_models_are_rejected_without_panics() {
    let missing_field = regression_model(
        "num_leaves=2\nsplit_feature=0\nthreshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\n",
    );
    let bad_child = one_split("0.5", "2").replace("left_child=-1", "left_child=99");
    let bad_lengths = one_split("0.5", "2").replace("leaf_value=-1 2", "leaf_value=-1");
    let bad_categorical = regression_model(
        "num_leaves=2\nsplit_feature=0\nthreshold=0\ndecision_type=1\nleft_child=-1\nright_child=-2\nleaf_value=-1 2\ncat_boundaries=0 2\ncat_threshold=5\n",
    );
    let bad = vec![
        String::new(),
        "garbage".to_string(),
        "tree\nmax_feature_idx=0\nobjective=regression\n".to_string(),
        one_split("not-a-number", "2"),
        one_split("0.5", "-1"),
        missing_field,
        bad_child,
        bad_lengths,
        bad_categorical,
        one_split("0.5", "2").replace("objective=regression", "objective=unknown"),
    ];
    for text in bad {
        assert!(
            matches!(Model::from_str(&text), Err(Error::InvalidModel(_))),
            "model should be rejected: {text:?}"
        );
    }
}

#[test]
fn wrong_row_width_is_invalid_input() {
    let model = Model::from_str(&one_split("0.5", "2")).unwrap();
    let predictor = Predictor::new(&model);
    assert!(matches!(
        predictor.predict_one(&[]),
        Err(Error::InvalidInput(message)) if message.contains("feature")
    ));
    assert!(matches!(
        predictor.predict_one_multi(&[0.0, 1.0]),
        Err(Error::InvalidInput(message)) if message.contains("feature")
    ));
}

fn two_leaf_tree(index: usize, threshold: f64, left: f64, right: f64) -> String {
    format!(
        "Tree={index}\nnum_leaves=2\nsplit_feature=0\nthreshold={threshold}\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value={left} {right}\n\n"
    )
}

fn multiclass_fixture_model() -> Model {
    let text = format!(
        "tree\nversion=v4\nnum_class=2\nnum_tree_per_iteration=2\nmax_feature_idx=0\nobjective=multiclass num_class:2\n\n{}{}{}{}",
        two_leaf_tree(0, 0.5, 1.25, -0.75),
        two_leaf_tree(1, -0.25, -0.5, 0.875),
        two_leaf_tree(2, 0.0, 2.5, 0.125),
        two_leaf_tree(3, 100.0, -1.5, 3.0)
    );
    Model::from_str(&text).expect("valid multiclass model")
}

#[test]
fn predict_one_into_and_batch_into_match_vec_apis_bitwise() {
    let model = multiclass_fixture_model();
    let predictor = Predictor::new(&model);
    let rows: [&[f64]; 4] = [&[0.0], &[1.0], &[f64::NAN], &[-0.5]];
    for row in rows {
        let expected = predictor.predict_one_multi(row).unwrap();
        assert_eq!(expected.len(), 2);
        let mut out = [f64::NAN; 4];
        let written = predictor.predict_one_into(row, &mut out).unwrap();
        assert_eq!(written, expected.len());
        for (got, want) in out[..expected.len()].iter().zip(expected.iter()) {
            assert_eq!(got.to_bits(), want.to_bits(), "row {row:?}");
        }
        assert!(
            out[2].is_nan() && out[3].is_nan(),
            "predict_one_into must not touch slots past the written count"
        );
    }

    let expected_batch = predictor.predict_batch(&rows).unwrap();
    let mut flat = vec![f64::NAN; rows.len() * 2];
    let written = predictor.predict_batch_into(&rows, &mut flat).unwrap();
    assert_eq!(written, rows.len() * 2);
    for (got_row, want_row) in flat.chunks_exact(2).zip(expected_batch.iter()) {
        for (got, want) in got_row.iter().zip(want_row.iter()) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    // Scalar (regression) model path.
    let scalar = Model::from_str(&one_split("0.5", "2")).unwrap();
    let sp = Predictor::new(&scalar);
    for row in [&[0.25][..], &[0.75][..], &[f64::NAN][..]] {
        let want = sp.predict_one(row).unwrap();
        let mut out = [0.0f64; 1];
        assert_eq!(sp.predict_one_into(row, &mut out).unwrap(), 1);
        assert_eq!(out[0].to_bits(), want.to_bits());
    }

    // Categorical bitset path, including NaN and unseen codes.
    let cm = Model::from_str(&categorical_model("1")).unwrap();
    let cp = Predictor::new(&cm);
    let cat_rows: [&[f64]; 5] = [&[0.0], &[1.0], &[32.0], &[7.0], &[f64::NAN]];
    let expected_cat = cp.predict_batch(&cat_rows).unwrap();
    let mut cat_flat = [f64::NAN; 5];
    assert_eq!(cp.predict_batch_into(&cat_rows, &mut cat_flat).unwrap(), 5);
    for (got, want) in cat_flat.iter().zip(expected_cat.iter()) {
        assert_eq!(got.to_bits(), want[0].to_bits());
    }
}

#[test]
fn into_apis_report_invalid_input_without_panicking() {
    let model = multiclass_fixture_model();
    let predictor = Predictor::new(&model);

    let mut out = [0.0f64; 2];
    match predictor.predict_one_into(&[], &mut out) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    match predictor.predict_one_into(&[0.0, 1.0], &mut out) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("expected InvalidInput, got {other:?}"),
    }

    let mut small = [0.0f64; 1];
    match predictor.predict_one_into(&[0.0], &mut small) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("output"), "{msg}"),
        other => panic!("expected InvalidInput for small out, got {other:?}"),
    }

    let rows: [&[f64]; 2] = [&[0.0], &[1.0]];
    let mut one = [0.0f64; 1];
    assert!(matches!(
        predictor.predict_batch_into(&rows, &mut one),
        Err(Error::InvalidInput(msg)) if msg.contains("output")
    ));

    // First-bad-row width validation runs before any output is written, even
    // when the output buffer is also too small.
    let bad_last: [&[f64]; 3] = [&[0.0], &[1.0], &[0.0, 0.0]];
    let mut empty: [f64; 0] = [];
    match predictor.predict_batch_into(&bad_last, &mut empty) {
        Err(Error::InvalidInput(msg)) => assert!(msg.contains("feature"), "{msg}"),
        other => panic!("expected InvalidInput for bad row, got {other:?}"),
    }
    let bad_first: [&[f64]; 2] = [&[], &[1.0]];
    let mut big = [0.0f64; 8];
    assert!(matches!(
        predictor.predict_batch_into(&bad_first, &mut big),
        Err(Error::InvalidInput(msg)) if msg.contains("feature")
    ));

    // Empty batch succeeds with zero outputs written.
    let empty_rows: [&[f64]; 0] = [];
    let mut none = [0.0f64; 0];
    assert_eq!(
        predictor
            .predict_batch_into(&empty_rows, &mut none)
            .unwrap(),
        0
    );
}

#[test]
fn batch_into_matches_sequential_row_loop_bitwise() {
    let model = multiclass_fixture_model();
    let predictor = Predictor::new(&model);
    let data: Vec<[f64; 1]> = (0..96)
        .map(|i| {
            let value = if i % 13 == 0 {
                f64::NAN
            } else {
                (i as f64 - 41.0) / 8.0
            };
            [value]
        })
        .collect();
    let rows: Vec<&[f64]> = data.iter().map(|row| &row[..]).collect();
    let mut flat = vec![f64::NAN; rows.len() * model.num_classes()];
    let written = predictor.predict_batch_into(&rows, &mut flat).unwrap();
    assert_eq!(written, rows.len() * model.num_classes());
    for (index, row) in rows.iter().enumerate() {
        let want = predictor.predict_one_multi(row).unwrap();
        let got = &flat[index * 2..index * 2 + 2];
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "row {index}");
        }
    }
    // Same check through a categorical model so bitset lookups are also
    // covered under both the sequential and parallel batch paths.
    let cm = Model::from_str(&categorical_model("1")).unwrap();
    let cp = Predictor::new(&cm);
    let cat_data: Vec<[f64; 1]> = (0..70)
        .map(|i| {
            [if i % 11 == 0 {
                f64::NAN
            } else {
                i as f64 - 5.0
            }]
        })
        .collect();
    let cat_rows: Vec<&[f64]> = cat_data.iter().map(|row| &row[..]).collect();
    let mut cat_flat = vec![0.0; cat_rows.len()];
    assert_eq!(
        cp.predict_batch_into(&cat_rows, &mut cat_flat).unwrap(),
        cat_rows.len()
    );
    for (index, row) in cat_rows.iter().enumerate() {
        let want = cp.predict_one(row).unwrap();
        assert_eq!(cat_flat[index].to_bits(), want.to_bits(), "cat row {index}");
    }
}
