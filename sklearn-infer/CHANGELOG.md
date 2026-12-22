# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22

### Added

- Initial release: pure-Rust, inference-only evaluation of scikit-learn 1.7.2
  tree ensembles from the frozen `sklearn-infer/1` JSON schema - no
  scikit-learn / numpy / C++ at runtime; `serde_json` (float_roundtrip) is
  the only runtime dependency. Training stays in Python; models are exported
  with the shipped `export_model.py`.
- Supported kinds: `decision_tree`, `random_forest`, `extra_trees`,
  `gradient_boosting_classifier` (`log_loss` / `exponential` binary-only),
  `gradient_boosting_regressor` (`squared_error` / `absolute_error` / `huber`
  / `quantile`), `adaboost_classifier` (SAMME), `adaboost_regressor`,
  `isolation_forest`.
- scikit-learn's exact evaluation semantics, pinned against sklearn 1.7.2:
  every input cell is cast `x32 = (f64)(f32)x` before the f64 comparison
  against the unquantized threshold, with **equality going LEFT**; NaN routes
  via `missing_go_to_left` for decision tree / random forest / extra trees /
  isolation forest (GradientBoosting* and AdaBoost* reject NaN); infinities
  are rejected everywhere except IsolationForest, which routes them.
  RandomForest/ExtraTrees average per-tree probabilities with one divide in
  estimator order; GradientBoosting accumulates `init + lr * leaf_mean`
  stage-major over the clipped-logit init; AdaBoost divides accumulated
  votes by the weight sum (binary negation applied to the divided column)
  and regresses via the weighted median; IsolationForest scores
  `-(2 ** -(sum_t / denominator))` with `decision = score - offset`.
- `export_model.py`: standalone CLI (`python export_model.py model.pkl -o
  model.json [--indent N]`) and importable module (`export_model_dict`,
  `validate_export_dict`, `write_json`). It exports faithfully or refuses
  with actionable guidance - never guesses: refusals cover
  `HistGradientBoosting*`, wrappers (Bagging/Stacking/Voting), single-class
  and multi-output models, custom/non-Dummy `init_` (including
  `init="zero"`), `algorithm="SAMME.R"`, multiclass + exponential loss, and
  every structural mismatch. The fixture generator dogfoods this module so
  committed fixtures are always in the shipped exporter format.
- Parity fixtures: every row generated from real sklearn 1.7.2 models with
  fixed seeds, verified at generation time by the pure-python reference
  engine (`tests/parity/probe3_oracle.py`); the Rust engine must match
  within absolute tolerance `1e-6`. Includes NaN/inf/error rows and
  straddle rows that pin the f32-cast contract.
