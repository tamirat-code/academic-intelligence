# Model Explainability

## Scope

Phase 5 explains the already-saved Phase 3 pipelines without retraining, retuning, or modifying their hyperparameters. Explanations use disjoint background and explanation samples drawn from the baseline training partition. The test set was not used to choose features, parameters, or models. Saved SHAP metadata includes model hashes, package versions, sample indices, output spaces, and additivity checks.

## Explainers and output spaces

| Scenario | Fixed selected model | SHAP method | Explained output | Rows |
|---|---|---|---|---:|
| Admission | Random Forest | TreeExplainer (interventional training background) | Class probability | 90 training examples; 60 background examples |
| First semester | Logistic Regression | LinearExplainer with an independent training masker | Multiclass decision score / margin | 90 training examples; 60 background examples |

The rows are selected as 30 per target class for the explanation sample and 20 per class for the background. The additivity maximum residual was 2.26e-03 for the Random Forest and 3.55e-15 for Logistic Regression, within the configured tolerance. This checks the additive decomposition against model output; it does not verify causal validity or fairness.

## Global and class-specific findings

Admission's top global grouped features were Course (mean absolute SHAP 0.04598), Tuition fees up to date (0.04438), Scholarship holder (0.04262), Application mode (0.03063), and Gender (0.02481). For Dropout, Tuition fees up to date, Scholarship holder, and Course were among the leading features. For Enrolled, Course and Scholarship holder were prominent. For Graduate, Scholarship holder, Course, and Tuition fees up to date led.

First-semester global features were first-semester units approved (1.147 in decision-score units), Course (0.5529), Father's qualification (0.4318), first-semester units enrolled (0.3978), and Father's occupation (0.3743). Units approved led Dropout and Graduate attribution magnitudes, while Mother's and Father's qualification and Course were prominent for Enrolled. Complete per-class ranks are in each scenario's `class_feature_importance.csv`.

The scenario comparison is rank-based and descriptive. The shared 24 admission predictors can have different model rankings after semester fields are included; the six new semester fields contribute strongly in the later model. The value magnitudes across scenarios are not comparable because the Random Forest explanations are class probabilities and the Logistic Regression explanations are decision scores/margins.

## Individual examples

The saved individual explanation plots use clearly labeled training examples, one for each actual class per scenario. Plot titles identify row index, actual class, predicted class, explained class, and output space. Exact row IDs and grouped signed feature contributions are saved in `individual_explanations.csv` and `grouped_shap_values.csv`. They are examples from the explanation sample, not test cases or representative evidence for all students.

## Interpretation limitations

- SHAP explanations are associations of a fitted predictor relative to the selected background. They do not show that changing a feature changes the eventual outcome.
- Correlated/redundant predictors may share or redistribute attributions; rankings can change with the sampled background and explained rows.
- One-hot dummy columns are dependent. Aggregating dummy attributions back to a source field makes a more readable raw-feature summary, but it does not remove dependence assumptions; interventional masking can create rare or implausible combinations.
- Mean absolute SHAP is model reliance for this sample, not a universal or causal feature importance.
- Logistic Regression SHAP values are in decision-score/margin space, not probability-point changes.
- Model-agnostic alternatives such as Kernel SHAP can be expensive and retain feature-dependence concerns. Tree/Linear explainers are model-specific and efficient here but still representation/background dependent.
- Explanations were not independently validated across another cohort and do not establish fairness or explanation stability.

All report tables, global/class/local plots, transformed one-hot table, sampled row metadata, and audit metadata are under `results/explainability/`.

