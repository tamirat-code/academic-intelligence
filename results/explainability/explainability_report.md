# Phase 5: Model Explainability

## Objective and scope

This analysis explains the fixed Phase 3 tuned Admission Random Forest and First-Semester Logistic Regression. It loads the saved fitted sklearn pipelines without fitting, retuning, recalibrating, or using test rows. The background and explanation samples are disjoint examples drawn only from the Phase 1 training partition. SHAP values describe how model outputs vary relative to the selected background; they do not identify causal effects.

## Model and explainer choices

| Scenario | Saved model | Explainer | Output explained | Raw / transformed features | Background / explained rows | Max additivity residual |
|---|---|---|---|---:|---:|---:|
| admission | Random Forest | shap.TreeExplainer | class probability | 24 / 239 | 60 / 90 | 2.26e-03 |
| first_semester | Logistic Regression | shap.LinearExplainer | multiclass decision score (logit/margin) | 30 / 245 | 60 / 90 | 3.55e-15 |

TreeExplainer is appropriate for the fitted Random Forest and was configured with an interventional training background and probability output. LinearExplainer is appropriate for Logistic Regression; its additive explanations are in the classifier's multiclass decision-score (logit/margin) space. The separate output units mean raw SHAP magnitudes should not be compared directly across these models. Feature rankings and patterns are compared descriptively.

## Admission global explanations

Mean absolute grouped SHAP values sum absolute contributions from one-hot columns back to their original raw feature before averaging. This avoids reporting every dummy as a separate input in the main global table.

| Rank | Raw feature | Mean absolute SHAP across classes |
|---:|---|---:|
| 1 | Course | 0.0459785 |
| 2 | Tuition fees up to date | 0.0443771 |
| 3 | Scholarship holder | 0.0426165 |
| 4 | Application mode | 0.0306302 |
| 5 | Gender | 0.0248072 |
| 6 | Age at enrollment | 0.0215849 |
| 7 | Debtor | 0.0125209 |
| 8 | Admission grade | 0.0107137 |
| 9 | Mother's occupation | 0.0107077 |
| 10 | Father's occupation | 0.0104276 |
| 11 | Application order | 0.00996638 |
| 12 | Previous qualification (grade) | 0.00969954 |

### Dropout

Top features by class-specific mean absolute SHAP:
- Tuition fees up to date: 0.0665553
- Scholarship holder: 0.0334465
- Course: 0.0333874
- Application mode: 0.032164
- Age at enrollment: 0.0299218

### Enrolled

Top features by class-specific mean absolute SHAP:
- Course: 0.0428742
- Scholarship holder: 0.0308072
- Application mode: 0.0243277
- Tuition fees up to date: 0.0226705
- Application order: 0.0142069

### Graduate

Top features by class-specific mean absolute SHAP:
- Scholarship holder: 0.0635959
- Course: 0.0616739
- Tuition fees up to date: 0.0439056
- Application mode: 0.0353988
- Gender: 0.0349038

## First Semester global explanations

Mean absolute grouped SHAP values sum absolute contributions from one-hot columns back to their original raw feature before averaging. This avoids reporting every dummy as a separate input in the main global table.

| Rank | Raw feature | Mean absolute SHAP across classes |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | 1.147 |
| 2 | Course | 0.552888 |
| 3 | Father's qualification | 0.431838 |
| 4 | Curricular units 1st sem (enrolled) | 0.397821 |
| 5 | Father's occupation | 0.374284 |
| 6 | Mother's qualification | 0.373823 |
| 7 | Mother's occupation | 0.28212 |
| 8 | Curricular units 1st sem (grade) | 0.269008 |
| 9 | Application mode | 0.248313 |
| 10 | Tuition fees up to date | 0.241944 |
| 11 | Curricular units 1st sem (evaluations) | 0.197395 |
| 12 | Unemployment rate | 0.170208 |

### Dropout

Top features by class-specific mean absolute SHAP:
- Curricular units 1st sem (approved): 1.44728
- Father's qualification: 0.582544
- Course: 0.519123
- Father's occupation: 0.490668
- Curricular units 1st sem (enrolled): 0.479259

### Enrolled

Top features by class-specific mean absolute SHAP:
- Mother's qualification: 0.518128
- Father's qualification: 0.512384
- Course: 0.429223
- Father's occupation: 0.334603
- Curricular units 1st sem (evaluations): 0.296093

### Graduate

Top features by class-specific mean absolute SHAP:
- Curricular units 1st sem (approved): 1.7205
- Course: 0.710319
- Curricular units 1st sem (enrolled): 0.596732
- Curricular units 1st sem (grade): 0.403512
- Tuition fees up to date: 0.314078

## Cross-scenario comparison

The two models share 24 admission-time inputs. The first-semester model adds six semester features. The table compares ranks from each model's own mean absolute attribution; raw magnitude differences are not compared because one explanation is in probability space and the other in decision-score space.

| Feature | Admission rank | First-semester rank | First-semester-only input |
|---|---:|---:|---|
| Course | 1.0 | 2 | No |
| Tuition fees up to date | 2.0 | 10 | No |
| Scholarship holder | 3.0 | 15 | No |
| Application mode | 4.0 | 9 | No |
| Gender | 5.0 | 16 | No |
| Age at enrollment | 6.0 | 20 | No |
| Debtor | 7.0 | 17 | No |
| Admission grade | 8.0 | 22 | No |
| Mother's occupation | 9.0 | 7 | No |
| Father's occupation | 10.0 | 5 | No |
| Application order | 11.0 | 13 | No |
| Previous qualification (grade) | 12.0 | 26 | No |
| Father's qualification | 13.0 | 3 | No |
| GDP | 14.0 | 24 | No |
| Mother's qualification | 15.0 | 6 | No |

First-semester features can be highly relied upon by the later prediction model, but this is an association within the fitted predictor. It does not show that changing a student's course load or grades would change the eventual outcome.

## Individual training-example explanations

One training row per true class is shown for each model. The plots identify the row index, actual and predicted class, explained class output, and top grouped feature contributions. These are training examples selected deterministically from the explanation sample, not test examples.

Individual plot files use the pattern `{scenario}_individual_{class}_{row_id}.png`; complete grouped attributions are saved in each scenario's `individual_explanations.csv` and `grouped_shap_values.csv`.

**admission:** explanation sample contains training indices 42–4406; exact sampled row IDs and per-class selected examples are in the scenario CSV and metadata.
**first_semester:** explanation sample contains training indices 42–4406; exact sampled row IDs and per-class selected examples are in the scenario CSV and metadata.

## Limitations and interpretation cautions

- Correlated and redundant inputs can share or redistribute SHAP credit. One-hot dummy columns are dependent; their grouped sum is useful for a raw-feature view but does not remove dependence assumptions. Interventional masking can create combinations that are rare or impossible in the observed data.
- The Random Forest explainer uses a sampled background; results depend on that reference distribution and the subset of rows explained.
- Logistic Regression explanations are additive in decision-score space, not probability points. Multiclass margins should not be described as direct probability changes.
- Global mean absolute SHAP is model reliance for these sampled rows, not a causal effect, intervention target, or universal ranking. Sign means the feature contribution moves that class output up or down relative to the explainer baseline.
- Model-agnostic explainers such as Kernel/Permutation SHAP can work on the full pipeline but require many model evaluations and have the same feature-dependence concerns. Model-specific Tree/Linear explainers are more computationally efficient here, but still depend on representation and background assumptions.
- Explanations are based on training records, and hyperparameters were selected using training CV. They are descriptive of the fitted models, not independent validation of explanation faithfulness or fairness.
- No test records, second-semester fields, retraining, or hyperparameter changes were used.

## Reproducibility and audit

SHAP version: 0.54.1; scikit-learn version: 1.10.0; random seed: 42. Background size: 20 per target class; explanation size: 30 per target class. Selected model hashes and exact row indices are saved in `reproducibility_metadata.json`.

Additivity was checked against Random Forest class probabilities and Logistic Regression decision scores. Maximum residuals are listed above and in metadata. Model files were loaded from `results/tuning/`; this phase did not modify those model artifacts.

## Files

All explainability tables, plots, sampled row details, and audit metadata are under `results/explainability/`.
