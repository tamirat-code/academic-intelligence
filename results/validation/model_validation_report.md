# Model Validation and Robustness Analysis

## 1. Introduction and objectives

This phase checks generalization and class-specific weaknesses of the fixed Phase 3 selected models. It does not change models or hyperparameters and does not use test data for selection. The Admission model is the tuned Random Forest; the First-Semester model is the tuned Logistic Regression.

## 2. Experimental setup and audit

The source data have 4424 rows. The existing stratified split contains 3539 training and 885 test rows with `random_state=42`. Both scenarios share exactly the same train and test indices. Admission uses 24 features and First-Semester uses 30; neither includes second-semester columns.

Both saved selected estimators are sklearn Pipelines with the existing ColumnTransformer preprocessing step. Repeated-CV and learning-curve fits clone these pipelines, so imputers, encoders, and scalers are refitted using each fold's training rows. The Phase 3 search was conducted only on the training partition; code and saved result structure place the single final test evaluation after model selection. Existing test metrics and confusion matrices are read here without predicting again.

Methodological concerns: the selected hyperparameters were chosen from CV on these same training rows, so the additional fixed-parameter CV and learning-curve estimates are exploratory and can retain selection optimism. Repeated folds overlap, so fold scores are not independent observations. The test confusion matrix remains a single descriptive holdout and was not used to adjust decisions.

## 3. Training and validation performance

### Original Phase 3 GridSearchCV scores

The Phase 3 gap is the mean training-fold macro F1 minus the mean validation-fold macro F1 at the selected GridSearchCV candidate. It is not a difference between full-training score and test score.

| Scenario | Model | Mean train-fold macro F1 | Mean validation macro F1 | Gap | Train fold scores | Validation fold scores |
|---|---|---:|---:|---:|---|---|
| admission | Random Forest | 0.8305 | 0.5837 | 0.2467 | 0.8285, 0.8245, 0.8360, 0.8295, 0.8339 | 0.5899, 0.6052, 0.5886, 0.5682, 0.5667 |
| first_semester | Logistic Regression | 0.7326 | 0.6810 | 0.0515 | 0.7281, 0.7269, 0.7364, 0.7317, 0.7397 | 0.6800, 0.7076, 0.6893, 0.6797, 0.6485 |

For Admission, the 0.2467 gap comes from mean training-fold macro F1 0.8305 minus mean validation macro F1 0.5837. The high training score is consistent with a flexible forest fitting fold-specific training data well. The gap alone does not prove harmful overfitting: validation performance is relatively stable, the held-out test macro F1 is 0.5544 (from the existing Phase 3 final evaluation), and the gap definition is in-fold train versus validation. Still, this is a strong warning to validate further, particularly across cohorts.

For First-Semester Logistic Regression, the corresponding scores are 0.7326 and 0.6810, giving a smaller 0.0515 gap. This suggests more consistent fold generalization than the Admission Random Forest, though the estimates are still post-selection.

## 4. Cross-validation stability

A new 5-fold × 3-repeat stratified CV was run on training data only with each selected parameter configuration held fixed. This is additional Phase 4 validation, not another tuning pass. Scores per fold are saved in `metrics/repeated_cv_fold_scores.csv`.

| Scenario | Mean validation macro F1 | SD | Minimum | Maximum | Mean train macro F1 | Mean train-validation gap |
|---|---:|---:|---:|---:|---:|---:|
| admission | 0.5822 | 0.0180 | 0.5566 | 0.6159 | 0.8290 | 0.2468 |
| first_semester | 0.6760 | 0.0175 | 0.6485 | 0.7076 | 0.7323 | 0.0564 |

**admission:** repeated-fold macro F1 values: 0.5899, 0.6052, 0.5886, 0.5682, 0.5667, 0.6055, 0.6159, 0.5794, 0.5629, 0.5687, 0.5734, 0.5863, 0.5977, 0.5672, 0.5566.

**first_semester:** repeated-fold macro F1 values: 0.6800, 0.7076, 0.6893, 0.6797, 0.6485, 0.6780, 0.6509, 0.6596, 0.7008, 0.6546, 0.6723, 0.6797, 0.6868, 0.6655, 0.6860.

The repeated distributions quantify sensitivity to stratified fold composition with fixed hyperparameters. Their spread is descriptive; repeated folds share training observations, and the selected configurations were tuned on this training set, so this is not an unbiased nested-CV estimate.

## 5. Per-class performance

The table uses saved Phase 3 test predictions and does not recompute predictions or alter selection.

| Scenario | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| admission | Dropout | 0.6291 | 0.6092 | 0.6190 | 284 |
| admission | Enrolled | 0.3122 | 0.4340 | 0.3632 | 159 |
| admission | Graduate | 0.7275 | 0.6403 | 0.6811 | 442 |
| first_semester | Dropout | 0.7814 | 0.6796 | 0.7269 | 284 |
| first_semester | Enrolled | 0.3836 | 0.5597 | 0.4552 | 159 |
| first_semester | Graduate | 0.8300 | 0.7624 | 0.7948 | 442 |

Graduate is the strongest class for both models. Enrolled remains difficult, although its test recall is higher for the first-semester model (0.5597) than the admission model (0.4340). Dropout recall is 0.6092 for Admission Random Forest and 0.6796 for First-Semester Logistic Regression. Compared with Phase 1 selected models, tuning raised Admission Dropout recall slightly (0.5915 to 0.6092) but lowered First-Semester Dropout recall (0.7183 to 0.6796), while Enrolled recall improved in both scenarios. That is a material trade-off for an early-warning system: missed Dropout cases can delay support, while Enrolled misclassification can misdirect follow-up.

## 6. Learning curves

Learning curves use only the training partition, fixed selected hyperparameters, and three stratified folds (`random_state=42`). Each point reports mean ± SD across folds. The smaller learning-curve schedule was used to keep the high-cost Random Forest diagnostic practical; it is distinct from the five-fold repeated-CV stability analysis.

| Scenario | Training rows at largest point | Final CV macro F1 | Penultimate CV macro F1 | Change over last interval | Final train-CV macro F1 |
|---|---:|---:|---:|---:|---:|
| admission | 2359 | 0.5703 | 0.5747 | -0.0044 | 0.8292 |
| first_semester | 2359 | 0.6732 | 0.6724 | +0.0008 | 0.7375 |

**admission:** The final interval is fairly flat, suggesting a possible plateau within the tested sample range.

**first_semester:** The final interval is fairly flat, suggesting a possible plateau within the tested sample range.

Learning curves show train-to-validation separation and the trend over these training sizes. They use fixed tuned hyperparameters rather than retuning at each size, and do not include the test set.

## 7. Prediction confidence analysis

Both selected pipelines support `predict_proba`. Probabilities below come from repeated out-of-fold predictions within the training partition, not the test set. Fixed tuned pipelines were fitted on each fold's training rows. Confidence thresholds (<0.60 low, ≥0.80 high) are descriptive, not decision thresholds.

| Scenario | Mean confidence | OOF accuracy | Low-confidence count | Low-confidence accuracy | High-confidence count | High-confidence errors | High-confidence error rate | Multiclass Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| admission | 0.5367 | 0.6219 | 7465 | 0.5216 | 594 | 24 | 0.0404 | 0.5009 | 0.8563 | 0.0852 |
| first_semester | 0.7215 | 0.7189 | 3078 | 0.4994 | 3977 | 395 | 0.0993 | 0.3871 | 0.6794 | 0.0104 |

The admission forest has 24 high-confidence errors among 594 predictions above 0.80 confidence (4.0%); the semester Logistic Regression has 395 among 3,977 (9.9%). The admission exploratory ECE (0.0852) is farther from ideal bin agreement than the semester model's 0.0104, but neither value is a formal independent calibration result. Low-confidence subsets (<0.60) have accuracy 0.5216 and 0.4994, respectively. The reliability plots compare confidence with accuracy across bins. Each training row appears once per repeat, repeated OOF predictions are dependent, and hyperparameters were selected using the same training dataset. No calibration method or probability threshold was fit.

## 8. Confusion matrix analysis

Matrices are the existing final test confusion matrices (actual rows, predicted columns). They are reproduced as plots from saved counts, with no additional model predictions.

### Admission

| Actual \ Predicted | Dropout | Enrolled | Graduate |
|---|---:|---:|---:|
| Dropout | 173 | 62 | 49 |
| Enrolled | 33 | 69 | 57 |
| Graduate | 69 | 90 | 283 |

Dropout false negatives total 111: {'Enrolled': 62, 'Graduate': 49}. Dropout false positives total 102: {'Enrolled': 33, 'Graduate': 69}.

### First Semester

| Actual \ Predicted | Dropout | Enrolled | Graduate |
|---|---:|---:|---:|
| Dropout | 193 | 64 | 27 |
| Enrolled | 28 | 89 | 42 |
| Graduate | 26 | 79 | 337 |

Dropout false negatives total 91: {'Enrolled': 64, 'Graduate': 27}. Dropout false positives total 54: {'Enrolled': 28, 'Graduate': 26}.

Enrolled is frequently predicted as Graduate in both scenarios (57 admission cases; 42 first-semester cases). Graduate is also misclassified as Enrolled (90 and 79 cases, respectively). Dropout is more often confused with Enrolled than Graduate in both scenarios: 62 versus 49 admission errors, and 64 versus 27 first-semester errors. The semester model reduces Dropout-to-Graduate errors but not Dropout-to-Enrolled errors. These counts can inform human-reviewed support workflows, but should not be used for punitive decisions or to revise model choice on this test set.

## 9. Limitations

- CV and learning-curve scores are from the training cohort and retain selection optimism because hyperparameters were selected on these same records.
- Repeated CV folds overlap and are not independent.
- The held-out test results are one split, not external or prospective validation.
- The data come from one institution and may not generalize across cohorts or universities.
- Class imbalance and error costs differ; overall scores do not encode support capacity or intervention consequences.
- Confidence/reliability measures here are exploratory, not formal calibration evidence.
- First-semester use is only valid if features are available before the real intervention window and before outcome determination.
- Fairness, privacy, and subgroup performance were not assessed in this phase.

## 10. Overall conclusions

The First-Semester Logistic Regression is more consistent across folds and has a smaller train/validation gap than the Admission Random Forest. The Admission Random Forest's 0.2467 original gap is a strong overfitting warning, but not proof by itself; its validation fold distribution, repeated fixed-parameter CV, learning curve, and held-out metrics should be considered together. First-semester features improve Enrolled recognition and preserve stronger Dropout recall in the chosen tuned model, while tuning reduced Dropout recall compared with the earlier first-semester baseline. Graduate recognition remains strongest; Enrolled is the main weakness.

## 11. Recommendations for the next phase

1. Before model explainability, resolve the Admission Random Forest overfit/generalization concern with a later-cohort or institution-level validation set; preserve the current test set as spent for selection.
2. Decide operationally how to balance missed Dropout alerts with Enrolled false classification and advisor capacity; do not infer a threshold from the test set.
3. Perform a formal calibration evaluation on an independent validation cohort before using probabilities as risk estimates.
4. Assess subgroup performance, privacy, and fairness before an intervention pilot.
5. Confirm that first-semester measurements precede any intervention deadline and are not post-outcome proxies.
6. After these checks, proceed to model explainability on a validated fixed model, documenting correlated-feature limitations.

## Files

Metrics and OOF predictions are under `results/validation/metrics/`; plots are under `results/validation/plots/`; audit and summary data are under `results/validation/analysis/`.
