# Model Validation and Robustness

## Protocol and scope

Phase 4 assesses the fixed Phase 3 selected pipelines: Admission Random Forest and First-Semester Logistic Regression. It did not change hyperparameters or model selections. Training-only repeated CV and learning curves cloned the selected pipelines, retaining preprocessing inside each fold. Existing test metrics and confusion matrices were read from Phase 3 artifacts; Phase 4 did not generate new test predictions. Both scenarios share the 3,539/885 stratified split with `random_state=42`.

## Cross-validation results

Repeated stratified five-fold CV with three repeats produced 15 validation scores per selected model:

| Scenario | Mean Macro F1 | SD | Minimum | Maximum | Mean training Macro F1 | Mean train-validation gap |
|---|---:|---:|---:|---:|---:|---:|
| Admission Random Forest | 0.5822 | 0.0180 | 0.5566 | 0.6159 | 0.8290 | 0.2468 |
| First-semester Logistic Regression | 0.6760 | 0.0175 | 0.6485 | 0.7076 | 0.7323 | 0.0564 |

The repeated-CV means are close to the Phase 3 values (0.5837 and 0.6810), but these are not independent replications. Folds overlap, and model selection already used the same training data. They are descriptive robustness diagnostics, not an unbiased nested-CV estimate.

## Learning curves and overfit warnings

At the largest learning-curve size of 2,359 training rows, final validation Macro F1 was 0.5703 for Admission and 0.6732 for First Semester; final train Macro F1 was 0.8292 and 0.7375. The final validation interval changes were -0.0044 and +0.0008. Both curves were nearly flat over the tested range. The admission train/validation separation is large and aligns with its Phase 3 gap of 0.2467. This is a strong warning but not proof of the exact cause or future performance.

The first-semester model has a smaller gap, 0.0515 in Phase 3 and a mean gap of 0.0564 in repeated CV. It generalizes more consistently within the observed random split, but the evaluation is still from one institution/dataset and one training cohort.

## Class performance and errors

Saved Phase 3 test results for the selected models:

| Scenario | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Admission RF | Dropout | 0.6291 | 0.6092 | 0.6190 |
| Admission RF | Enrolled | 0.3122 | 0.4340 | 0.3632 |
| Admission RF | Graduate | 0.7275 | 0.6403 | 0.6811 |
| First-semester LR | Dropout | 0.7814 | 0.6796 | 0.7269 |
| First-semester LR | Enrolled | 0.3836 | 0.5597 | 0.4552 |
| First-semester LR | Graduate | 0.8300 | 0.7624 | 0.7948 |

Enrolled is the weakest class by F1 in both scenarios. On the saved test confusion matrices, Admission has 111 Dropout false negatives (62 predicted Enrolled, 49 Graduate) and 102 false positives (33 actual Enrolled, 69 actual Graduate). First Semester has 91 Dropout false negatives (64 Enrolled, 27 Graduate) and 54 false positives (28 actual Enrolled, 26 Graduate). These results show why the class errors and intervention costs need separate consideration.

## Confidence diagnostics

Phase 4 reports confidence from repeated out-of-fold predictions on training data: Admission mean confidence 0.5367, OOF accuracy 0.6219, Brier score 0.5009, log loss 0.8563, and ECE 0.0852; First Semester 0.7215, 0.7189, 0.3871, 0.6794, and 0.0104. The diagnostics use dependent repeated OOF predictions and post-selection configurations, so they are exploratory rather than independent calibration evidence. No calibration layer or operating threshold was fitted.

## Limitations

- No nested CV: hyperparameters were selected using the same training cohort used for Phase 4 resampling.
- The 15 repeated folds overlap, so they are not independent samples for significance claims.
- A single stratified random holdout does not test later cohorts or different institutions.
- The target is imbalanced and operational costs are unspecified; Macro F1 cannot encode advisor capacity or harm from false alerts/missed students.
- The exploratory calibration metrics do not establish probability calibration.
- Subgroup fairness, privacy, and prospective intervention effects were not evaluated.
- First-semester features must be confirmed available before any intended intervention window and must not be proxies observed after the actionable time.

## Interpretation

The First-Semester model has stronger repeated-CV Macro F1 and a smaller train-validation gap than the Admission model. Admission's large gap warrants further generalization work. Neither diagnostic establishes production performance; the present evidence supports research candidates only.

