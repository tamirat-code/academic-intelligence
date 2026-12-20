# Phase 2: Experimental Analysis and Model Diagnostics

## Protocol and scope

Analysis uses the existing 4,424-record dataset and the baseline split (3539 training / 885 test records; stratified, random_state=42). The baseline metrics and saved models were not changed. Repeated CV uses 5 stratified folds × 5 repeats on training data only. The same precomputed folds were used for all six candidates within each scenario. All imputation, scaling, encoding, and classifiers were fitted within each fold's pipeline.

The held-out test set was not used for model selection, repeated CV, or permutation importance. Test results below are descriptive evaluation of the already-selected baseline models.

## Cross-validation comparison

Each cell is mean ± standard deviation over the 25 repeated validation folds. This dispersion describes fold-to-fold variability; it is not a confidence interval.

### Admission

| Classifier | Macro F1 | Macro precision | Macro recall | Weighted F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5534 ± 0.0154 | 0.5903 ± 0.0224 | 0.5510 ± 0.0139 | 0.6276 ± 0.0138 |
| Gradient Boosting | 0.5364 ± 0.0170 | 0.5965 ± 0.0256 | 0.5390 ± 0.0131 | 0.6190 ± 0.0128 |
| Random Forest | 0.5106 ± 0.0163 | 0.5828 ± 0.0342 | 0.5248 ± 0.0145 | 0.6039 ± 0.0143 |
| K-Nearest Neighbors | 0.4948 ± 0.0220 | 0.5040 ± 0.0242 | 0.4941 ± 0.0205 | 0.5640 ± 0.0190 |
| Support Vector Machine | 0.4905 ± 0.0165 | 0.5952 ± 0.0503 | 0.5140 ± 0.0135 | 0.5936 ± 0.0138 |
| Decision Tree | 0.4891 ± 0.0157 | 0.4895 ± 0.0160 | 0.4897 ± 0.0155 | 0.5491 ± 0.0136 |

The top mean macro F1 is Logistic Regression (0.5534); the runner-up is Gradient Boosting (0.5364), a difference of 0.0170. Across identical folds the top model's mean paired advantage is 0.0170 (paired-difference SD 0.0186) and it wins 17/25 folds. These are descriptive, correlated CV folds and do not establish a statistically significant winner.

This lead is small relative to fold-to-fold paired variation; the models should be treated as practically close rather than as a decisive winner.
Logistic Regression leads in macro recall and weighted F1, while Gradient Boosting has slightly higher macro precision. The difference is therefore a precision/recall tradeoff as well as a small macro-F1 lead; macro F1 favors the more balanced Logistic Regression result.

### First Semester

| Classifier | Macro F1 | Macro precision | Macro recall | Weighted F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6646 ± 0.0157 | 0.6944 ± 0.0193 | 0.6573 ± 0.0139 | 0.7336 ± 0.0112 |
| Gradient Boosting | 0.6592 ± 0.0169 | 0.6892 ± 0.0216 | 0.6527 ± 0.0146 | 0.7325 ± 0.0122 |
| Support Vector Machine | 0.6521 ± 0.0141 | 0.7006 ± 0.0216 | 0.6427 ± 0.0120 | 0.7256 ± 0.0106 |
| Random Forest | 0.6280 ± 0.0185 | 0.6996 ± 0.0287 | 0.6285 ± 0.0146 | 0.7123 ± 0.0134 |
| Decision Tree | 0.5850 ± 0.0162 | 0.5858 ± 0.0159 | 0.5853 ± 0.0169 | 0.6523 ± 0.0146 |
| K-Nearest Neighbors | 0.5741 ± 0.0169 | 0.5927 ± 0.0191 | 0.5700 ± 0.0156 | 0.6472 ± 0.0141 |

The top mean macro F1 is Logistic Regression (0.6646); the runner-up is Gradient Boosting (0.6592), a difference of 0.0054. Across identical folds the top model's mean paired advantage is 0.0054 (paired-difference SD 0.0192) and it wins 15/25 folds. These are descriptive, correlated CV folds and do not establish a statistically significant winner.

This lead is small relative to fold-to-fold paired variation; the models should be treated as practically close rather than as a decisive winner.
Logistic Regression leads in macro recall and weighted F1, while the Support Vector Machine has the highest macro precision. Gradient Boosting's repeated-CV macro F1 is very close to Logistic Regression, and the baseline's one-repeat selection of Gradient Boosting is not robust to the repeated-fold comparison.

The repeated-CV ranking reverses the original one-repeat baseline ordering: Logistic Regression averages 0.6646, while Gradient Boosting averages 0.6592. The 0.00538 gap is tiny relative to paired-fold variation, so the baseline Gradient Boosting selection and repeated-CV Logistic Regression lead are a practical tie, not robust superiority for either model.

Across the same repeated folds, Logistic Regression's mean macro F1 rises from 0.5534 with admission features to 0.6646 with first-semester features (+0.1111). This like-for-like comparison supports added predictive value from first-semester information on this dataset. It does not establish that all six semester features help equally or that the model improves student outcomes.

## Generalization

| Scenario | Selected model | Train macro F1 | Repeated CV macro F1 | Baseline test macro F1 | Train − CV | CV − test |
|---|---|---:|---:|---:|---:|---:|
| admission | Logistic Regression | 0.6055 | 0.5534 ± 0.0154 | 0.5053 | 0.0521 | 0.0481 |
| first_semester | Gradient Boosting | 0.7449 | 0.6592 ± 0.0169 | 0.6233 | 0.0857 | 0.0359 |

Both selected models have lower performance on unseen folds and the held-out test set than on the training data. Admission Logistic Regression has a train-to-CV macro-F1 gap of 0.052; the first-semester Gradient Boosting gap is larger at 0.086, consistent with more overfitting. Test macro F1 is also below repeated CV by 0.048 and 0.036, respectively. The test results indicate some generalization, but also meaningful degradation; one holdout cannot distinguish overfitting from cohort sampling variation. Training scores are in-sample and expected to be optimistic. Neither the test score nor these diagnostics were used to alter model selection.

## Held-out classification errors

Per-class scores below come from the saved baseline models and the untouched test split.

| Scenario | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| admission | Dropout | 0.6588 | 0.5915 | 0.6234 | 284 |
| admission | Enrolled | 0.2568 | 0.1195 | 0.1631 | 159 |
| admission | Graduate | 0.6547 | 0.8235 | 0.7295 | 442 |
| first_semester | Dropout | 0.7528 | 0.7183 | 0.7351 | 284 |
| first_semester | Enrolled | 0.4021 | 0.2453 | 0.3047 | 159 |
| first_semester | Graduate | 0.7698 | 0.9005 | 0.8300 | 442 |

Confusion matrices use actual class as rows and predicted class as columns. In both experiments, Dropout false negatives are the Dropout row's Enrolled and Graduate cells; Dropout false positives are the Enrolled/Graduate rows in the Dropout column. See `confusion_matrices.json` and the two confusion-matrix plots for exact counts.

**admission:** Dropout false negatives = 116 ({'Enrolled': 26, 'Graduate': 90}); Dropout false positives = 87 ({'Enrolled': 38, 'Graduate': 49}).
The most common single confusion is actual Enrolled predicted as Graduate (102 cases).
**first_semester:** Dropout false negatives = 80 ({'Enrolled': 31, 'Graduate': 49}); Dropout false positives = 67 ({'Enrolled': 50, 'Graduate': 17}).
The most common single confusion is actual Enrolled predicted as Graduate (70 cases).

Missed Dropout cases can delay outreach to students who may need support. False alerts can consume advisor capacity and may stigmatize students. Predictions should therefore support human review and timely, supportive contact, not automatic punitive decisions. A deployment threshold or intervention policy requires separate prospective evaluation.

Enrolled is the weakest-recalled class in both scenarios (0.1195 for admission and 0.2453 for first semester); most of its errors are predictions of Graduate. Its low support (159 test examples versus 284 Dropout and 442 Graduate) and overlap with the other outcomes may contribute, but the analysis does not isolate the cause. This is a material blind spot if Enrolled students also need targeted follow-up.

## Permutation importance

Permutation importance was computed on the training partition with the selected saved pipeline, using macro F1 and 10 shuffles per feature. The test set and second-semester fields were excluded. Values are the mean decrease in in-sample macro F1 when a raw feature is permuted; they can be optimistic because the fitted model is evaluated on its own training records and correlated features can share importance. Treat rankings as descriptive, not causal.

### Admission: top features

| Feature | Mean decrease in train macro F1 | SD |
|---|---:|---:|
| Course | 0.06452 | 0.00569 |
| Tuition fees up to date | 0.06324 | 0.00450 |
| Application mode | 0.03763 | 0.00387 |
| Father's occupation | 0.02113 | 0.00315 |
| Scholarship holder | 0.01846 | 0.00534 |
| Mother's occupation | 0.01664 | 0.00359 |
| Father's qualification | 0.01319 | 0.00301 |
| Debtor | 0.00921 | 0.00293 |
| Admission grade | 0.00803 | 0.00398 |
| Gender | 0.00761 | 0.00324 |

### First Semester: top features

| Feature | Mean decrease in train macro F1 | SD |
|---|---:|---:|
| Curricular units 1st sem (approved) | 0.20827 | 0.00513 |
| Tuition fees up to date | 0.06637 | 0.00198 |
| Course | 0.03864 | 0.00317 |
| Curricular units 1st sem (enrolled) | 0.03143 | 0.00255 |
| Curricular units 1st sem (evaluations) | 0.02728 | 0.00373 |
| Curricular units 1st sem (grade) | 0.02298 | 0.00342 |
| Age at enrollment | 0.02042 | 0.00366 |
| Mother's occupation | 0.01680 | 0.00333 |
| Scholarship holder | 0.01193 | 0.00205 |
| Unemployment rate | 0.01181 | 0.00343 |

### Shared admission-time predictors

| Shared feature | Admission model importance | First-semester model importance |
|---|---:|---:|
| Tuition fees up to date | 0.06324 | 0.06637 |
| Course | 0.06452 | 0.03864 |
| Age at enrollment | 0.00183 | 0.02042 |
| Mother's occupation | 0.01664 | 0.01680 |
| Scholarship holder | 0.01846 | 0.01193 |
| Unemployment rate | 0.00422 | 0.01181 |
| Father's occupation | 0.02113 | 0.01125 |
| Admission grade | 0.00803 | 0.00910 |

Both feature sets share the same 24 admission predictors; the first-semester predictors are additional inputs. Tuition-fee status and Course are among the strongest shared features in both scenarios. The largest added importance is first-semester approved units, followed by enrolled/evaluated units and grade. Rankings are in `feature_importance_comparison.csv`. These are model reliance measures, not causal effects.

## Model stability

Repeated-fold distributions and paired fold deltas are saved as CSV and plots. Rankings are stable only if a model leads consistently across the same folds; small differences relative to the paired-difference spread imply rank instability. The Gradient Boosting/Logistic Regression near-tie in the first-semester experiment should not be presented as a decisive ranking. Repeated folds overlap in their training observations, so the 25 scores are not independent replicates.

## Limitations and possible bias

- The UCI records reflect a particular institution, period, and operational definition of Dropout/Graduate/Enrolled; external validity is unknown.
- Random stratified splitting does not test performance on a future cohort or a different institution. Temporal and institution-level validation may be needed.
- Class imbalance and unequal costs of missed Dropout versus false alerts make aggregate F1 insufficient for policy decisions.
- Feature associations are not causal. Admission and first-semester attributes may encode socioeconomic or other protected-group differences; fairness and privacy analysis is required before use.
- The first-semester scenario is only actionable after those semester data become available. Outcome timing must be verified against real intervention windows.
- Permutation importance here is training-set based and affected by correlated predictors; it does not prove feature effects.
- No probability calibration, decision thresholds, subgroup assessment, or prospective impact evaluation was included in this phase.

## Recommendations for the next experimentation phase

1. Treat admission Logistic Regression as the current interpretable baseline and first-semester Gradient Boosting/Logistic Regression as tied candidates; retain macro F1 and Dropout recall as key measures.
2. Before tuning, lock an evaluation protocol; use nested or otherwise training-only model selection, and preserve the current test set for a single final confirmation.
3. Assess probability calibration and decision thresholds against explicit costs for missed Dropout cases and false alerts, with advisor capacity included.
4. Evaluate subgroup performance, data privacy, and fairness with appropriate institutional stakeholders.
5. Validate on a later cohort or another institution and conduct a prospective, human-reviewed pilot before claiming intervention benefit.
6. For more credible interpretation, estimate permutation importance on a training-only validation/CV scheme and examine correlated-feature groups.

## Artifacts

All diagnostics are saved in `results/analysis/`. Existing baseline files in `results/metrics/`, `results/plots/`, and `results/models/` were not overwritten.
