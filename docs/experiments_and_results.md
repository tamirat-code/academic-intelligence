# Experiments and Results

All numbers below are copied from saved reports and CSV files. The held-out test results are previously generated results; they are not a new evaluation or a basis for changing model selection.

## Baseline: all six classifiers

Baseline CV used five stratified folds on the training partition. The selected baseline for Admission was Logistic Regression (Macro F1 0.5530 ± 0.0146); for First Semester it was Gradient Boosting (0.6587 ± 0.0271). First-semester Logistic Regression was almost tied at 0.6586 ± 0.0170. Detailed rows for all six models are in `results/metrics/admission_cv_results.csv` and `first_semester_cv_results.csv`.

The selected baseline test metrics, saved in `results/metrics/test_metrics.csv`, were:

| Scenario | Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Dropout recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Admission | Logistic Regression | 0.6226 | 0.5234 | 0.5115 | 0.5053 | 0.5937 | 0.5915 |
| First semester | Gradient Boosting | 0.7243 | 0.6416 | 0.6213 | 0.6233 | 0.7052 | 0.7183 |

## Hyperparameter optimization

All six models were tuned separately for both scenarios, using compact GridSearchCV spaces and training-only stratified folds. Macro F1 was the primary optimization score. The best candidate CV Macro F1 means and standard deviations are reported in the Phase 3 report and `results/tuning/comparison/phase_comparison.csv`.

| Scenario | Phase 3 selected model | CV Macro F1 (SD) | CV Dropout recall | CV Enrolled recall | One-SE eligible set |
|---|---|---:|---:|---:|---|
| Admission | Random Forest | 0.5837 (0.0145) | 0.6173 | 0.4787 | Random Forest, SVM |
| First semester | Logistic Regression | 0.6810 (0.0191) | 0.7088 | 0.5606 | Logistic Regression, Random Forest, SVM |

Admission SVM has a CV mean of 0.5839, only about 0.00018 above the selected forest. In the first-semester scenario, Random Forest has the highest CV mean (0.6877), while Logistic Regression is within the one-SE candidate set. The saved selection rule then considers class recalls, variability, and gap. This is a small-sample CV selection rule, not a claim of statistical significance.

## Saved final comparison

| Scenario | Stage/model | CV Macro F1 (SD) | Test Macro F1 | Accuracy | Macro precision | Macro recall | Weighted F1 | Dropout precision | Dropout recall | Dropout F1 | Enrolled recall | Train-validation gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Admission | Baseline Logistic Regression | 0.5534 (0.0154) | 0.5053 | 0.6226 | 0.5234 | 0.5115 | 0.5937 | 0.6588 | 0.5915 | 0.6234 | 0.1195 | 0.0604 |
| Admission | Tuned Random Forest | 0.5837 (0.0145) | 0.5544 | 0.5932 | 0.5563 | 0.5611 | 0.6040 | 0.6291 | 0.6092 | 0.6190 | 0.4340 | 0.2467 |
| First semester | Baseline Gradient Boosting | 0.6592 (0.0169) | 0.6233 | 0.7243 | 0.6416 | 0.6213 | 0.7052 | 0.7528 | 0.7183 | 0.7351 | 0.2453 | 0.1024 |
| First semester | Tuned Logistic Regression | 0.6810 (0.0191) | 0.6590 | 0.6994 | 0.6650 | 0.6673 | 0.7120 | 0.7814 | 0.6796 | 0.7269 | 0.5597 | 0.0515 |

The complete precision values and exact underlying precision are available in `results/final_comparison/consolidated_comparison.csv`. Baseline CV values and gaps come from the saved Phase 2 baseline generalization summary; tuned CV and gap values come from Phase 3. The same existing test split is used in the saved baseline and tuned rows, so comparisons are descriptive and not a fresh independent benchmark.

### Admission interpretation

The tuned Random Forest improved saved CV Macro F1 by 0.0303 and saved test Macro F1 by 0.0491. Macro precision, macro recall, weighted F1, Dropout recall, and Enrolled recall increased; test accuracy and Dropout precision decreased. Enrolled recall increased from 0.1195 to 0.4340. However, the training-fold to validation-fold Macro F1 gap rose from 0.0604 to 0.2467. This indicates a meaningful overfitting concern. The selected forest is a promising research candidate, not a production recommendation.

### First-semester interpretation

Tuned Logistic Regression improved saved CV Macro F1 by 0.0218 and test Macro F1 by 0.0357. Enrolled recall rose from 0.2453 to 0.5597 and the gap narrowed from 0.1024 to 0.0515. However, accuracy declined from 0.7243 to 0.6994 and Dropout recall fell from 0.7183 to 0.6796. Thus this scenario's stronger aggregate and Enrolled results trade against detecting some Dropout students. The tuned Logistic Regression remains a promising research candidate, with alternatives close in CV performance.

## Per-class test metrics of selected tuned models

| Scenario | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Admission | Dropout | 0.6291 | 0.6092 | 0.6190 | 284 |
| Admission | Enrolled | 0.3122 | 0.4340 | 0.3632 | 159 |
| Admission | Graduate | 0.7275 | 0.6403 | 0.6811 | 442 |
| First semester | Dropout | 0.7814 | 0.6796 | 0.7269 | 284 |
| First semester | Enrolled | 0.3836 | 0.5597 | 0.4552 | 159 |
| First semester | Graduate | 0.8300 | 0.7624 | 0.7948 | 442 |

Graduate is generally recognized best. Enrolled has the lowest class F1 in each selected model. Missed Dropout cases can delay supportive outreach; false Dropout alerts can consume advisor time and cause stigma. These costs require an explicit policy and human review, not just a higher overall score.

## Phase 2 model comparison and feature analysis

Phase 2's repeated five-fold × five-repeat analysis put Admission Logistic Regression at 0.5534 ± 0.0154. For first semester, Logistic Regression averaged 0.6646 ± 0.0157 and Gradient Boosting 0.6592 ± 0.0169; a 0.0054 lead is small compared with paired-fold variation. Phase 3 then tuned all six models using its documented five-fold search. CV scores from different phases have different resampling/search contexts and should not be read as identical estimates.

Phase 2 permutation importance was computed on training data. Course and tuition-fee status ranked near the top for Admission; first-semester units approved ranked first for First Semester. Since the fitted models were evaluated on their training records for this importance analysis, it can overstate importance and correlated predictors can share signal.

## Phase 5 SHAP summaries

- **Admission Random Forest:** TreeExplainer in class-probability space. Leading global features: Course, Tuition fees up to date, Scholarship holder, Application mode, and Gender.
- **First-semester Logistic Regression:** LinearExplainer in multiclass decision-score/margin space. Leading features: first-semester units approved, Course, Father's qualification, first-semester units enrolled, and Father's occupation.

These are model-specific descriptive attributions, not causal effects. The SHAP outputs use different units, so raw value magnitudes should not be compared across scenarios. Correlated variables and one-hot encoding affect attribution allocation. See `results/explainability/explainability_report.md` and the per-feature tables for class-specific results.

## Authoritative artifacts

- Phase 1: `results/metrics/`, `results/models/`, `results/plots/`.
- Phase 2: `results/analysis/experimental_analysis.md` and its metrics/plots.
- Phase 3: `results/tuning/hyperparameter_optimization_report.md`, candidate CSVs, selections, and final metric files.
- Phase 4: `results/validation/model_validation_report.md` and its validation CSVs/plots.
- Phase 5: `results/explainability/explainability_report.md`, feature tables, metadata, and plots.
- Phase 6: `results/final_comparison/final_model_comparison_report.md`, consolidated CSV, model-selection summary, and audit metadata.

