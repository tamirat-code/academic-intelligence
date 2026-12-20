# Phase 6: Final Model Comparison and Selection

## Scope and decision integrity

This report consolidates saved Phase 1 baseline metrics, Phase 2 experimental-analysis diagnostics, Phase 3 tuning/selection and held-out metrics, Phase 4 validation, and Phase 5 explainability. It does not retrain or retune models, generate test predictions, or use test results to make a new selection. The Phase 3 selected models remain the candidates under review: Admission Random Forest and First-Semester Logistic Regression. The old baseline and tuned test metrics are compared descriptively on the same held-out split; that comparison is not an independent evaluation of the difference.

Baseline CV values below are the saved Phase 2 baseline CV results, which align with the saved training-to-validation gaps. Tuned CV values are Phase 3 GridSearchCV validation means. Generalization gap is mean training-fold Macro F1 minus mean validation-fold Macro F1 from the saved corresponding phase summaries. Test metrics are the previously saved one-time evaluation. All metrics are for the existing 80/20 stratified split.

## Consolidated performance

| Scenario | Stage / model | CV Macro F1 (SD) | Test Macro F1 | Test accuracy | Test macro precision | Test macro recall | Test weighted F1 | Dropout precision | Dropout recall | Dropout F1 | Enrolled recall | Train-validation gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Admission | Baseline Logistic Regression | 0.5534 (0.0154) | 0.5053 | 0.6226 | 0.5234 | 0.5115 | 0.5937 | 0.6588 | 0.5915 | 0.6234 | 0.1195 | 0.0604 |
| Admission | Tuned Random Forest | 0.5837 (0.0145) | 0.5544 | 0.5932 | 0.5563 | 0.5611 | 0.6040 | 0.6291 | 0.6092 | 0.6190 | 0.4340 | 0.2467 |
| First semester | Baseline Gradient Boosting | 0.6592 (0.0169) | 0.6233 | 0.7243 | 0.6416 | 0.6213 | 0.7052 | 0.7528 | 0.7183 | 0.7351 | 0.2453 | 0.1024 |
| First semester | Tuned Logistic Regression | 0.6810 (0.0191) | 0.6590 | 0.6994 | 0.6650 | 0.6673 | 0.7120 | 0.7814 | 0.6796 | 0.7269 | 0.5597 | 0.0515 |

### Changes from baseline to tuned

**Admission:** saved CV Macro F1 increases by 0.0303 and saved test Macro F1 by 0.0491. Test macro precision, macro recall, and weighted F1 rise by 0.0329, 0.0496, and 0.0104. Dropout recall rises 0.0176 and Enrolled recall rises 0.3145, while Dropout precision falls 0.0297 and test accuracy falls 0.0294. The train-validation gap grows from 0.0604 to 0.2467. This is a meaningful overfitting warning despite the improved saved test macro F1. In the Phase 3 CV comparison, SVM's mean Macro F1 (0.5839) is only 0.00018 above the selected forest (0.5837); the saved Phase 3 selection procedure considered class recall and stability within its one-standard-error eligible set. The test score is not a reason to revisit that choice here.

**First semester:** saved CV Macro F1 rises by 0.0218 and saved test Macro F1 by 0.0357. Macro precision, macro recall, and weighted F1 improve by 0.0235, 0.0460, and 0.0068. Enrolled recall rises substantially, by 0.3145. Dropout recall falls by 0.0387 and Dropout F1 falls by 0.0082; accuracy falls by 0.0249. The train-validation gap narrows from 0.1024 to 0.0515. Phase 3 repeated-fold analysis found Logistic Regression and Gradient Boosting close (0.0054 average Macro F1 difference, within paired-fold variation), so the chosen model should not be portrayed as decisively superior in all respects.

## Reliability and class-specific consequences

### Cross-validation stability and learning curves

The Phase 4 fixed-parameter repeated stratified CV on training data reports Admission Random Forest Macro F1 **0.5822 ± 0.0180** over 15 folds and First-Semester Logistic Regression **0.6760 ± 0.0175** over 15 folds. These results are close to their Phase 3 CV means and suggest similar fold-level performance under resampling. They are not independent replications: folds overlap, and the selected configurations were already chosen on the same training set. This is not nested CV and may retain selection optimism.

At the largest learning-curve size (2,359 training rows), validation Macro F1 was 0.5703 for admission and 0.6732 for first semester. The final interval changed by -0.0044 and +0.0008, respectively, which looks nearly flat over the tested sample range. Admission training Macro F1 remained 0.8292 versus validation 0.5703, a pronounced separation consistent with the large train-validation gap. The learning curve does not establish a universal plateau or external generalization.

### Class weaknesses

Enrolled is the hardest class. In the saved test metrics, tuned Enrolled recall is 0.4340 for admission and 0.5597 for first semester, versus 0.1195 and 0.2453 in their respective baselines. A missed Dropout can delay supportive outreach; incorrectly labeling an Enrolled student as Dropout can create unnecessary contact, stigma, and advisor workload. Those costs differ and cannot be resolved by Macro F1 alone. First-semester tuned Dropout recall (0.6796) is below its baseline (0.7183), so its Enrolled improvement entails a meaningful early-warning trade-off. Admission tuned Dropout recall (0.6092) modestly exceeds baseline (0.5915), but it still misses about 39% of Dropout cases on this holdout.

The first-semester tuned model’s saved confidence summary has lower ECE (0.0104 vs 0.0852 for admission) in repeated out-of-fold training predictions, but those repeated predictions are dependent and post-selection; this is exploratory and not formal independent calibration evidence. Avoid treating predicted probabilities as calibrated risk estimates.

## Explainability findings

Phase 5 explained the fixed models with TreeExplainer for Admission Random Forest (class-probability output) and LinearExplainer for First-Semester Logistic Regression (decision-score/margin output). Admission’s leading global features included Course, Tuition fees up to date, Scholarship holder, Application mode, and Gender. First-semester explanations prominently included first-semester units approved, Course, Father’s qualification, and units enrolled. These are model associations, not causal effects or intervention targets. The output scales differ, correlated inputs may share attribution, and the one-hot/SHAP background assumptions affect rankings. The observed importance of semester features supports their predictive use in this fitted model, not that changing those features causes an outcome.

## Final recommendations, kept separate by scenario

### Admission prediction

**Recommendation:** Keep the tuned Random Forest as the current **promising research candidate**. It improves saved CV and test Macro F1 over the baseline and improves both Dropout and Enrolled recall, but the 0.2467 train-validation gap is a substantial overfitting concern. Continue research with later-cohort or institution-level validation and careful review of subgroup errors. **Controlled pilot: not yet. Production: not ready.**

### First-semester prediction

**Recommendation:** Keep the tuned Logistic Regression as the current **promising research candidate**. It has stronger saved CV/test Macro F1 and Enrolled recall, and its gap is smaller than the baseline’s. However, its Dropout recall is lower than the baseline, Enrolled remains the weakest class, and the closely ranked tuned alternatives make superiority uncertain. Verify that every first-semester input is available before the intended support window. **Controlled pilot: not yet. Production: not ready.**

A controlled, human-reviewed pilot could be considered only after independent cohort validation, explicit error-cost and intervention-capacity decisions, fairness and privacy review, probability calibration if probabilities will be acted on, and operational testing. Predictions should support timely, non-punitive review rather than automatic decisions. Neither model is production ready: external validation, fairness assessment, privacy review, and operational testing are still required.

## Limitations of this comparison

- The single test split is now a previously used holdout. Its saved metrics are included for transparency, not as fresh confirmation or as a model-selection criterion.
- Phase 3 selection and Phase 4 fixed-parameter validation use the same training cohort. Repeated folds overlap; no nested CV or independent prospective cohort is available.
- The source dataset represents a particular institution and period. Temporal drift, institutional transfer, and subgroup performance remain unknown.
- Class imbalance, error costs, human capacity, and possible harms are not summarized by aggregate scores. Enrolled has the lowest recall in both selected models.
- Confidence diagnostics are exploratory and do not establish calibration.
- First-semester features may be predictive because of temporal proximity to the outcome; operational availability and leakage relative to the actual intervention date must be checked.
- Explainability measures model reliance under chosen representations/backgrounds; they do not establish causality, fairness, or stability across cohorts.

## Audit and files

`audit_metadata.json` records hashes of the source reports, metrics, selections, and saved pipelines. `consolidated_comparison.csv` contains the numeric comparison. `model_selection_summary.json` records the preserved selections and recommendation statuses. The plots compare saved Macro F1, class recall, and training-validation gaps. No models or Phase 1–5 result artifacts were written by this phase.
