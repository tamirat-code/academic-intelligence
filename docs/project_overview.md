# Project Overview

## Purpose

This project studies whether student academic outcomes can be classified at two decision times: admission and after the first semester. The intended academic context is early support for students who may need help. A classifier output is not a diagnosis, a causal explanation, or a substitute for student and advisor judgment.

The work is organized into six completed experimental phases: EDA; baseline model development; hyperparameter optimization; validation and robustness analysis; explainability; and final model comparison. Phase 7 documents the work. This phase does not train models or alter earlier artifacts.

## Questions

1. How well can the outcome class be predicted from admission-time information?
2. How do results change when six first-semester measurements are available?
3. What class-specific errors and generalization limitations remain?
4. Which inputs contribute most to the two selected fitted models, in the descriptive sense supported by SHAP?

## Scenarios

### Admission

Uses 24 admission-time fields. It is the earliest of the two prediction settings and has the larger observed generalization gap for its selected tuned model. The Phase 3 selection is a tuned Random Forest.

### First semester

Uses the 24 admission-time fields and six first-semester fields. Its saved selected tuned model is Logistic Regression. This scenario performs better on the saved Macro F1 and Enrolled-recall measures, but Dropout recall is below the Phase 1 baseline. Its predictions are only useful operationally if all inputs are available before the real intervention deadline.

The scenarios are evaluated separately. Their feature sets represent different availability times; their model score differences do not establish that a particular semester feature causes a student outcome.

## Project organization

`src/student_performance/` contains configuration, loading/split, preprocessing, baseline model, evaluation, diagnostics, tuning, validation, visualization, and explainability modules. `notebooks/` retains the completed EDA and preprocessing notebooks. `results/` contains saved metrics, reports, plots, serialized pipelines, and phase-specific audit metadata. See the complete tree in the repository [README](../README.md).

## Current status

The Phase 3 selected pipelines are retained unchanged: Admission Random Forest and First-Semester Logistic Regression. They are promising research candidates, not production systems. The comparison report does not claim a controlled pilot is presently justified. Prospective or external validation, fairness and privacy assessment, calibration work where probabilities are used, and operational testing are still needed.

