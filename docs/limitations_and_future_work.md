# Limitations and Future Work

## Limitations of the evidence

### Data and external validity

The local dataset has 4,424 records from one institutional setting and period. The existing stratified random split does not test a future cohort, transfer to another institution, or performance under changed academic policies. Population shift, target-definition differences, and outcome timing may alter results.

### Model selection and validation

Grid search chooses the best candidate from many configurations, so the selected CV score can be optimistic. Phase 4 held selected hyperparameters fixed but used the same training cohort; it was not nested CV. Repeated folds overlap. The saved test metrics are one post-selection random holdout and have already been used for reporting. They cannot serve as an untouched confirmation for future decisions.

### Class imbalance and error costs

Graduate is the largest class (49.93%) and Enrolled the smallest (17.95%). Enrolled is the most difficult class for both selected models. The consequences of missing a potential Dropout student and incorrectly flagging an Enrolled student differ. Macro F1 gives equal weight to classes, but no stakeholder-specified cost matrix, advisor capacity, acceptable alert burden, or support policy was evaluated. No probability threshold was optimized for an intervention.

### Timing and data leakage

Second-semester information is excluded. The first-semester scenario is valid only if all six semester features are available before the practical intervention deadline and are not observed after the outcome or after the opportunity for support. This temporal relationship requires domain verification.

### Fairness, privacy, and explainability

No subgroup fairness or privacy assessment was completed. Features including gender, age, nationality, family qualifications/occupations, and institutional/financial indicators may reflect unequal structural conditions. SHAP and permutation importance explain model behavior under specific assumptions; they are not causal evidence and cannot establish fairness. Correlated variables can obscure how importance is allocated.

### Calibration and deployment

Repeated OOF reliability summaries are exploratory and dependent. There is no independent calibration evaluation, security review, monitoring plan, integration test, user research, or operational pilot. The selected pipelines are not production-ready and no API/deployment system is included.

## Recommendations

1. Preserve the current test split as spent. Collect a later cohort or external institutional dataset for independent validation.
2. For future model selection, predefine the split/CV procedure and use nested CV or a separate development validation cohort; retain a fresh external test set for one final evaluation.
3. Agree on intervention objectives and the relative costs of missed Dropout cases, false alerts, and Enrolled/Graduate confusion with student-support stakeholders. Evaluate class recall, precision, workload, and potential harms together.
4. Check calibration on independent data if probabilities are to be interpreted as risk. Set thresholds only on development/validation data tied to an explicit policy, never by repeatedly checking the spent test set.
5. Assess subgroup performance, fairness, data minimization, access, consent/legal basis, retention, and privacy with institutional review before any real student use.
6. Verify feature availability and label/outcome timing for the first-semester scenario. Document the exact prediction date and intended action window.
7. Test whether findings and SHAP rankings persist across cohorts, institutions, and correlated-feature groups. Treat explanation results as model descriptions, not interventions.
8. If a pilot is later justified, keep it controlled, human-reviewed, supportive rather than punitive, and evaluate prospective impact and unintended harms.

## Current model status

Admission Random Forest and First-Semester Logistic Regression are promising research candidates under the existing Phase 3 selection. Neither is presently recommended for a controlled pilot or production deployment. External validation, fairness assessment, privacy review, and operational testing are prerequisites to any production claim.

