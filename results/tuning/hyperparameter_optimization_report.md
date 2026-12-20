# Phase 3: Hyperparameter Optimization

## Method

Each of the six classifiers was optimized separately for admission (24 features) and first-semester (30 features). GridSearchCV used the same shuffled StratifiedKFold five-fold splits as Phase 1 (`random_state=42`), on the original training partition only. Macro F1 was the refit/optimization metric. Macro precision, macro recall, weighted F1, accuracy, Dropout recall, and Enrolled recall were recorded for every candidate. All preprocessing remained inside each sklearn Pipeline and was refit within each CV training fold.

The held-out test rows were not passed to any search or model-selection operation. After both scenario selections were finalized, each selected pipeline was evaluated once on the untouched test split. Baseline and Phase 2 outputs were read for comparison and left unchanged.

The grids are deliberately compact: Logistic Regression varies regularization strength, solver, and class weights while retaining the baseline L2 penalty. In scikit-learn 1.10, `alpha` is the inverse of C; L1 was excluded after the installed multinomial SAGA fits reached the iteration limit without convergence. Trees vary depth, leaf/split constraints, and class weights; SVM varies kernel, C, gamma, and class weights; KNN varies neighbors, voting weights, and Minkowski distance power; Gradient Boosting varies estimator count, learning rate, depth, leaf size, and subsampling. Exact values and all candidate scores are saved per scenario.

## Results for every optimized classifier

CV values are mean ± SD over the five validation folds for the best grid candidate of each classifier.

### Admission

| Classifier | Best CV macro F1 | Macro precision | Macro recall | Weighted F1 | Dropout recall | Enrolled recall |
|---|---:|---:|---:|---:|---:|---:|
| Support Vector Machine | 0.5839 ± 0.0121 | 0.5906 ± 0.0118 | 0.5923 ± 0.0136 | 0.6316 ± 0.0085 | 0.5821 | 0.5055 |
| Random Forest | 0.5837 ± 0.0145 | 0.5854 ± 0.0126 | 0.5914 ± 0.0169 | 0.6317 ± 0.0103 | 0.6173 | 0.4787 |
| Logistic Regression | 0.5734 ± 0.0236 | 0.5834 ± 0.0148 | 0.5840 ± 0.0247 | 0.6211 ± 0.0215 | 0.5857 | 0.5134 |
| Gradient Boosting | 0.5713 ± 0.0114 | 0.6134 ± 0.0161 | 0.5668 ± 0.0101 | 0.6430 ± 0.0095 | 0.6217 | 0.2252 |
| Decision Tree | 0.5154 ± 0.0209 | 0.5505 ± 0.0188 | 0.5373 ± 0.0247 | 0.5567 ± 0.0183 | 0.4880 | 0.5748 |
| K-Nearest Neighbors | 0.5073 ± 0.0179 | 0.5189 ± 0.0206 | 0.5055 ± 0.0157 | 0.5731 ± 0.0155 | 0.5523 | 0.2268 |

Best parameter configurations:
- Support Vector Machine: `{"classifier__C": 2.0, "classifier__class_weight": "balanced", "classifier__gamma": "scale", "classifier__kernel": "rbf"}`
- Random Forest: `{"classifier__class_weight": "balanced", "classifier__max_depth": null, "classifier__min_samples_leaf": 3, "classifier__min_samples_split": 2, "classifier__n_estimators": 400}`
- Logistic Regression: `{"classifier__alpha": 10.0, "classifier__class_weight": "balanced", "classifier__l1_ratio": 0.0, "classifier__solver": "newton-cg"}`
- Gradient Boosting: `{"classifier__learning_rate": 0.1, "classifier__max_depth": 3, "classifier__min_samples_leaf": 5, "classifier__n_estimators": 200, "classifier__subsample": 0.8}`
- Decision Tree: `{"classifier__class_weight": "balanced", "classifier__max_depth": 10, "classifier__min_samples_leaf": 1, "classifier__min_samples_split": 2}`
- K-Nearest Neighbors: `{"classifier__metric": "minkowski", "classifier__n_neighbors": 5, "classifier__p": 1, "classifier__weights": "uniform"}`
Full CV scores for every candidate are in `grid_search/`.

### First Semester

| Classifier | Best CV macro F1 | Macro precision | Macro recall | Weighted F1 | Dropout recall | Enrolled recall |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.6877 ± 0.0201 | 0.6900 ± 0.0191 | 0.6910 ± 0.0199 | 0.7377 ± 0.0172 | 0.7080 | 0.5512 |
| Support Vector Machine | 0.6833 ± 0.0127 | 0.6910 ± 0.0143 | 0.6898 ± 0.0133 | 0.7343 ± 0.0106 | 0.6868 | 0.5811 |
| Logistic Regression | 0.6810 ± 0.0191 | 0.6850 ± 0.0174 | 0.6871 ± 0.0173 | 0.7321 ± 0.0178 | 0.7088 | 0.5606 |
| Gradient Boosting | 0.6785 ± 0.0133 | 0.7043 ± 0.0221 | 0.6698 ± 0.0111 | 0.7439 ± 0.0096 | 0.7528 | 0.3512 |
| Decision Tree | 0.6234 ± 0.0103 | 0.6343 ± 0.0102 | 0.6320 ± 0.0124 | 0.6744 ± 0.0082 | 0.6262 | 0.5465 |
| K-Nearest Neighbors | 0.5789 ± 0.0166 | 0.6135 ± 0.0188 | 0.5712 ± 0.0148 | 0.6511 ± 0.0136 | 0.5866 | 0.2504 |

Best parameter configurations:
- Random Forest: `{"classifier__class_weight": "balanced", "classifier__max_depth": 20, "classifier__min_samples_leaf": 3, "classifier__min_samples_split": 2, "classifier__n_estimators": 200}`
- Support Vector Machine: `{"classifier__C": 10.0, "classifier__class_weight": "balanced", "classifier__gamma": 0.01, "classifier__kernel": "rbf"}`
- Logistic Regression: `{"classifier__alpha": 1.0, "classifier__class_weight": "balanced", "classifier__l1_ratio": 0.0, "classifier__solver": "lbfgs"}`
- Gradient Boosting: `{"classifier__learning_rate": 0.1, "classifier__max_depth": 3, "classifier__min_samples_leaf": 5, "classifier__n_estimators": 200, "classifier__subsample": 1.0}`
- Decision Tree: `{"classifier__class_weight": "balanced", "classifier__max_depth": 10, "classifier__min_samples_leaf": 1, "classifier__min_samples_split": 2}`
- K-Nearest Neighbors: `{"classifier__metric": "minkowski", "classifier__n_neighbors": 5, "classifier__p": 2, "classifier__weights": "distance"}`
Full CV scores for every candidate are in `grid_search/`.

## Final model selection

Selection used training-only CV. First, models within one standard error of the highest mean CV macro F1 were treated as statistically close candidates. Within that set, the selection favored higher Dropout recall, then higher Enrolled recall, lower macro-F1 fold SD, lower training-to-validation gap, and finally higher mean macro F1. Test results did not enter this decision.

**admission: Random Forest** was selected (0.5837 mean CV macro F1 ± 0.0145; Dropout recall 0.6173; Enrolled recall 0.4787). Eligible one-SE candidates: Random Forest, Support Vector Machine.
**first_semester: Logistic Regression** was selected (0.6810 mean CV macro F1 ± 0.0191; Dropout recall 0.7088; Enrolled recall 0.5606). Eligible one-SE candidates: Logistic Regression, Random Forest, Support Vector Machine.

## Comparison with Phases 1 and 2

| Scenario | Classifier | Phase 1 CV macro F1 | Phase 2 repeated CV macro F1 | Phase 3 optimized CV macro F1 | Phase 3 − Phase 1 |
|---|---|---:|---:|---:|---:|
| admission | Support Vector Machine | 0.4894 ± 0.0112 | 0.4905 ± 0.0165 | 0.5839 ± 0.0121 | +0.0945 |
| admission | Random Forest | 0.5108 ± 0.0245 | 0.5106 ± 0.0163 | 0.5837 ± 0.0145 | +0.0730 |
| admission | Logistic Regression | 0.5530 ± 0.0146 | 0.5534 ± 0.0154 | 0.5734 ± 0.0236 | +0.0205 |
| admission | Gradient Boosting | 0.5342 ± 0.0081 | 0.5364 ± 0.0170 | 0.5713 ± 0.0114 | +0.0371 |
| admission | Decision Tree | 0.4902 ± 0.0192 | 0.4891 ± 0.0157 | 0.5154 ± 0.0209 | +0.0252 |
| admission | K-Nearest Neighbors | 0.4930 ± 0.0126 | 0.4948 ± 0.0220 | 0.5073 ± 0.0179 | +0.0143 |
| first_semester | Random Forest | 0.6336 ± 0.0126 | 0.6280 ± 0.0185 | 0.6877 ± 0.0201 | +0.0541 |
| first_semester | Support Vector Machine | 0.6508 ± 0.0149 | 0.6521 ± 0.0141 | 0.6833 ± 0.0127 | +0.0325 |
| first_semester | Logistic Regression | 0.6586 ± 0.0170 | 0.6646 ± 0.0157 | 0.6810 ± 0.0191 | +0.0224 |
| first_semester | Gradient Boosting | 0.6587 ± 0.0271 | 0.6592 ± 0.0169 | 0.6785 ± 0.0133 | +0.0199 |
| first_semester | Decision Tree | 0.5867 ± 0.0146 | 0.5850 ± 0.0162 | 0.6234 ± 0.0103 | +0.0367 |
| first_semester | K-Nearest Neighbors | 0.5778 ± 0.0237 | 0.5741 ± 0.0169 | 0.5789 ± 0.0166 | +0.0011 |

Phase 1 and Phase 3 used the same five-fold split scheme, so their CV score changes are the most directly comparable. Phase 2 used 25 repeated folds; it is a more stable but not identical estimate. Grid search selects the best result among many candidates, so its CV score can be optimistically biased even though every fold is leakage-safe. Final test metrics below provide a single post-selection check and were not used to revise the selection.

## Generalization and training gap

| Scenario | Phase 2 baseline selected model CV gap | Tuned selected model train-fold F1 | Tuned selected model validation F1 | Tuned CV gap |
|---|---:|---:|---:|---:|
| admission | 0.0604 | 0.8305 | 0.5837 | 0.2467 |
| first_semester | 0.1024 | 0.7326 | 0.6810 | 0.0515 |

The gaps compare fold-training to validation performance using five folds for both the Phase 2 baseline-selected pipeline and tuned selected pipeline. Admission's gap increased by +0.1864 (0.0604 to 0.2467), so overfitting increased for the selected Random Forest. First-semester's gap decreased by -0.0508 (0.1024 to 0.0515), consistent with reduced in-fold overfitting for Logistic Regression. The CV mean is post-search and may be optimistic; neither gap alone establishes out-of-sample generalization.

## Final test evaluation

| Scenario | Selected model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Dropout recall | Enrolled recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| admission | Random Forest | 0.5932 | 0.5563 | 0.5611 | 0.5544 | 0.6040 | 0.6092 | 0.4340 |
| first_semester | Logistic Regression | 0.6994 | 0.6650 | 0.6673 | 0.6590 | 0.7120 | 0.6796 | 0.5597 |

### Per-class test metrics

| Scenario | Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|---:|---:|
| admission | Random Forest | Dropout | 0.6291 | 0.6092 | 0.6190 | 284 |
| admission | Random Forest | Enrolled | 0.3122 | 0.4340 | 0.3632 | 159 |
| admission | Random Forest | Graduate | 0.7275 | 0.6403 | 0.6811 | 442 |
| first_semester | Logistic Regression | Dropout | 0.7814 | 0.6796 | 0.7269 | 284 |
| first_semester | Logistic Regression | Enrolled | 0.3836 | 0.5597 | 0.4552 | 159 |
| first_semester | Logistic Regression | Graduate | 0.8300 | 0.7624 | 0.7948 | 442 |

Per-class metrics and confusion matrices are also saved in each scenario folder. These held-out results were computed once after selection.

## Test-set change from the Phase 1 selected baselines

| Scenario | Tuned model | Baseline model | Macro F1 change | Dropout recall change | Enrolled recall change |
|---|---|---|---:|---:|---:|
| admission | Random Forest | Logistic Regression | +0.0491 | +0.0176 | +0.3145 |
| first_semester | Logistic Regression | Gradient Boosting | +0.0357 | -0.0387 | +0.3145 |

Macro F1 and Enrolled recall increased in both scenarios compared with the Phase 1 selected models. Dropout recall increased slightly in admission but decreased in the first-semester scenario. This is a class tradeoff despite the higher aggregate macro F1. Test scores were not used to choose models or tune parameters.

## Which hyperparameters mattered

The `parameter_effects.csv` files summarize the marginal mean CV macro-F1 by parameter value across other grid settings. These ranges are descriptive and can include parameter interactions; they are not causal effects. The most prominent tested settings are:

### Admission
- Random Forest: `class_weight` had the largest observed marginal score range (0.0916) across values in this grid.
- Support Vector Machine: `class_weight` had the largest observed marginal score range (0.0600) across values in this grid.
- Gradient Boosting: `max_depth` had the largest observed marginal score range (0.0477) across values in this grid.
- K-Nearest Neighbors: `n_neighbors` had the largest observed marginal score range (0.0344) across values in this grid.
- Support Vector Machine: `C` had the largest observed marginal score range (0.0334) across values in this grid.
- Gradient Boosting: `learning_rate` had the largest observed marginal score range (0.0215) across values in this grid.
- Gradient Boosting: `n_estimators` had the largest observed marginal score range (0.0212) across values in this grid.
- Logistic Regression: `class_weight` had the largest observed marginal score range (0.0205) across values in this grid.

### First Semester
- Random Forest: `class_weight` had the largest observed marginal score range (0.0692) across values in this grid.
- Gradient Boosting: `max_depth` had the largest observed marginal score range (0.0514) across values in this grid.
- K-Nearest Neighbors: `n_neighbors` had the largest observed marginal score range (0.0277) across values in this grid.
- Decision Tree: `max_depth` had the largest observed marginal score range (0.0274) across values in this grid.
- Logistic Regression: `class_weight` had the largest observed marginal score range (0.0227) across values in this grid.
- Support Vector Machine: `class_weight` had the largest observed marginal score range (0.0216) across values in this grid.
- Support Vector Machine: `C` had the largest observed marginal score range (0.0199) across values in this grid.
- Gradient Boosting: `n_estimators` had the largest observed marginal score range (0.0194) across values in this grid.

## Limitations and recommendations

- The compact grids cover only a subset of useful settings; results do not prove a global optimum.
- Grid search evaluates many candidates, so the best CV score is subject to selection optimism. An independent external cohort or later prospective cohort is needed for stronger generalization evidence.
- Fold scores are based on five folds and can vary with cohort composition; use the Phase 2 repeated-CV analysis as a stability reference.
- Class imbalance persists. Dropout and Enrolled recall should be considered alongside false alerts and advisor capacity; no test-driven threshold changes were made.
- The dataset represents a particular institution and period. Fairness, privacy, and temporal validity need assessment before operational use.
- First-semester predictors are useful only if they are available before the intervention window and before the outcome is determined.

Recommendations: review the saved hyperparameters and CV tradeoffs, keep the Phase 1 and Phase 2 results as immutable references, then use the untouched test result only as this one final comparison. If further model changes are made, validate on a new cohort rather than repeatedly reusing this test set. Evaluate class-specific impact and subgroup fairness before any human-reviewed pilot.

## Output inventory

All new files are under `results/tuning/`; no baseline results, Phase 2 analysis outputs, or baseline model files were overwritten.
