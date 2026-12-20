# Methodology

## 1. Loading and validation

`load_data()` reads `data/data.csv` with a semicolon separator, strips whitespace from headers, validates all required columns and feature counts, and checks for missing target labels. The prediction target is `Target`, with classes Dropout, Enrolled, and Graduate.

## 2. Feature scenarios and split

The feature tuples in `src/student_performance/config.py` are the source of truth: 24 admission-time features and those 24 plus six first-semester fields. No second-semester fields enter either scenario. `train_test_split` uses `test_size=0.20`, `stratify=y`, and `random_state=42`. The 3,539 train and 885 test row indices are shared exactly between scenarios. The saved validation audit confirms the split and feature boundaries.

The test split is reserved for the saved final evaluation. It is not passed into cross-validation or hyperparameter search. Phase 4 validation and Phase 5 explanation use training data for their fold/sample analyses and read existing test results where needed.

## 3. Preprocessing

There are 18 categorical admission-time variables, identified explicitly in `CATEGORICAL_FEATURES`. The remaining admission fields and all six first-semester fields are treated as numeric. `make_preprocessor()` builds a `ColumnTransformer` with:

- Numeric branch: median `SimpleImputer`, then `StandardScaler`.
- Categorical branch: most-frequent `SimpleImputer`, then `OneHotEncoder(handle_unknown="ignore")`.

Each preprocessor is a step in a scikit-learn `Pipeline` with its classifier. It is therefore fit within each training fold during CV and grid search. This prevents the imputation, scaling, and category vocabulary from being learned from validation/test records. Although the EDA reports no missing values, imputers remain in the pipeline for robust handling of missing input values.

## 4. Baseline comparison

Phase 1 evaluates six classifiers separately for both feature sets: Logistic Regression, Decision Tree, Random Forest, Support Vector Machine (`SVC`), K-Nearest Neighbors, and Gradient Boosting. `StratifiedKFold` uses five shuffled folds and `random_state=42` on training rows. Mean CV Macro F1 is the baseline model-selection criterion. The selected baseline models were Logistic Regression for Admission (CV Macro F1 0.5530) and Gradient Boosting for First Semester (0.6587). Existing baseline artifacts are in `results/metrics/`, `results/models/`, and `results/plots/`.

## 5. Phase 2 analysis

Phase 2 compared the six baseline classifiers with repeated stratified CV on training data, using consistent folds across competitors. It included score distributions, paired fold differences, saved confusion-matrix/class metrics from the prior final evaluation, training-set permutation importance, and generalization summaries. Because the permutation importance used the fitted model on training rows, it is descriptive and can be optimistic. Phase 2 did not select the Phase 3 models.

## 6. Hyperparameter optimization

Phase 3 applies `GridSearchCV` separately to all six classifiers in both scenarios. It uses the same five-fold stratified training-only split scheme and leakage-safe pipelines. Macro F1 is the refit/optimization metric; macro precision, macro recall, weighted F1, accuracy, Dropout recall, and Enrolled recall are also saved. Compact search spaces and candidate-level results are in `results/tuning/{scenario}/search_spaces.json` and `grid_search/`.

Selection first identifies models within one standard error of the best CV Macro F1. Among eligible candidates, the saved rule prioritizes Dropout recall, then Enrolled recall, lower Macro F1 standard deviation, lower train-validation gap, and higher mean CV Macro F1. It selects tuned Random Forest for Admission and tuned Logistic Regression for First Semester. Selection is based on training CV; test results did not enter selection.

Scikit-learn 1.10.0 uses Logistic Regression's `alpha` and `l1_ratio` API in the saved grid. The code includes a compatibility branch for older versions that use `C` and `penalty`. Version differences can affect serialized model loading and optimizer behavior; use the recorded environment when reproducing artifacts.

## 7. Evaluation

Reported overall metrics are accuracy, macro precision, macro recall, Macro F1, and weighted F1. Macro averages give each class equal weight; weighted F1 weights by class support. Dropout precision, recall, and F1 and Enrolled recall are reported separately because missed Dropout students and false alerts have different consequences, and Enrolled is a persistent weakness. Confusion matrices show actual classes by rows and predicted classes by columns.

Each selected Phase 3 pipeline was evaluated once on the fixed held-out test split, after selection. Those stored metrics are now used for comparison only. No new predictions were made for Phase 6 or this documentation phase.

## 8. Phase 4 validation and Phase 5 explanations

Phase 4 applies repeated stratified 5-fold CV × 3 repeats to the fixed selected pipelines on training data, with learning curves and exploratory confidence/reliability diagnostics. These diagnostics do not retune the models. Repeated folds overlap, and the selected hyperparameters were chosen on the same training dataset; these estimates are not nested-CV or independent external validation. Existing test metrics/confusions are read rather than regenerated.

Phase 5 loads the saved Phase 3 pipelines without fitting them. TreeExplainer explains the Admission Random Forest's class probabilities; LinearExplainer explains the First-Semester Logistic Regression's decision-score/margin outputs. Background and explained records are disjoint training examples. One-hot attributions are grouped to raw features for the main tables. SHAP values describe contributions relative to an explainer background, not causal effects. Raw magnitudes across the two models are not comparable because output scales differ.

## 9. Commands and artifact safety

From the repository root, with an environment installed from `requirements-project.txt`:

```bash
PYTHONPATH=src python -m student_performance.train
PYTHONPATH=src python -m student_performance.diagnostics
PYTHONPATH=src python -m student_performance.tuning
PYTHONPATH=src python -m student_performance.validation
PYTHONPATH=src python -m student_performance.explainability
```

These are workflow execution commands and write phase outputs; they are **not** required to read or reproduce this report from saved CSV/JSON. Running them against this completed workspace can overwrite existing phase outputs. The tuning module's `--report-only` option refreshes its report from saved artifacts. Diagnostics and validation also provide `--report-only` refresh options; those commands write report/metadata/plot artifacts and are not fully read-only. No FastAPI or deployment entry point exists in scope.

