# Student Academic Performance Prediction and Early Intervention System

An undergraduate machine learning project using the UCI *Predict Students' Dropout and Academic Success* dataset (UCI Machine Learning Repository dataset 697). It compares student outcome classification at two points in time. The project is a research prototype; it is not a deployed student-risk service.

## Prediction scenarios

- **Admission prediction:** 24 explicitly defined inputs available at admission.
- **First-semester prediction:** the same 24 admission-time inputs plus six first-semester inputs (30 total).

Both scenarios use the same stratified 80/20 split (`random_state=42`): 3,539 training rows and 885 test rows. All six second-semester features are excluded. Preprocessing is part of each scikit-learn pipeline, so learned transformations are fit within training folds.

## Final Phase 3 selections

| Scenario | Selected model | Training CV Macro F1 (mean ± SD) | Saved test Macro F1 | Main caution |
|---|---|---:|---:|---|
| Admission | Tuned Random Forest | 0.5837 ± 0.0145 | 0.5544 | Train-validation gap 0.2467; substantial overfitting warning |
| First semester | Tuned Logistic Regression | 0.6810 ± 0.0191 | 0.6590 | Enrolled remains difficult; Dropout recall is lower than baseline |

The holdout results are existing, one-time results, not fresh evaluations or selection criteria. Neither model is production-ready. Read [the final comparison](results/final_comparison/final_model_comparison_report.md) for the class trade-offs, validation limits, and recommendations.

## Local research interface

The React frontend and FastAPI backend are documented in [docs/frontend.md](docs/frontend.md) and [docs/api_backend.md](docs/api_backend.md). Start the API and frontend separately for local use. The interface uses the saved pipelines, does not retrain models, and must not be used for automated high-stakes student decisions.

## Project structure

The tree includes project source, notebooks, docs, data, and saved results. It omits the Git internals, local virtual environment, Python bytecode caches, and generated notebook checkpoint copies.

```text
student-academic-intelligence/
├── .agents/
├── .aws/
├── .codex/
├── .pytest_cache/
│   ├── v/
│   │   └── cache/
│   │       ├── lastfailed
│   │       └── nodeids
│   ├── .gitignore
│   ├── CACHEDIR.TAG
│   └── README.md
├── app/
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   └── model_registry.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── requests.py
│   │   └── responses.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── prediction.py
│   ├── __init__.py
│   └── main.py
├── data/
│   └── data.csv
├── docs/
│   ├── api_backend.md
│   ├── dataset_and_eda.md
│   ├── experiments_and_results.md
│   ├── limitations_and_future_work.md
│   ├── methodology.md
│   ├── model_explainability.md
│   ├── model_validation.md
│   └── project_overview.md
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_data_preprocessing.ipynb
├── results/
│   ├── analysis/
│   │   ├── admission_confusion_matrix.png
│   │   ├── admission_cv_model_comparison.png
│   │   ├── admission_cv_other_metrics.png
│   │   ├── admission_cv_score_distributions.png
│   │   ├── admission_feature_importance.csv
│   │   ├── admission_feature_importance.png
│   │   ├── admission_paired_fold_macro_f1.csv
│   │   ├── analysis_metadata.json
│   │   ├── confusion_matrices.json
│   │   ├── experimental_analysis.md
│   │   ├── feature_importance_comparison.csv
│   │   ├── first_semester_confusion_matrix.png
│   │   ├── first_semester_cv_model_comparison.png
│   │   ├── first_semester_cv_other_metrics.png
│   │   ├── first_semester_cv_score_distributions.png
│   │   ├── first_semester_feature_importance.csv
│   │   ├── first_semester_feature_importance.png
│   │   ├── first_semester_paired_fold_macro_f1.csv
│   │   ├── generalization_comparison.png
│   │   ├── generalization_metrics.csv
│   │   ├── paired_model_differences.csv
│   │   ├── per_class_performance.png
│   │   ├── repeated_cv_fold_scores.csv
│   │   ├── repeated_cv_summary.csv
│   │   └── test_per_class_metrics.csv
│   ├── explainability/
│   │   ├── admission/
│   │   │   ├── class_feature_importance.csv
│   │   │   ├── explained_training_samples.csv
│   │   │   ├── global_feature_importance.csv
│   │   │   ├── grouped_shap_values.csv
│   │   │   ├── individual_explanations.csv
│   │   │   └── transformed_onehot_importance.csv
│   │   ├── analysis/
│   │   │   └── cross_scenario_rank_comparison.csv
│   │   ├── first_semester/
│   │   │   ├── class_feature_importance.csv
│   │   │   ├── explained_training_samples.csv
│   │   │   ├── global_feature_importance.csv
│   │   │   ├── grouped_shap_values.csv
│   │   │   ├── individual_explanations.csv
│   │   │   └── transformed_onehot_importance.csv
│   │   ├── plots/
│   │   │   ├── admission_dropout_shap.png
│   │   │   ├── admission_enrolled_shap.png
│   │   │   ├── admission_global_shap.png
│   │   │   ├── admission_graduate_shap.png
│   │   │   ├── admission_individual_dropout_81.png
│   │   │   ├── admission_individual_enrolled_257.png
│   │   │   ├── admission_individual_graduate_42.png
│   │   │   ├── first_semester_dropout_shap.png
│   │   │   ├── first_semester_enrolled_shap.png
│   │   │   ├── first_semester_global_shap.png
│   │   │   ├── first_semester_graduate_shap.png
│   │   │   ├── first_semester_individual_dropout_81.png
│   │   │   ├── first_semester_individual_enrolled_324.png
│   │   │   └── first_semester_individual_graduate_58.png
│   │   ├── explainability_report.md
│   │   └── reproducibility_metadata.json
│   ├── final_comparison/
│   │   ├── audit_metadata.json
│   │   ├── class_recall_comparison.png
│   │   ├── consolidated_comparison.csv
│   │   ├── final_model_comparison_report.md
│   │   ├── generalization_gap_comparison.png
│   │   ├── model_selection_summary.json
│   │   └── performance_comparison.png
│   ├── metrics/
│   │   ├── admission_cv_results.csv
│   │   ├── experiment_results.json
│   │   ├── first_semester_cv_results.csv
│   │   └── test_metrics.csv
│   ├── models/
│   │   ├── admission_best_model.joblib
│   │   └── first_semester_best_model.joblib
│   ├── plots/
│   │   ├── admission_confusion_matrix.png
│   │   ├── admission_cv_macro_f1.png
│   │   ├── first_semester_confusion_matrix.png
│   │   └── first_semester_cv_macro_f1.png
│   ├── tuning/
│   │   ├── admission/
│   │   │   ├── grid_search/
│   │   │   │   ├── decision_tree_cv_results.csv
│   │   │   │   ├── gradient_boosting_cv_results.csv
│   │   │   │   ├── k_nearest_neighbors_cv_results.csv
│   │   │   │   ├── logistic_regression_cv_results.csv
│   │   │   │   ├── random_forest_cv_results.csv
│   │   │   │   └── support_vector_machine_cv_results.csv
│   │   │   ├── models/
│   │   │   │   ├── best_decision_tree.joblib
│   │   │   │   ├── best_gradient_boosting.joblib
│   │   │   │   ├── best_k_nearest_neighbors.joblib
│   │   │   │   ├── best_logistic_regression.joblib
│   │   │   │   ├── best_random_forest.joblib
│   │   │   │   ├── best_support_vector_machine.joblib
│   │   │   │   └── selected_model.joblib
│   │   │   ├── best_hyperparameters.json
│   │   │   ├── confusion_matrix.csv
│   │   │   ├── confusion_matrix.png
│   │   │   ├── final_test_metrics.json
│   │   │   ├── optimization_results.csv
│   │   │   ├── search_spaces.json
│   │   │   └── selection.json
│   │   ├── comparison/
│   │   │   ├── admission_cv_comparison.png
│   │   │   ├── all_optimized_models.csv
│   │   │   ├── first_semester_cv_comparison.png
│   │   │   ├── generalization_comparison.csv
│   │   │   ├── parameter_effects.csv
│   │   │   ├── phase_comparison.csv
│   │   │   ├── selected_models.json
│   │   │   └── selected_test_metrics.csv
│   │   ├── first_semester/
│   │   │   ├── grid_search/
│   │   │   │   ├── decision_tree_cv_results.csv
│   │   │   │   ├── gradient_boosting_cv_results.csv
│   │   │   │   ├── k_nearest_neighbors_cv_results.csv
│   │   │   │   ├── logistic_regression_cv_results.csv
│   │   │   │   ├── random_forest_cv_results.csv
│   │   │   │   └── support_vector_machine_cv_results.csv
│   │   │   ├── models/
│   │   │   │   ├── best_decision_tree.joblib
│   │   │   │   ├── best_gradient_boosting.joblib
│   │   │   │   ├── best_k_nearest_neighbors.joblib
│   │   │   │   ├── best_logistic_regression.joblib
│   │   │   │   ├── best_random_forest.joblib
│   │   │   │   ├── best_support_vector_machine.joblib
│   │   │   │   └── selected_model.joblib
│   │   │   ├── best_hyperparameters.json
│   │   │   ├── confusion_matrix.csv
│   │   │   ├── confusion_matrix.png
│   │   │   ├── final_test_metrics.json
│   │   │   ├── optimization_results.csv
│   │   │   ├── search_spaces.json
│   │   │   └── selection.json
│   │   └── hyperparameter_optimization_report.md
│   └── validation/
│       ├── analysis/
│       │   └── validation_setup_audit.json
│       ├── metrics/
│       │   ├── admission_learning_curve.csv
│       │   ├── confidence_reliability_bins.csv
│       │   ├── confidence_summary.csv
│       │   ├── existing_test_confusion_matrices.json
│       │   ├── first_semester_learning_curve.csv
│       │   ├── learning_curve_summary.csv
│       │   ├── phase3_selected_fold_scores.csv
│       │   ├── repeated_cv_fold_scores.csv
│       │   ├── repeated_cv_oof_predictions.csv
│       │   ├── repeated_cv_summary.csv
│       │   └── test_per_class_metrics.csv
│       ├── plots/
│       │   ├── admission_confidence_distribution.png
│       │   ├── admission_confidence_reliability.png
│       │   ├── admission_confusion_matrix.png
│       │   ├── admission_learning_curve.png
│       │   ├── first_semester_confidence_distribution.png
│       │   ├── first_semester_confidence_reliability.png
│       │   ├── first_semester_confusion_matrix.png
│       │   ├── first_semester_learning_curve.png
│       │   ├── per_class_performance.png
│       │   ├── repeated_cv_score_distributions.png
│       │   └── training_vs_cv_performance.png
│       └── model_validation_report.md
├── src/
│   └── student_performance/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── diagnostics.py
│       ├── evaluation.py
│       ├── explainability.py
│       ├── models.py
│       ├── preprocessing.py
│       ├── train.py
│       ├── tuning.py
│       ├── validation.py
│       └── visualization.py
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── README.md
├── requirements-project.txt
└── requirements.txt
```text
student-academic-intelligence/
├── .agents/
├── .aws/
├── .codex/
├── data/
│   └── data.csv
├── docs/
│   ├── dataset_and_eda.md
│   ├── experiments_and_results.md
│   ├── limitations_and_future_work.md
│   ├── methodology.md
│   ├── model_explainability.md
│   ├── model_validation.md
│   └── project_overview.md
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   └── 02_data_preprocessing.ipynb
├── results/
│   ├── analysis/
│   │   ├── admission_confusion_matrix.png
│   │   ├── admission_cv_model_comparison.png
│   │   ├── admission_cv_other_metrics.png
│   │   ├── admission_cv_score_distributions.png
│   │   ├── admission_feature_importance.csv
│   │   ├── admission_feature_importance.png
│   │   ├── admission_paired_fold_macro_f1.csv
│   │   ├── analysis_metadata.json
│   │   ├── confusion_matrices.json
│   │   ├── experimental_analysis.md
│   │   ├── feature_importance_comparison.csv
│   │   ├── first_semester_confusion_matrix.png
│   │   ├── first_semester_cv_model_comparison.png
│   │   ├── first_semester_cv_other_metrics.png
│   │   ├── first_semester_cv_score_distributions.png
│   │   ├── first_semester_feature_importance.csv
│   │   ├── first_semester_feature_importance.png
│   │   ├── first_semester_paired_fold_macro_f1.csv
│   │   ├── generalization_comparison.png
│   │   ├── generalization_metrics.csv
│   │   ├── paired_model_differences.csv
│   │   ├── per_class_performance.png
│   │   ├── repeated_cv_fold_scores.csv
│   │   ├── repeated_cv_summary.csv
│   │   └── test_per_class_metrics.csv
│   ├── explainability/
│   │   ├── admission/
│   │   │   ├── class_feature_importance.csv
│   │   │   ├── explained_training_samples.csv
│   │   │   ├── global_feature_importance.csv
│   │   │   ├── grouped_shap_values.csv
│   │   │   ├── individual_explanations.csv
│   │   │   └── transformed_onehot_importance.csv
│   │   ├── analysis/
│   │   │   └── cross_scenario_rank_comparison.csv
│   │   ├── first_semester/
│   │   │   ├── class_feature_importance.csv
│   │   │   ├── explained_training_samples.csv
│   │   │   ├── global_feature_importance.csv
│   │   │   ├── grouped_shap_values.csv
│   │   │   ├── individual_explanations.csv
│   │   │   └── transformed_onehot_importance.csv
│   │   ├── plots/
│   │   │   ├── admission_dropout_shap.png
│   │   │   ├── admission_enrolled_shap.png
│   │   │   ├── admission_global_shap.png
│   │   │   ├── admission_graduate_shap.png
│   │   │   ├── admission_individual_dropout_81.png
│   │   │   ├── admission_individual_enrolled_257.png
│   │   │   ├── admission_individual_graduate_42.png
│   │   │   ├── first_semester_dropout_shap.png
│   │   │   ├── first_semester_enrolled_shap.png
│   │   │   ├── first_semester_global_shap.png
│   │   │   ├── first_semester_graduate_shap.png
│   │   │   ├── first_semester_individual_dropout_81.png
│   │   │   ├── first_semester_individual_enrolled_324.png
│   │   │   └── first_semester_individual_graduate_58.png
│   │   ├── explainability_report.md
│   │   └── reproducibility_metadata.json
│   ├── final_comparison/
│   │   ├── audit_metadata.json
│   │   ├── class_recall_comparison.png
│   │   ├── consolidated_comparison.csv
│   │   ├── final_model_comparison_report.md
│   │   ├── generalization_gap_comparison.png
│   │   ├── model_selection_summary.json
│   │   └── performance_comparison.png
│   ├── metrics/
│   │   ├── admission_cv_results.csv
│   │   ├── experiment_results.json
│   │   ├── first_semester_cv_results.csv
│   │   └── test_metrics.csv
│   ├── models/
│   │   ├── admission_best_model.joblib
│   │   └── first_semester_best_model.joblib
│   ├── plots/
│   │   ├── admission_confusion_matrix.png
│   │   ├── admission_cv_macro_f1.png
│   │   ├── first_semester_confusion_matrix.png
│   │   └── first_semester_cv_macro_f1.png
│   ├── tuning/
│   │   ├── admission/
│   │   │   ├── grid_search/
│   │   │   │   ├── decision_tree_cv_results.csv
│   │   │   │   ├── gradient_boosting_cv_results.csv
│   │   │   │   ├── k_nearest_neighbors_cv_results.csv
│   │   │   │   ├── logistic_regression_cv_results.csv
│   │   │   │   ├── random_forest_cv_results.csv
│   │   │   │   └── support_vector_machine_cv_results.csv
│   │   │   ├── models/
│   │   │   │   ├── best_decision_tree.joblib
│   │   │   │   ├── best_gradient_boosting.joblib
│   │   │   │   ├── best_k_nearest_neighbors.joblib
│   │   │   │   ├── best_logistic_regression.joblib
│   │   │   │   ├── best_random_forest.joblib
│   │   │   │   ├── best_support_vector_machine.joblib
│   │   │   │   └── selected_model.joblib
│   │   │   ├── best_hyperparameters.json
│   │   │   ├── confusion_matrix.csv
│   │   │   ├── confusion_matrix.png
│   │   │   ├── final_test_metrics.json
│   │   │   ├── optimization_results.csv
│   │   │   ├── search_spaces.json
│   │   │   └── selection.json
│   │   ├── comparison/
│   │   │   ├── admission_cv_comparison.png
│   │   │   ├── all_optimized_models.csv
│   │   │   ├── first_semester_cv_comparison.png
│   │   │   ├── generalization_comparison.csv
│   │   │   ├── parameter_effects.csv
│   │   │   ├── phase_comparison.csv
│   │   │   ├── selected_models.json
│   │   │   └── selected_test_metrics.csv
│   │   ├── first_semester/
│   │   │   ├── grid_search/
│   │   │   │   ├── decision_tree_cv_results.csv
│   │   │   │   ├── gradient_boosting_cv_results.csv
│   │   │   │   ├── k_nearest_neighbors_cv_results.csv
│   │   │   │   ├── logistic_regression_cv_results.csv
│   │   │   │   ├── random_forest_cv_results.csv
│   │   │   │   └── support_vector_machine_cv_results.csv
│   │   │   ├── models/
│   │   │   │   ├── best_decision_tree.joblib
│   │   │   │   ├── best_gradient_boosting.joblib
│   │   │   │   ├── best_k_nearest_neighbors.joblib
│   │   │   │   ├── best_logistic_regression.joblib
│   │   │   │   ├── best_random_forest.joblib
│   │   │   │   ├── best_support_vector_machine.joblib
│   │   │   │   └── selected_model.joblib
│   │   │   ├── best_hyperparameters.json
│   │   │   ├── confusion_matrix.csv
│   │   │   ├── confusion_matrix.png
│   │   │   ├── final_test_metrics.json
│   │   │   ├── optimization_results.csv
│   │   │   ├── search_spaces.json
│   │   │   └── selection.json
│   │   └── hyperparameter_optimization_report.md
│   └── validation/
│       ├── analysis/
│       │   └── validation_setup_audit.json
│       ├── metrics/
│       │   ├── admission_learning_curve.csv
│       │   ├── confidence_reliability_bins.csv
│       │   ├── confidence_summary.csv
│       │   ├── existing_test_confusion_matrices.json
│       │   ├── first_semester_learning_curve.csv
│       │   ├── learning_curve_summary.csv
│       │   ├── phase3_selected_fold_scores.csv
│       │   ├── repeated_cv_fold_scores.csv
│       │   ├── repeated_cv_oof_predictions.csv
│       │   ├── repeated_cv_summary.csv
│       │   └── test_per_class_metrics.csv
│       ├── plots/
│       │   ├── admission_confidence_distribution.png
│       │   ├── admission_confidence_reliability.png
│       │   ├── admission_confusion_matrix.png
│       │   ├── admission_learning_curve.png
│       │   ├── first_semester_confidence_distribution.png
│       │   ├── first_semester_confidence_reliability.png
│       │   ├── first_semester_confusion_matrix.png
│       │   ├── first_semester_learning_curve.png
│       │   ├── per_class_performance.png
│       │   ├── repeated_cv_score_distributions.png
│       │   └── training_vs_cv_performance.png
│       └── model_validation_report.md
├── src/
│   └── student_performance/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── diagnostics.py
│       ├── evaluation.py
│       ├── explainability.py
│       ├── models.py
│       ├── preprocessing.py
│       ├── train.py
│       ├── tuning.py
│       ├── validation.py
│       └── visualization.py
├── README.md
├── requirements-project.txt
└── requirements.txt
```
```

The two notebooks are preserved. `01_exploratory_data_analysis.ipynb` contains the completed EDA; `02_data_preprocessing.ipynb` records the feature and preprocessing workflow. Phase reports and CSV/JSON artifacts under `results/` are the authoritative record of experiments.

## Environment and reproducibility

The saved pipelines were produced in an environment with scikit-learn 1.10.0 and SHAP 0.54.1. `requirements.txt` is a full environment snapshot but does not currently include SHAP. `requirements-project.txt` is the shorter project dependency list and pins SHAP; because it uses version ranges for core packages, it may resolve to a newer environment and is not a byte-for-byte lockfile. For loading serialized scikit-learn models, use the same package versions as the producing environment when possible.

Create and activate an environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-project.txt
```

For the recorded full environment, use `python -m pip install -r requirements.txt` instead. Then check imports without changing artifacts:

```bash
PYTHONPATH=src python -c "from student_performance.data import load_data; d=load_data(); print(d.shape)"
```

The baseline training entry point is:

```bash
PYTHONPATH=src python -m student_performance.train
```

**Caution:** training writes to `results/metrics/`, `results/plots/`, and `results/models/`. Tuning, validation, diagnostics, and explainability modules also write to their corresponding results directories. Do not rerun those workflows in this completed project state unless you intentionally want to regenerate/replace those phase outputs. No training or tuning is required to read the documentation or saved results. Module commands are documented in [methodology](docs/methodology.md).

## Documentation map

- [Project overview](docs/project_overview.md)
- [Dataset and EDA](docs/dataset_and_eda.md)
- [Methodology](docs/methodology.md)
- [Experiments and results](docs/experiments_and_results.md)
- [Model validation](docs/model_validation.md)
- [Model explainability](docs/model_explainability.md)
- [Limitations and future work](docs/limitations_and_future_work.md)
- [FastAPI backend and endpoints](docs/api_backend.md)

# Student Academic Intelligence

Research prototype for student outcome prediction and advisor workflow exploration. The saved admission Random Forest and first-semester Logistic Regression are research candidates, not validated decision systems. Predictions must not drive automated high-stakes actions.

## Local application

Install dependencies using the repository instructions in `docs/api_backend.md`. To start the API, configure a one-time bootstrap secret and run:

```bash
export BOOTSTRAP_ADMIN_TOKEN="use-a-long-random-local-secret"
export CORS_ALLOWED_ORIGINS="http://127.0.0.1:5173,http://localhost:5173"
PYTHONPATH=src .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

The application database is PostgreSQL. See [the database setup guide](docs/database_setup.md) for installation, credentials, schema migrations, and preserving records from the legacy SQLite database. Open <http://127.0.0.1:8000/docs> and call `POST /api/v1/auth/bootstrap` once using the configured token to create the first administrator. Sign in at <http://127.0.0.1:5173>. The administrator can then create advisor accounts under Settings.

The workspace currently supports student references and academic profiles, saved model assessments, advisor notes, cohorts, admin aggregate analytics, CSV batch prediction, and assessment CSV export. Batch results are not automatically saved as student assessments. Use only synthetic or institution-approved data.

## Tests

```bash
TEST_DATABASE_URL="postgresql+psycopg://student_ai:password@localhost:5432/student_academic_intelligence_test" \
ALEMBIC_TEST_DATABASE_URL="postgresql+psycopg://student_ai:password@localhost:5432/student_academic_intelligence_migrations_test" \
PYTHONPATH=src .venv/bin/pytest -q
cd frontend && npm run lint && npm test && npm run build
```

The project has not been approved for public deployment or production student decision use. See [API and workspace documentation](docs/api_backend.md) and [limitations](docs/limitations_and_future_work.md).
