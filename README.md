# Student Academic Performance Prediction and Early Intervention System

This undergraduate project compares six multiclass classifiers for two prediction
times using the UCI Student Academic Success dataset. The original dataset and
the completed EDA notebook are retained unchanged.

## Experiments

- **Admission**: 24 explicitly defined admission-time features.
- **First semester**: those 24 features plus six first-semester features.
- Both use the same stratified 80/20 split (`random_state=42`). All six
  second-semester fields are excluded.
- Categorical columns are one-hot encoded; numeric columns are median-imputed
  and standardized. Each transformation is inside the model pipeline, so it is
  refitted within every cross-validation fold.
- Six classifiers are compared with stratified five-fold CV on the training
  split. Mean macro F1 is the model-selection metric. The test split is used
  only once for final evaluation of the selected model in each experiment.

## Run

From the repository root, install `requirements-project.txt`, then run:

```bash
python -m pip install -r requirements-project.txt
PYTHONPATH=src python -m student_performance.train
```

The source is organized under `src/student_performance/`: configuration and
feature validation, data/split handling, preprocessing, classifiers and CV,
evaluation, plots, and the workflow entry point.

## Outputs

`results/metrics/` contains per-model CV scores, selected-model test metrics,
and the full classification reports. `results/plots/` contains CV comparison
and test confusion-matrix plots. `results/models/` contains the fitted best
pipeline for each experiment. The JSON summary records the actual train/test
indices, feature lists, selected models, and metrics for reproducibility.

Metrics are experimental estimates on this dataset and are not evidence of a
deployed intervention system's effectiveness.
