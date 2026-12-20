# Dataset and Exploratory Analysis

## Dataset

The project uses the local `data/data.csv` copy of UCI Machine Learning Repository dataset 697, *Predict Students' Dropout and Academic Success*. The CSV is semicolon-delimited. It contains 4,424 records, 36 candidate input fields, and the `Target` outcome, for 37 columns total. The target classes and observed counts are:

| Outcome | Records | Share |
|---|---:|---:|
| Graduate | 2,209 | 49.93% |
| Dropout | 1,421 | 32.12% |
| Enrolled | 794 | 17.95% |

These are the counts in the local dataset. The repository preserves the original CSV. `src/student_performance/data.py` reads it with `sep=";"`, trims surrounding whitespace from column names, checks required feature columns, and rejects missing target labels.

## Completed EDA

The retained notebook is `notebooks/01_exploratory_data_analysis.ipynb`. It inspects types and descriptive summaries, missing values, duplicate rows, unique values, target distribution, numerical correlations, and first- and second-semester academic measures by target. It also examines zero first-semester grades and related evaluation/approval counts.

The notebook's saved conclusions state that the data have no missing values or duplicate records; the target is moderately imbalanced; and first-semester performance measures differ across outcome groups. Zero first-semester grades are associated with unsuccessful outcomes but are not exclusive indicators of Dropout. These are descriptive associations from the notebook, not causal results. This documentation does not repeat or extend EDA.

The second notebook, `notebooks/02_data_preprocessing.ipynb`, is preserved and documents feature selection, categorical/numerical identification, split alignment, and pipeline preprocessing. The maintained Python workflow independently validates the feature definitions in `config.py`.

## Prediction-time feature boundaries

The Admission scenario uses these 24 fields:

`Marital status`; `Application mode`; `Application order`; `Course`; `Daytime/evening attendance`; `Previous qualification`; `Previous qualification (grade)`; `Nacionality`; `Mother's qualification`; `Father's qualification`; `Mother's occupation`; `Father's occupation`; `Admission grade`; `Displaced`; `Educational special needs`; `Debtor`; `Tuition fees up to date`; `Gender`; `Scholarship holder`; `Age at enrollment`; `International`; `Unemployment rate`; `Inflation rate`; `GDP`.

The First-Semester scenario adds exactly six fields:

`Curricular units 1st sem (credited)`; `Curricular units 1st sem (enrolled)`; `Curricular units 1st sem (evaluations)`; `Curricular units 1st sem (approved)`; `Curricular units 1st sem (grade)`; `Curricular units 1st sem (without evaluations)`.

All six `Curricular units 2nd sem (...)` fields are explicitly excluded from both scenarios. `config.validate_feature_definitions()` checks the counts, expected source columns, and temporal boundary. The second-semester fields are present in the source dataset and in the EDA notebook, but are not model inputs.

## Data interpretation cautions

The observations come from one dataset and institutional context. Class imbalance is present, especially for Enrolled. A feature's relationship with Target can reflect timing, institutional practices, and correlated socioeconomic or academic factors. Descriptive plots and later model explanations do not show that intervening on a feature changes the outcome.

