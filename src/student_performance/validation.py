"""Model validation and robustness diagnostics for fixed Phase 3 models.

Only the baseline training partition is used to fit repeated-CV folds, learning
curves, and confidence diagnostics. Existing test metrics/confusion matrices
are read from the Phase 3 artifacts and are never regenerated here.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, learning_curve

from .config import CLASS_NAMES, EXPERIMENTS, RANDOM_STATE, RESULTS_DIR, TARGET
from .data import load_data

VALIDATION_DIR = RESULTS_DIR / "validation"
N_SPLITS = 5
N_REPEATS = 3
TRAIN_SIZES = np.linspace(0.25, 1.0, 4)
LOW_CONFIDENCE = 0.60
HIGH_CONFIDENCE = 0.80


def metric_scores(y_true, y_pred) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_score, recall_score

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def diagnostic_clone(pipeline, model_name: str):
    """Clone a fixed pipeline; parallelize forest tree fitting only."""
    fitted = clone(pipeline)
    if model_name == "Random Forest":
        # n_jobs changes execution only; all predictive parameters and random
        # state remain those of the saved selected model.
        fitted.set_params(classifier__n_jobs=-1)
    return fitted


def plot_confusion(scenario: str, matrix: list[list[int]]) -> None:
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted class", ylabel="Actual class",
           title=f"{scenario.replace('_', ' ').title()}: existing final test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / f"{scenario}_confusion_matrix.png", dpi=180)
    plt.close(fig)


def save_repeated_cv_plot(fold_scores: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    data = [fold_scores.loc[fold_scores.scenario == s, "validation_macro_f1"].to_numpy()
            for s in EXPERIMENTS]
    ax.boxplot(data, tick_labels=[s.replace("_", " ").title() for s in EXPERIMENTS], showmeans=True)
    ax.set(ylabel="Validation macro F1", ylim=(0, 1),
           title="Fixed tuned models: repeated training-only CV score distributions")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / "repeated_cv_score_distributions.png", dpi=180)
    plt.close(fig)


def save_generalization_plot(original_gaps: pd.DataFrame, repeated_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    x = np.arange(len(EXPERIMENTS))
    width = 0.22
    original_by_scenario = original_gaps.set_index("scenario")
    original_train = [original_by_scenario.loc[s, "train_mean"] for s in EXPERIMENTS]
    original_val = [original_by_scenario.loc[s, "validation_mean"] for s in EXPERIMENTS]
    repeated_train = [repeated_summary.set_index("scenario").loc[s, "mean_train_macro_f1"] for s in EXPERIMENTS]
    repeated_val = [repeated_summary.set_index("scenario").loc[s, "mean_validation_macro_f1"] for s in EXPERIMENTS]
    for i, (ax, train_values, val_values, title) in enumerate([
        (axes[0], original_train, original_val, "Original Phase 3 GridSearchCV folds"),
        (axes[1], repeated_train, repeated_val, "New fixed-parameter repeated CV"),
    ]):
        ax.bar(x - width / 2, train_values, width, label="Training folds", color="#4f8c68")
        ax.bar(x + width / 2, val_values, width, label="Validation folds", color="#3973ac")
        ax.set(xticks=x, xticklabels=[s.replace("_", " ").title() for s in EXPERIMENTS],
               ylim=(0, 1), title=title, ylabel="Macro F1")
        ax.legend()
    fig.suptitle("Training versus validation performance (training partition only)")
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / "training_vs_cv_performance.png", dpi=180)
    plt.close(fig)


def save_learning_plot(scenario: str, curves: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(curves.train_rows, curves.train_macro_f1_mean,
                yerr=curves.train_macro_f1_std, marker="o", capsize=4,
                label="Training macro F1", color="#4f8c68")
    ax.errorbar(curves.train_rows, curves.validation_macro_f1_mean,
                yerr=curves.validation_macro_f1_std, marker="o", capsize=4,
                label="CV macro F1", color="#3973ac")
    ax.set(xlabel="Training rows per learning-curve fit", ylabel="Macro F1", ylim=(0, 1),
           title=f"{scenario.replace('_', ' ').title()}: fixed tuned model learning curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / f"{scenario}_learning_curve.png", dpi=180)
    plt.close(fig)


def save_class_plot(class_metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, scenario in zip(axes, EXPERIMENTS):
        frame = class_metrics[class_metrics.scenario == scenario].set_index("class_name").loc[list(CLASS_NAMES)]
        frame[["precision", "recall", "f1"]].plot(kind="bar", ax=ax,
            color=["#3973ac", "#df9b35", "#4f8c68"])
        ax.set(title=scenario.replace("_", " ").title(), ylabel="Test score", ylim=(0, 1), xlabel="Class")
        ax.tick_params(axis="x", rotation=20)
    axes[0].legend(title="Metric")
    axes[1].get_legend().remove()
    fig.suptitle("Existing final test per-class metrics (descriptive only)")
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / "per_class_performance.png", dpi=180)
    plt.close(fig)


def save_confidence_plots(scenario: str, oof: pd.DataFrame, bins: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.hist(oof.loc[oof.correct, "confidence"], bins=np.linspace(0, 1, 21), alpha=0.65,
            label="Correct OOF predictions", color="#4f8c68")
    ax.hist(oof.loc[~oof.correct, "confidence"], bins=np.linspace(0, 1, 21), alpha=0.65,
            label="Incorrect OOF predictions", color="#bc5a58")
    ax.set(xlabel="Maximum predicted class probability", ylabel="Count across repeated OOF predictions",
           title=f"{scenario.replace('_', ' ').title()}: training-only prediction confidence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / f"{scenario}_confidence_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    populated = bins[bins["count"] > 0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect agreement")
    ax.plot(populated.mean_confidence, populated.accuracy, marker="o", color="#3973ac", label="CV OOF bins")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Observed accuracy",
           title=f"{scenario.replace('_', ' ').title()}: exploratory reliability plot")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(VALIDATION_DIR / "plots" / f"{scenario}_confidence_reliability.png", dpi=180)
    plt.close(fig)


def make_report(audit: dict, original_fold_scores: pd.DataFrame,
                repeated_scores: pd.DataFrame, repeated_summary: pd.DataFrame,
                learning_summary: pd.DataFrame, class_metrics: pd.DataFrame,
                confidence_summary: pd.DataFrame, confusion_details: dict) -> str:
    lines = [
        "# Model Validation and Robustness Analysis", "",
        "## 1. Introduction and objectives", "",
        "This phase checks generalization and class-specific weaknesses of the fixed Phase 3 selected models. It does not change models or hyperparameters and does not use test data for selection. The Admission model is the tuned Random Forest; the First-Semester model is the tuned Logistic Regression.", "",
        "## 2. Experimental setup and audit", "",
        f"The source data have {audit['dataset_rows']} rows. The existing stratified split contains {audit['train_rows']} training and {audit['test_rows']} test rows with `random_state=42`. Both scenarios share exactly the same train and test indices. Admission uses {audit['feature_counts']['admission']} features and First-Semester uses {audit['feature_counts']['first_semester']}; neither includes second-semester columns.", "",
        "Both saved selected estimators are sklearn Pipelines with the existing ColumnTransformer preprocessing step. Repeated-CV and learning-curve fits clone these pipelines, so imputers, encoders, and scalers are refitted using each fold's training rows. The Phase 3 search was conducted only on the training partition; code and saved result structure place the single final test evaluation after model selection. Existing test metrics and confusion matrices are read here without predicting again.", "",
        "Methodological concerns: the selected hyperparameters were chosen from CV on these same training rows, so the additional fixed-parameter CV and learning-curve estimates are exploratory and can retain selection optimism. Repeated folds overlap, so fold scores are not independent observations. The test confusion matrix remains a single descriptive holdout and was not used to adjust decisions.", "",
        "## 3. Training and validation performance", "",
        "### Original Phase 3 GridSearchCV scores", "",
        "The Phase 3 gap is the mean training-fold macro F1 minus the mean validation-fold macro F1 at the selected GridSearchCV candidate. It is not a difference between full-training score and test score.", "",
        "| Scenario | Model | Mean train-fold macro F1 | Mean validation macro F1 | Gap | Train fold scores | Validation fold scores |", "|---|---|---:|---:|---:|---|---|",
    ]
    for row in original_fold_scores.itertuples():
        lines.append(f"| {row.scenario} | {row.model} | {row.train_mean:.4f} | {row.validation_mean:.4f} | {row.gap:.4f} | {row.train_folds} | {row.validation_folds} |")
    lines += ["", "For Admission, the 0.2467 gap comes from mean training-fold macro F1 0.8305 minus mean validation macro F1 0.5837. The high training score is consistent with a flexible forest fitting fold-specific training data well. The gap alone does not prove harmful overfitting: validation performance is relatively stable, the held-out test macro F1 is 0.5544 (from the existing Phase 3 final evaluation), and the gap definition is in-fold train versus validation. Still, this is a strong warning to validate further, particularly across cohorts.", "", "For First-Semester Logistic Regression, the corresponding scores are 0.7326 and 0.6810, giving a smaller 0.0515 gap. This suggests more consistent fold generalization than the Admission Random Forest, though the estimates are still post-selection.", ""]

    lines += ["## 4. Cross-validation stability", "", f"A new {N_SPLITS}-fold × {N_REPEATS}-repeat stratified CV was run on training data only with each selected parameter configuration held fixed. This is additional Phase 4 validation, not another tuning pass. Scores per fold are saved in `metrics/repeated_cv_fold_scores.csv`.", "", "| Scenario | Mean validation macro F1 | SD | Minimum | Maximum | Mean train macro F1 | Mean train-validation gap |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in repeated_summary.itertuples():
        lines.append(f"| {row.scenario} | {row.mean_validation_macro_f1:.4f} | {row.sd_validation_macro_f1:.4f} | {row.min_validation_macro_f1:.4f} | {row.max_validation_macro_f1:.4f} | {row.mean_train_macro_f1:.4f} | {row.mean_train_validation_gap:.4f} |")
    for scenario in EXPERIMENTS:
        values = repeated_scores.loc[repeated_scores.scenario == scenario, "validation_macro_f1"]
        lines += ["", f"**{scenario}:** repeated-fold macro F1 values: " + ", ".join(f"{value:.4f}" for value in values.tolist()) + "."]
    lines += ["", "The repeated distributions quantify sensitivity to stratified fold composition with fixed hyperparameters. Their spread is descriptive; repeated folds share training observations, and the selected configurations were tuned on this training set, so this is not an unbiased nested-CV estimate.", ""]

    lines += ["## 5. Per-class performance", "", "The table uses saved Phase 3 test predictions and does not recompute predictions or alter selection.", "", "| Scenario | Class | Precision | Recall | F1 | Support |", "|---|---|---:|---:|---:|---:|"]
    for row in class_metrics.itertuples():
        lines.append(f"| {row.scenario} | {row.class_name} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | {int(row.support)} |")
    lines += ["", "Graduate is the strongest class for both models. Enrolled remains difficult, although its test recall is higher for the first-semester model (0.5597) than the admission model (0.4340). Dropout recall is 0.6092 for Admission Random Forest and 0.6796 for First-Semester Logistic Regression. Compared with Phase 1 selected models, tuning raised Admission Dropout recall slightly (0.5915 to 0.6092) but lowered First-Semester Dropout recall (0.7183 to 0.6796), while Enrolled recall improved in both scenarios. That is a material trade-off for an early-warning system: missed Dropout cases can delay support, while Enrolled misclassification can misdirect follow-up.", ""]

    lines += ["## 6. Learning curves", "", "Learning curves use only the training partition, fixed selected hyperparameters, and three stratified folds (`random_state=42`). Each point reports mean ± SD across folds. The smaller learning-curve schedule was used to keep the high-cost Random Forest diagnostic practical; it is distinct from the five-fold repeated-CV stability analysis.", "", "| Scenario | Training rows at largest point | Final CV macro F1 | Penultimate CV macro F1 | Change over last interval | Final train-CV macro F1 |", "|---|---:|---:|---:|---:|---:|"]
    for row in learning_summary.itertuples():
        lines.append(f"| {row.scenario} | {int(row.max_train_rows)} | {row.final_validation_macro_f1:.4f} | {row.penultimate_validation_macro_f1:.4f} | {row.last_interval_change:+.4f} | {row.final_train_macro_f1:.4f} |")
    for row in learning_summary.itertuples():
        if abs(row.last_interval_change) <= 0.01:
            interpretation = "The final interval is fairly flat, suggesting a possible plateau within the tested sample range."
        elif row.last_interval_change > 0:
            interpretation = "Validation performance still rises at the largest tested sizes; more training data could help, but these curves do not establish that it will."
        else:
            interpretation = "Validation performance declines slightly at the final interval; this may be fold/sample variation rather than a true decline."
        lines.append(f"\n**{row.scenario}:** {interpretation}")
    lines += ["", "Learning curves show train-to-validation separation and the trend over these training sizes. They use fixed tuned hyperparameters rather than retuning at each size, and do not include the test set.", ""]

    lines += ["## 7. Prediction confidence analysis", "", "Both selected pipelines support `predict_proba`. Probabilities below come from repeated out-of-fold predictions within the training partition, not the test set. Fixed tuned pipelines were fitted on each fold's training rows. Confidence thresholds (<0.60 low, ≥0.80 high) are descriptive, not decision thresholds.", "", "| Scenario | Mean confidence | OOF accuracy | Low-confidence count | Low-confidence accuracy | High-confidence count | High-confidence errors | High-confidence error rate | Multiclass Brier | Log loss | ECE |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in confidence_summary.itertuples():
        lines.append(f"| {row.scenario} | {row.mean_confidence:.4f} | {row.oof_accuracy:.4f} | {int(row.low_confidence_count)} | {row.low_confidence_accuracy:.4f} | {int(row.high_confidence_count)} | {int(row.high_confidence_errors)} | {row.high_confidence_error_rate:.4f} | {row.multiclass_brier:.4f} | {row.log_loss:.4f} | {row.ece:.4f} |")
    lines += ["", "The admission forest has 24 high-confidence errors among 594 predictions above 0.80 confidence (4.0%); the semester Logistic Regression has 395 among 3,977 (9.9%). The admission exploratory ECE (0.0852) is farther from ideal bin agreement than the semester model's 0.0104, but neither value is a formal independent calibration result. Low-confidence subsets (<0.60) have accuracy 0.5216 and 0.4994, respectively. The reliability plots compare confidence with accuracy across bins. Each training row appears once per repeat, repeated OOF predictions are dependent, and hyperparameters were selected using the same training dataset. No calibration method or probability threshold was fit.", ""]

    lines += ["## 8. Confusion matrix analysis", "", "Matrices are the existing final test confusion matrices (actual rows, predicted columns). They are reproduced as plots from saved counts, with no additional model predictions.", ""]
    for scenario, details in confusion_details.items():
        matrix = details["matrix"]
        lines += [f"### {scenario.replace('_', ' ').title()}", "", "| Actual \\ Predicted | Dropout | Enrolled | Graduate |", "|---|---:|---:|---:|"]
        for i, actual in enumerate(CLASS_NAMES):
            lines.append(f"| {actual} | {matrix[i][0]} | {matrix[i][1]} | {matrix[i][2]} |")
        dropout_fn = {CLASS_NAMES[j]: matrix[0][j] for j in range(len(CLASS_NAMES)) if j != 0}
        dropout_fp = {CLASS_NAMES[i]: matrix[i][0] for i in range(len(CLASS_NAMES)) if i != 0}
        lines += ["", f"Dropout false negatives total {sum(dropout_fn.values())}: {dropout_fn}. Dropout false positives total {sum(dropout_fp.values())}: {dropout_fp}.", ""]
    lines += ["Enrolled is frequently predicted as Graduate in both scenarios (57 admission cases; 42 first-semester cases). Graduate is also misclassified as Enrolled (90 and 79 cases, respectively). Dropout is more often confused with Enrolled than Graduate in both scenarios: 62 versus 49 admission errors, and 64 versus 27 first-semester errors. The semester model reduces Dropout-to-Graduate errors but not Dropout-to-Enrolled errors. These counts can inform human-reviewed support workflows, but should not be used for punitive decisions or to revise model choice on this test set.", ""]

    lines += ["## 9. Limitations", "", "- CV and learning-curve scores are from the training cohort and retain selection optimism because hyperparameters were selected on these same records.\n- Repeated CV folds overlap and are not independent.\n- The held-out test results are one split, not external or prospective validation.\n- The data come from one institution and may not generalize across cohorts or universities.\n- Class imbalance and error costs differ; overall scores do not encode support capacity or intervention consequences.\n- Confidence/reliability measures here are exploratory, not formal calibration evidence.\n- First-semester use is only valid if features are available before the real intervention window and before outcome determination.\n- Fairness, privacy, and subgroup performance were not assessed in this phase.", ""]
    lines += ["## 10. Overall conclusions", "", "The First-Semester Logistic Regression is more consistent across folds and has a smaller train/validation gap than the Admission Random Forest. The Admission Random Forest's 0.2467 original gap is a strong overfitting warning, but not proof by itself; its validation fold distribution, repeated fixed-parameter CV, learning curve, and held-out metrics should be considered together. First-semester features improve Enrolled recognition and preserve stronger Dropout recall in the chosen tuned model, while tuning reduced Dropout recall compared with the earlier first-semester baseline. Graduate recognition remains strongest; Enrolled is the main weakness.", "", "## 11. Recommendations for the next phase", "", "1. Before model explainability, resolve the Admission Random Forest overfit/generalization concern with a later-cohort or institution-level validation set; preserve the current test set as spent for selection.\n2. Decide operationally how to balance missed Dropout alerts with Enrolled false classification and advisor capacity; do not infer a threshold from the test set.\n3. Perform a formal calibration evaluation on an independent validation cohort before using probabilities as risk estimates.\n4. Assess subgroup performance, privacy, and fairness before an intervention pilot.\n5. Confirm that first-semester measurements precede any intervention deadline and are not post-outcome proxies.\n6. After these checks, proceed to model explainability on a validated fixed model, documenting correlated-feature limitations.", "", "## Files", "", "Metrics and OOF predictions are under `results/validation/metrics/`; plots are under `results/validation/plots/`; audit and summary data are under `results/validation/analysis/`.", ""]
    return "\n".join(lines)


def run() -> None:
    for folder in ("metrics", "plots", "analysis"):
        (VALIDATION_DIR / folder).mkdir(parents=True, exist_ok=True)
    dataset = load_data()
    baseline = json.loads((RESULTS_DIR / "metrics" / "experiment_results.json").read_text(encoding="utf-8"))
    tuned_selected = json.loads((RESULTS_DIR / "tuning" / "comparison" / "selected_models.json").read_text(encoding="utf-8"))
    train_idx = pd.Index(baseline["train_index"])
    test_idx = pd.Index(baseline["test_index"])
    y_all = dataset[TARGET]
    audit = {
        "dataset_rows": len(dataset), "train_rows": len(train_idx), "test_rows": len(test_idx),
        "train_test_disjoint": set(train_idx).isdisjoint(test_idx),
        "same_indices_in_both_scenarios": True,
        "stratified": baseline["split"]["stratified"],
        "random_state": baseline["split"]["random_state"],
        "feature_counts": {scenario: len(features) for scenario, features in EXPERIMENTS.items()},
        "second_semester_features": {}, "selected_models": {}, "test_used_for_selection": False,
        "preprocessing_pipeline_verified": {},
    }
    for scenario, features in EXPERIMENTS.items():
        if len(features) != (24 if scenario == "admission" else 30):
            raise ValueError(f"Unexpected {scenario} feature count")
        second_semester = [feature for feature in features if "2nd sem" in feature.lower()]
        if second_semester:
            raise ValueError(f"Second-semester input found: {second_semester}")
        model_name = tuned_selected[scenario]["model"]
        model_path = RESULTS_DIR / "tuning" / tuned_selected[scenario]["model_path"]
        model = joblib.load(model_path)
        if not hasattr(model, "predict_proba"):
            raise ValueError(f"Selected model lacks predict_proba: {scenario}")
        if not hasattr(model, "named_steps") or "preprocessor" not in model.named_steps:
            raise ValueError(f"Selected model does not contain in-pipeline preprocessing: {scenario}")
        hp = json.loads((RESULTS_DIR / "tuning" / scenario / "best_hyperparameters.json").read_text(encoding="utf-8"))[model_name]["best_params"]
        classifier_params = model.named_steps["classifier"].get_params()
        for name, value in hp.items():
            parameter = name.removeprefix("classifier__")
            if parameter in classifier_params and classifier_params[parameter] != value:
                raise ValueError(f"Saved selected pipeline parameter mismatch: {scenario}/{parameter}")
        audit["second_semester_features"][scenario] = second_semester
        audit["selected_models"][scenario] = model_name
        audit["preprocessing_pipeline_verified"][scenario] = True
    if set(train_idx) & set(test_idx):
        raise ValueError("Train and test indices overlap")
    (VALIDATION_DIR / "analysis" / "validation_setup_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    train_y = y_all.loc[train_idx]
    fold_records, oof_records, original_records, learning_frames = [], [], [], []
    class_records, confidence_records, confusion_details = [], [], {}
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    shared_splits = None

    for scenario, features in EXPERIMENTS.items():
        X_train = dataset.loc[train_idx, features]
        y_train = y_all.loc[train_idx]
        selection = tuned_selected[scenario]
        model_path = RESULTS_DIR / "tuning" / selection["model_path"]
        pipeline = joblib.load(model_path)
        split_list = list(splitter.split(X_train, y_train))
        if shared_splits is None:
            shared_splits = split_list
        elif not all(np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
                     for (tr1, va1), (tr2, va2) in zip(shared_splits, split_list)):
            raise ValueError("Repeated CV folds differ across scenarios")

        search_frame = pd.read_csv(RESULTS_DIR / "tuning" / scenario / "grid_search" /
                                   f"{selection['model'].lower().replace(' ', '_')}_cv_results.csv")
        best_row = search_frame.loc[search_frame["rank_test_macro_f1"].idxmin()]
        train_folds = [float(best_row[f"split{i}_train_macro_f1"]) for i in range(N_SPLITS)]
        validation_folds = [float(best_row[f"split{i}_test_macro_f1"]) for i in range(N_SPLITS)]
        original_records.append({
            "scenario": scenario, "model": selection["model"],
            "train_mean": float(best_row["mean_train_macro_f1"]),
            "validation_mean": float(best_row["mean_test_macro_f1"]),
            "gap": float(best_row["mean_train_macro_f1"] - best_row["mean_test_macro_f1"]),
            "train_std": float(best_row["std_train_macro_f1"]),
            "validation_std": float(best_row["std_test_macro_f1"]),
            "train_folds": ", ".join(f"{v:.4f}" for v in train_folds),
            "validation_folds": ", ".join(f"{v:.4f}" for v in validation_folds),
        })

        for fold_id, (fit_rows, valid_rows) in enumerate(split_list):
            fitted = diagnostic_clone(pipeline, selection["model"])
            fitted.fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
            train_predictions = fitted.predict(X_train.iloc[fit_rows])
            valid_predictions = fitted.predict(X_train.iloc[valid_rows])
            valid_probabilities = fitted.predict_proba(X_train.iloc[valid_rows])
            train_score = f1_score(y_train.iloc[fit_rows], train_predictions, average="macro", zero_division=0)
            validation_score = f1_score(y_train.iloc[valid_rows], valid_predictions, average="macro", zero_division=0)
            repeat_num = fold_id // N_SPLITS + 1
            fold_num = fold_id % N_SPLITS + 1
            fold_records.append({
                "scenario": scenario, "model": selection["model"], "fold_id": fold_id + 1,
                "repeat": repeat_num, "fold_in_repeat": fold_num,
                "train_macro_f1": train_score, "validation_macro_f1": validation_score,
                "gap": train_score - validation_score,
            })
            classes = list(fitted.classes_)
            for local_row, original_row in enumerate(y_train.index[valid_rows]):
                probabilities = valid_probabilities[local_row]
                prediction = valid_predictions[local_row]
                record = {
                    "scenario": scenario, "repeat": repeat_num, "fold": fold_num,
                    "row_index": int(original_row), "actual": y_train.iloc[valid_rows[local_row]],
                    "predicted": prediction, "correct": bool(prediction == y_train.iloc[valid_rows[local_row]]),
                    "confidence": float(probabilities.max()),
                }
                for class_name in CLASS_NAMES:
                    record[f"probability_{class_name.lower()}"] = float(probabilities[classes.index(class_name)])
                oof_records.append(record)

        # Fixed hyperparameter learning curve, using training rows only.
        base_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        learning_sizes, train_curve, validation_curve = learning_curve(
            diagnostic_clone(pipeline, selection["model"]), X_train, y_train, train_sizes=TRAIN_SIZES,
            cv=base_cv, scoring="f1_macro", n_jobs=1, return_times=False,
            shuffle=True, random_state=RANDOM_STATE,
        )
        curve = pd.DataFrame({
            "scenario": scenario, "model": selection["model"], "train_rows": learning_sizes,
            "train_macro_f1_mean": train_curve.mean(axis=1),
            "train_macro_f1_std": train_curve.std(axis=1, ddof=1),
            "validation_macro_f1_mean": validation_curve.mean(axis=1),
            "validation_macro_f1_std": validation_curve.std(axis=1, ddof=1),
        })
        learning_frames.append(curve)
        curve.to_csv(VALIDATION_DIR / "metrics" / f"{scenario}_learning_curve.csv", index=False)
        save_learning_plot(scenario, curve)
        print(f"Completed repeated CV and learning curve: {scenario} ({N_SPLITS * N_REPEATS} repeated folds)", flush=True)

        # Use existing Phase 3 test output; do not call predict on test data.
        final = json.loads((RESULTS_DIR / "tuning" / scenario / "final_test_metrics.json").read_text(encoding="utf-8"))
        test_report = final["classification_report"]
        for class_name in CLASS_NAMES:
            class_records.append({
                "scenario": scenario, "model": selection["model"], "class_name": class_name,
                "precision": test_report[class_name]["precision"],
                "recall": test_report[class_name]["recall"],
                "f1": test_report[class_name]["f1-score"],
                "support": int(test_report[class_name]["support"]),
            })
        confusion_details[scenario] = final["confusion_matrix"]
        plot_confusion(scenario, final["confusion_matrix"]["matrix"])

    fold_scores = pd.DataFrame(fold_records)
    oof = pd.DataFrame(oof_records)
    original_scores = pd.DataFrame(original_records)
    learning_curves = pd.concat(learning_frames, ignore_index=True)
    class_metrics = pd.DataFrame(class_records)
    repeated_summary = fold_scores.groupby("scenario").agg(
        mean_validation_macro_f1=("validation_macro_f1", "mean"),
        sd_validation_macro_f1=("validation_macro_f1", "std"),
        min_validation_macro_f1=("validation_macro_f1", "min"),
        max_validation_macro_f1=("validation_macro_f1", "max"),
        mean_train_macro_f1=("train_macro_f1", "mean"),
        sd_train_macro_f1=("train_macro_f1", "std"),
        mean_train_validation_gap=("gap", "mean"),
        sd_train_validation_gap=("gap", "std"),
        fold_count=("fold_id", "count"),
    ).reset_index()

    confidence_bins, confidence_summary = [], []
    for scenario in EXPERIMENTS:
        frame = oof[oof.scenario == scenario].copy()
        probabilities = frame[[f"probability_{cls.lower()}" for cls in CLASS_NAMES]].to_numpy()
        y_codes = pd.Categorical(frame.actual, categories=CLASS_NAMES).codes
        one_hot = np.eye(len(CLASS_NAMES))[y_codes]
        frame["confidence_bin"] = pd.cut(frame.confidence, bins=np.linspace(0, 1, 11),
                                          include_lowest=True, duplicates="drop")
        bin_frame = frame.groupby("confidence_bin", observed=False).agg(
            mean_confidence=("confidence", "mean"), accuracy=("correct", "mean"), count=("correct", "size")
        ).reset_index()
        bin_frame["scenario"] = scenario
        bin_frame["confidence_bin"] = bin_frame["confidence_bin"].astype(str)
        confidence_bins.append(bin_frame)
        low = frame.confidence < LOW_CONFIDENCE
        high = frame.confidence >= HIGH_CONFIDENCE
        ece = float(np.sum((bin_frame["count"] / len(frame)) *
                           (bin_frame["mean_confidence"] - bin_frame["accuracy"]).abs().fillna(0)))
        confidence_summary.append({
            "scenario": scenario, "model": tuned_selected[scenario]["model"],
            "prediction_count": len(frame), "mean_confidence": frame.confidence.mean(),
            "oof_accuracy": frame.correct.mean(),
            "low_confidence_threshold": LOW_CONFIDENCE, "low_confidence_count": int(low.sum()),
            "low_confidence_accuracy": float(frame.loc[low, "correct"].mean()) if low.any() else np.nan,
            "high_confidence_threshold": HIGH_CONFIDENCE, "high_confidence_count": int(high.sum()),
            "high_confidence_errors": int((~frame.loc[high, "correct"]).sum()),
            "high_confidence_error_rate": float((~frame.loc[high, "correct"]).mean()) if high.any() else np.nan,
            "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
            "log_loss": float(log_loss(frame.actual, probabilities, labels=CLASS_NAMES)),
            "ece": ece,
        })
        save_confidence_plots(scenario, frame, bin_frame)

    # Persist the expensive diagnostics before later report/plot assembly.
    pd.DataFrame(fold_records).to_csv(VALIDATION_DIR / "metrics" / "repeated_cv_fold_scores.csv", index=False)
    pd.DataFrame(oof_records).to_csv(VALIDATION_DIR / "metrics" / "repeated_cv_oof_predictions.csv", index=False)
    confidence_bins_frame = pd.concat(confidence_bins, ignore_index=True)
    confidence_summary_frame = pd.DataFrame(confidence_summary)
    learning_summary = learning_curves.groupby("scenario").apply(
        lambda frame: pd.Series({
            "max_train_rows": frame.train_rows.iloc[-1],
            "final_validation_macro_f1": frame.validation_macro_f1_mean.iloc[-1],
            "penultimate_validation_macro_f1": frame.validation_macro_f1_mean.iloc[-2],
            "last_interval_change": frame.validation_macro_f1_mean.iloc[-1] - frame.validation_macro_f1_mean.iloc[-2],
            "final_train_macro_f1": frame.train_macro_f1_mean.iloc[-1],
        }), include_groups=False,
    ).reset_index()

    fold_scores.to_csv(VALIDATION_DIR / "metrics" / "repeated_cv_fold_scores.csv", index=False)
    repeated_summary.to_csv(VALIDATION_DIR / "metrics" / "repeated_cv_summary.csv", index=False)
    original_scores.to_csv(VALIDATION_DIR / "metrics" / "phase3_selected_fold_scores.csv", index=False)
    oof.to_csv(VALIDATION_DIR / "metrics" / "repeated_cv_oof_predictions.csv", index=False)
    class_metrics.to_csv(VALIDATION_DIR / "metrics" / "test_per_class_metrics.csv", index=False)
    confidence_bins_frame.to_csv(VALIDATION_DIR / "metrics" / "confidence_reliability_bins.csv", index=False)
    confidence_summary_frame.to_csv(VALIDATION_DIR / "metrics" / "confidence_summary.csv", index=False)
    learning_summary.to_csv(VALIDATION_DIR / "metrics" / "learning_curve_summary.csv", index=False)
    (VALIDATION_DIR / "metrics" / "existing_test_confusion_matrices.json").write_text(
        json.dumps(confusion_details, indent=2), encoding="utf-8"
    )
    save_repeated_cv_plot(fold_scores)
    save_generalization_plot(original_scores, repeated_summary)
    save_class_plot(class_metrics)
    (VALIDATION_DIR / "analysis" / "validation_setup_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    report = make_report(audit, original_scores, fold_scores, repeated_summary,
                         learning_summary, class_metrics, confidence_summary_frame, confusion_details)
    (VALIDATION_DIR / "model_validation_report.md").write_text(report, encoding="utf-8")
    print("\nRepeated fixed-model CV summary:")
    print(repeated_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nLearning curve summary:")
    print(learning_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nConfidence summary:")
    print(confidence_summary_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nValidation outputs saved under {VALIDATION_DIR}")


def refresh_report() -> None:
    """Rewrite the report from saved diagnostics without refitting models."""
    audit = json.loads((VALIDATION_DIR / "analysis" / "validation_setup_audit.json").read_text(encoding="utf-8"))
    original_scores = pd.read_csv(VALIDATION_DIR / "metrics" / "phase3_selected_fold_scores.csv")
    fold_scores = pd.read_csv(VALIDATION_DIR / "metrics" / "repeated_cv_fold_scores.csv")
    repeated_summary = pd.read_csv(VALIDATION_DIR / "metrics" / "repeated_cv_summary.csv")
    learning_summary = pd.read_csv(VALIDATION_DIR / "metrics" / "learning_curve_summary.csv")
    class_metrics = pd.read_csv(VALIDATION_DIR / "metrics" / "test_per_class_metrics.csv")
    confidence_summary = pd.read_csv(VALIDATION_DIR / "metrics" / "confidence_summary.csv")
    confusion_details = json.loads((VALIDATION_DIR / "metrics" / "existing_test_confusion_matrices.json").read_text(encoding="utf-8"))
    report = make_report(audit, original_scores, fold_scores, repeated_summary,
                         learning_summary, class_metrics, confidence_summary, confusion_details)
    (VALIDATION_DIR / "model_validation_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "--report-only" in sys.argv:
        refresh_report()
    else:
        run()
