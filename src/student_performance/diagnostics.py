"""Training-only repeated CV, model diagnostics, and analysis artifacts.

This module writes only to results/analysis. It does not alter baseline result
files or fitted model files under results/models.
"""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from .config import CLASS_NAMES, EXPERIMENTS, RANDOM_STATE, RESULTS_DIR, TARGET
from .data import load_data
from .models import classifier_definitions
from .preprocessing import make_preprocessor

ANALYSIS_DIR = RESULTS_DIR / "analysis"
N_SPLITS = 5
N_REPEATS = 5
PERMUTATION_REPEATS = 10


def metric_values(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def pipeline_for(features, estimator) -> Pipeline:
    return Pipeline([("preprocessor", make_preprocessor(features)), ("classifier", clone(estimator))])


def plot_cv_comparison(cv_summary: pd.DataFrame, cv_folds: pd.DataFrame, scenario: str) -> None:
    frame = cv_summary[cv_summary.scenario == scenario].sort_values("macro_f1_mean")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(frame.model, frame.macro_f1_mean, xerr=frame.macro_f1_std, capsize=4, color="#3973ac")
    ax.set(xlim=(0, 1), xlabel="Macro F1 (mean ± SD across repeated folds)", title=f"{scenario.replace('_', ' ').title()} scenario: classifier comparison")
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / f"{scenario}_cv_model_comparison.png", dpi=170)
    plt.close(fig)

    metric_cols = ["macro_precision", "macro_recall", "weighted_f1"]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(frame))
    width = 0.24
    for i, metric in enumerate(metric_cols):
        ax.bar(x + (i - 1) * width, frame[f"{metric}_mean"], width, label=metric.replace("_", " "))
    ax.set_xticks(x, frame.model, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title(f"{scenario.replace('_', ' ').title()} scenario: other CV metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / f"{scenario}_cv_other_metrics.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    ordered = frame.model.tolist()
    values = [cv_folds.loc[(cv_folds.scenario == scenario) & (cv_folds.model == model), "macro_f1"].to_numpy() for model in ordered]
    ax.boxplot(values, tick_labels=ordered, showmeans=True)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.set_title(f"{scenario.replace('_', ' ').title()} scenario: repeated-fold score distributions")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / f"{scenario}_cv_score_distributions.png", dpi=170)
    plt.close(fig)


def make_report(summary: dict, cv_summary: pd.DataFrame, generalization: pd.DataFrame,
                class_metrics: pd.DataFrame, confusions: dict, importance: dict,
                paired_differences: pd.DataFrame) -> str:
    lines = [
        "# Phase 2: Experimental Analysis and Model Diagnostics", "",
        "## Protocol and scope", "",
        f"Analysis uses the existing 4,424-record dataset and the baseline split ({summary['train_rows']} training / {summary['test_rows']} test records; stratified, random_state=42). The baseline metrics and saved models were not changed. Repeated CV uses {N_SPLITS} stratified folds × {N_REPEATS} repeats on training data only. The same precomputed folds were used for all six candidates within each scenario. All imputation, scaling, encoding, and classifiers were fitted within each fold's pipeline.", "",
        "The held-out test set was not used for model selection, repeated CV, or permutation importance. Test results below are descriptive evaluation of the already-selected baseline models.", "",
        "## Cross-validation comparison", "",
        "Each cell is mean ± standard deviation over the 25 repeated validation folds. This dispersion describes fold-to-fold variability; it is not a confidence interval.", "",
    ]
    for scenario in EXPERIMENTS:
        lines += [f"### {scenario.replace('_', ' ').title()}", "",
                  "| Classifier | Macro F1 | Macro precision | Macro recall | Weighted F1 |", "|---|---:|---:|---:|---:|"]
        data = cv_summary[cv_summary.scenario == scenario].sort_values("macro_f1_mean", ascending=False)
        for row in data.itertuples():
            lines.append(f"| {row.model} | {row.macro_f1_mean:.4f} ± {row.macro_f1_std:.4f} | {row.macro_precision_mean:.4f} ± {row.macro_precision_std:.4f} | {row.macro_recall_mean:.4f} ± {row.macro_recall_std:.4f} | {row.weighted_f1_mean:.4f} ± {row.weighted_f1_std:.4f} |")
        best, runner = data.iloc[0], data.iloc[1]
        diff = best.macro_f1_mean - runner.macro_f1_mean
        pair = paired_differences[(paired_differences.scenario == scenario) &
                                  (paired_differences.model_a == best.model) &
                                  (paired_differences.model_b == runner.model)].iloc[0]
        lines += ["", f"The top mean macro F1 is {best.model} ({best.macro_f1_mean:.4f}); the runner-up is {runner.model} ({runner.macro_f1_mean:.4f}), a difference of {diff:.4f}. Across identical folds the top model's mean paired advantage is {pair.mean_paired_macro_f1_delta_a_minus_b:.4f} (paired-difference SD {pair.sd_paired_macro_f1_delta:.4f}) and it wins {int(pair.folds_a_won)}/{int(pair.folds_total)} folds. These are descriptive, correlated CV folds and do not establish a statistically significant winner.", ""]
        if diff <= pair.sd_paired_macro_f1_delta:
            lines.append("This lead is small relative to fold-to-fold paired variation; the models should be treated as practically close rather than as a decisive winner.")
        else:
            lines.append("The leading model has a clearer average separation from the runner-up than in the near-tie scenario, although the repeated-fold spread still argues for caution.")
        if scenario == "admission":
            lines.append("Logistic Regression leads in macro recall and weighted F1, while Gradient Boosting has slightly higher macro precision. The difference is therefore a precision/recall tradeoff as well as a small macro-F1 lead; macro F1 favors the more balanced Logistic Regression result.")
        else:
            lines.append("Logistic Regression leads in macro recall and weighted F1, while the Support Vector Machine has the highest macro precision. Gradient Boosting's repeated-CV macro F1 is very close to Logistic Regression, and the baseline's one-repeat selection of Gradient Boosting is not robust to the repeated-fold comparison.")
        lines.append("")
        if scenario == "first_semester":
            lines.append(f"The repeated-CV ranking reverses the original one-repeat baseline ordering: Logistic Regression averages {data.loc[data.model == 'Logistic Regression', 'macro_f1_mean'].iloc[0]:.4f}, while Gradient Boosting averages {data.loc[data.model == 'Gradient Boosting', 'macro_f1_mean'].iloc[0]:.4f}. The {abs(float(data.loc[data.model == 'Gradient Boosting', 'macro_f1_mean'].iloc[0] - data.loc[data.model == 'Logistic Regression', 'macro_f1_mean'].iloc[0])):.5f} gap is tiny relative to paired-fold variation, so the baseline Gradient Boosting selection and repeated-CV Logistic Regression lead are a practical tie, not robust superiority for either model.")
            lines.append("")

    admission_lr = cv_summary[(cv_summary.scenario == "admission") & (cv_summary.model == "Logistic Regression")].iloc[0]
    semester_lr = cv_summary[(cv_summary.scenario == "first_semester") & (cv_summary.model == "Logistic Regression")].iloc[0]
    lr_gain = semester_lr.macro_f1_mean - admission_lr.macro_f1_mean
    lines += [f"Across the same repeated folds, Logistic Regression's mean macro F1 rises from {admission_lr.macro_f1_mean:.4f} with admission features to {semester_lr.macro_f1_mean:.4f} with first-semester features (+{lr_gain:.4f}). This like-for-like comparison supports added predictive value from first-semester information on this dataset. It does not establish that all six semester features help equally or that the model improves student outcomes.", ""]

    lines += ["## Generalization", "", "| Scenario | Selected model | Train macro F1 | Repeated CV macro F1 | Baseline test macro F1 | Train − CV | CV − test |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in generalization.itertuples():
        lines.append(f"| {row.scenario} | {row.model} | {row.train_macro_f1:.4f} | {row.cv_macro_f1:.4f} ± {row.cv_macro_f1_sd:.4f} | {row.test_macro_f1:.4f} | {row.train_minus_cv:.4f} | {row.cv_minus_test:.4f} |")
    admission_gap = generalization[generalization.scenario == "admission"].iloc[0]
    semester_gap = generalization[generalization.scenario == "first_semester"].iloc[0]
    lines += ["", f"Both selected models have lower performance on unseen folds and the held-out test set than on the training data. Admission Logistic Regression has a train-to-CV macro-F1 gap of {admission_gap.train_minus_cv:.3f}; the first-semester Gradient Boosting gap is larger at {semester_gap.train_minus_cv:.3f}, consistent with more overfitting. Test macro F1 is also below repeated CV by {admission_gap.cv_minus_test:.3f} and {semester_gap.cv_minus_test:.3f}, respectively. The test results indicate some generalization, but also meaningful degradation; one holdout cannot distinguish overfitting from cohort sampling variation. Training scores are in-sample and expected to be optimistic. Neither the test score nor these diagnostics were used to alter model selection.", ""]

    lines += ["## Held-out classification errors", "", "Per-class scores below come from the saved baseline models and the untouched test split.", "", "| Scenario | Class | Precision | Recall | F1 | Support |", "|---|---|---:|---:|---:|---:|"]
    for row in class_metrics.itertuples():
        lines.append(f"| {row.scenario} | {row.class_name} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | {row.support} |")
    lines += ["", "Confusion matrices use actual class as rows and predicted class as columns. In both experiments, Dropout false negatives are the Dropout row's Enrolled and Graduate cells; Dropout false positives are the Enrolled/Graduate rows in the Dropout column. See `confusion_matrices.json` and the two confusion-matrix plots for exact counts.", ""]
    for scenario, cm in confusions.items():
        false_neg = {name: int(cm["matrix"][0][i]) for i, name in enumerate(CLASS_NAMES) if name != "Dropout"}
        false_pos = {name: int(cm["matrix"][i][0]) for i, name in enumerate(CLASS_NAMES) if name != "Dropout"}
        lines.append(f"**{scenario}:** Dropout false negatives = {sum(false_neg.values())} ({false_neg}); Dropout false positives = {sum(false_pos.values())} ({false_pos}).")
        off_diagonal = [(cm["matrix"][i][j], CLASS_NAMES[i], CLASS_NAMES[j])
                        for i in range(len(CLASS_NAMES)) for j in range(len(CLASS_NAMES)) if i != j]
        count, actual, predicted = max(off_diagonal)
        lines.append(f"The most common single confusion is actual {actual} predicted as {predicted} ({count} cases).")
    lines += ["", "Missed Dropout cases can delay outreach to students who may need support. False alerts can consume advisor capacity and may stigmatize students. Predictions should therefore support human review and timely, supportive contact, not automatic punitive decisions. A deployment threshold or intervention policy requires separate prospective evaluation.", ""]
    lines.append("Enrolled is the weakest-recalled class in both scenarios (0.1195 for admission and 0.2453 for first semester); most of its errors are predictions of Graduate. Its low support (159 test examples versus 284 Dropout and 442 Graduate) and overlap with the other outcomes may contribute, but the analysis does not isolate the cause. This is a material blind spot if Enrolled students also need targeted follow-up.")
    lines.append("")

    lines += ["## Permutation importance", "", "Permutation importance was computed on the training partition with the selected saved pipeline, using macro F1 and 10 shuffles per feature. The test set and second-semester fields were excluded. Values are the mean decrease in in-sample macro F1 when a raw feature is permuted; they can be optimistic because the fitted model is evaluated on its own training records and correlated features can share importance. Treat rankings as descriptive, not causal.", ""]
    for scenario, frame in importance.items():
        top = frame.sort_values("importance_mean", ascending=False).head(10)
        lines += [f"### {scenario.replace('_', ' ').title()}: top features", "", "| Feature | Mean decrease in train macro F1 | SD |", "|---|---:|---:|"]
        for row in top.itertuples():
            lines.append(f"| {row.feature} | {row.importance_mean:.5f} | {row.importance_std:.5f} |")
        lines.append("")
    shared = set(importance["admission"].feature) & set(importance["first_semester"].feature)
    shared_table = importance["admission"].merge(importance["first_semester"], on="feature", suffixes=("_admission", "_first_semester"))
    shared_table = shared_table.sort_values("importance_mean_first_semester", ascending=False).head(8)
    lines += ["### Shared admission-time predictors", "", "| Shared feature | Admission model importance | First-semester model importance |", "|---|---:|---:|"]
    for row in shared_table.itertuples():
        lines.append(f"| {row.feature} | {row.importance_mean_admission:.5f} | {row.importance_mean_first_semester:.5f} |")
    lines.append("")
    lines.append("Both feature sets share the same 24 admission predictors; the first-semester predictors are additional inputs. Tuition-fee status and Course are among the strongest shared features in both scenarios. The largest added importance is first-semester approved units, followed by enrolled/evaluated units and grade. Rankings are in `feature_importance_comparison.csv`. These are model reliance measures, not causal effects.")
    lines += ["", "## Model stability", "", "Repeated-fold distributions and paired fold deltas are saved as CSV and plots. Rankings are stable only if a model leads consistently across the same folds; small differences relative to the paired-difference spread imply rank instability. The Gradient Boosting/Logistic Regression near-tie in the first-semester experiment should not be presented as a decisive ranking. Repeated folds overlap in their training observations, so the 25 scores are not independent replicates.", ""]
    lines += ["## Limitations and possible bias", "", "- The UCI records reflect a particular institution, period, and operational definition of Dropout/Graduate/Enrolled; external validity is unknown.\n- Random stratified splitting does not test performance on a future cohort or a different institution. Temporal and institution-level validation may be needed.\n- Class imbalance and unequal costs of missed Dropout versus false alerts make aggregate F1 insufficient for policy decisions.\n- Feature associations are not causal. Admission and first-semester attributes may encode socioeconomic or other protected-group differences; fairness and privacy analysis is required before use.\n- The first-semester scenario is only actionable after those semester data become available. Outcome timing must be verified against real intervention windows.\n- Permutation importance here is training-set based and affected by correlated predictors; it does not prove feature effects.\n- No probability calibration, decision thresholds, subgroup assessment, or prospective impact evaluation was included in this phase.", "", "## Recommendations for the next experimentation phase", "", "1. Treat admission Logistic Regression as the current interpretable baseline and first-semester Gradient Boosting/Logistic Regression as tied candidates; retain macro F1 and Dropout recall as key measures.\n2. Before tuning, lock an evaluation protocol; use nested or otherwise training-only model selection, and preserve the current test set for a single final confirmation.\n3. Assess probability calibration and decision thresholds against explicit costs for missed Dropout cases and false alerts, with advisor capacity included.\n4. Evaluate subgroup performance, data privacy, and fairness with appropriate institutional stakeholders.\n5. Validate on a later cohort or another institution and conduct a prospective, human-reviewed pilot before claiming intervention benefit.\n6. For more credible interpretation, estimate permutation importance on a training-only validation/CV scheme and examine correlated-feature groups.", "", "## Artifacts", "", "All diagnostics are saved in `results/analysis/`. Existing baseline files in `results/metrics/`, `results/plots/`, and `results/models/` were not overwritten.", ""]
    return "\n".join(lines)


def run() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((RESULTS_DIR / "metrics" / "experiment_results.json").read_text(encoding="utf-8"))
    data = load_data()
    train_idx = pd.Index(baseline["train_index"])
    test_idx = pd.Index(baseline["test_index"])
    y = data[TARGET]
    fold_records, cv_summary_records, paired_records = [], [], []
    generalization_records, class_records, confusion_data, importance_frames = [], [], {}, {}

    for scenario, features in EXPERIMENTS.items():
        X_train = data.loc[train_idx, features]
        y_train = y.loc[train_idx]
        X_test = data.loc[test_idx, features]
        y_test = y.loc[test_idx]
        splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
        folds = list(splitter.split(X_train, y_train))
        per_model: dict[str, list[dict]] = {}
        print(f"Analyzing {scenario}: {len(folds)} shared CV folds")

        for model_name, estimator in classifier_definitions().items():
            scores = []
            for fold_number, (fit_rows, val_rows) in enumerate(folds):
                pipe = pipeline_for(features, estimator)
                pipe.fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
                prediction = pipe.predict(X_train.iloc[val_rows])
                metrics = metric_values(y_train.iloc[val_rows], prediction)
                record = {"scenario": scenario, "model": model_name, "fold": fold_number + 1,
                          "repeat": fold_number // N_SPLITS + 1, "fold_in_repeat": fold_number % N_SPLITS + 1, **metrics}
                scores.append(record)
                fold_records.append(record)
            per_model[model_name] = scores

            score_frame = pd.DataFrame(scores)
            row = {"scenario": scenario, "model": model_name}
            for metric in ("macro_f1", "macro_precision", "macro_recall", "weighted_f1", "accuracy"):
                row[f"{metric}_mean"] = score_frame[metric].mean()
                row[f"{metric}_std"] = score_frame[metric].std(ddof=1)
            cv_summary_records.append(row)

        plot_cv_comparison(pd.DataFrame(cv_summary_records), pd.DataFrame(fold_records), scenario)
        cv_df = pd.DataFrame({name: [item["macro_f1"] for item in scores] for name, scores in per_model.items()})
        cv_df.to_csv(ANALYSIS_DIR / f"{scenario}_paired_fold_macro_f1.csv", index_label="fold")
        base_cv = pd.read_csv(RESULTS_DIR / "metrics" / f"{scenario}_cv_results.csv").set_index("model")
        repeated_leader = cv_df.mean().idxmax()
        for name in per_model:
            if name == repeated_leader:
                continue
            delta = cv_df[repeated_leader] - cv_df[name]
            paired_records.append({"scenario": scenario, "model_a": repeated_leader, "model_b": name,
                                   "mean_paired_macro_f1_delta_a_minus_b": delta.mean(),
                                   "sd_paired_macro_f1_delta": delta.std(ddof=1),
                                   "folds_a_won": int((delta > 0).sum()),
                                   "folds_tied": int((delta == 0).sum()),
                                   "folds_total": len(delta),
                                   "baseline_single_5fold_mean_macro_f1_a": base_cv.loc[repeated_leader, "cv_macro_f1_mean"],
                                   "baseline_single_5fold_mean_macro_f1_b": base_cv.loc[name, "cv_macro_f1_mean"]})

        # Use the immutable baseline model artifact, and score all splits for diagnostics.
        best_info = baseline["experiments"][scenario]
        best_pipe = joblib.load(RESULTS_DIR / best_info["model_file"])
        train_metrics = metric_values(y_train, best_pipe.predict(X_train))
        test_predictions = best_pipe.predict(X_test)
        test_metrics = metric_values(y_test, test_predictions)
        cv_selected = next(row for row in cv_summary_records if row["scenario"] == scenario and row["model"] == best_info["selected_model"])
        generalization_records.append({
            "scenario": scenario, "model": best_info["selected_model"],
            "train_macro_f1": train_metrics["macro_f1"], "cv_macro_f1": cv_selected["macro_f1_mean"],
            "cv_macro_f1_sd": cv_selected["macro_f1_std"], "test_macro_f1": test_metrics["macro_f1"],
            "train_minus_cv": train_metrics["macro_f1"] - cv_selected["macro_f1_mean"],
            "cv_minus_test": cv_selected["macro_f1_mean"] - test_metrics["macro_f1"],
            "train_accuracy": train_metrics["accuracy"], "cv_accuracy": cv_selected["accuracy_mean"],
            "test_accuracy": test_metrics["accuracy"],
        })

        cm = confusion_matrix(y_test, test_predictions, labels=CLASS_NAMES)
        confusion_data[scenario] = {"class_order": list(CLASS_NAMES), "matrix": cm.tolist()}
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        image = ax.imshow(cm, cmap="Blues")
        ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel="Predicted class", ylabel="Actual class",
               title=f"{scenario.replace('_', ' ').title()} — {best_info['selected_model']}")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        threshold = cm.max() / 2
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > threshold else "black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(ANALYSIS_DIR / f"{scenario}_confusion_matrix.png", dpi=170)
        plt.close(fig)

        for class_name in CLASS_NAMES:
            row = best_info["classification_report"][class_name]
            class_records.append({"scenario": scenario, "model": best_info["selected_model"], "class_name": class_name,
                                 "precision": row["precision"], "recall": row["recall"], "f1": row["f1-score"], "support": int(row["support"])})

        # Feature permutation is performed only on training rows; no test rows are consulted.
        perm = permutation_importance(best_pipe, X_train, y_train, scoring="f1_macro",
                                      n_repeats=PERMUTATION_REPEATS, random_state=RANDOM_STATE,
                                      n_jobs=1)
        importance = pd.DataFrame({"scenario": scenario, "feature": features,
                                   "importance_mean": perm.importances_mean,
                                   "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
        importance_frames[scenario] = importance
        importance.to_csv(ANALYSIS_DIR / f"{scenario}_feature_importance.csv", index=False)
        top = importance.head(15).sort_values("importance_mean")
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.barh(top.feature, top.importance_mean, xerr=top.importance_std, color="#4f8c68", capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Decrease in training macro F1 after permutation")
        ax.set_title(f"{scenario.replace('_', ' ').title()} — top 15 permutation importances")
        fig.tight_layout()
        fig.savefig(ANALYSIS_DIR / f"{scenario}_feature_importance.png", dpi=170)
        plt.close(fig)

    cv_folds = pd.DataFrame(fold_records)
    cv_summary = pd.DataFrame(cv_summary_records)
    generalization = pd.DataFrame(generalization_records)
    class_metrics = pd.DataFrame(class_records)
    paired = pd.DataFrame(paired_records)
    cv_folds.to_csv(ANALYSIS_DIR / "repeated_cv_fold_scores.csv", index=False)
    cv_summary.to_csv(ANALYSIS_DIR / "repeated_cv_summary.csv", index=False)
    generalization.to_csv(ANALYSIS_DIR / "generalization_metrics.csv", index=False)
    class_metrics.to_csv(ANALYSIS_DIR / "test_per_class_metrics.csv", index=False)
    paired.to_csv(ANALYSIS_DIR / "paired_model_differences.csv", index=False)
    (ANALYSIS_DIR / "confusion_matrices.json").write_text(json.dumps(confusion_data, indent=2), encoding="utf-8")

    # Per-class test metrics plot.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, scenario in zip(axes, EXPERIMENTS):
        frame = class_metrics[class_metrics.scenario == scenario].set_index("class_name").loc[list(CLASS_NAMES)]
        frame[["precision", "recall", "f1"]].plot(kind="bar", ax=ax, color=["#3973ac", "#df9b35", "#4f8c68"])
        ax.set(title=scenario.replace("_", " ").title(), ylabel="Test score", ylim=(0, 1), xlabel="")
        ax.tick_params(axis="x", rotation=20)
    axes[0].legend(title="Metric")
    axes[1].get_legend().remove()
    fig.suptitle("Selected models: held-out per-class performance")
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "per_class_performance.png", dpi=170)
    plt.close(fig)

    # Generalization plot for selected models: train (in-sample), repeated CV, test.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(generalization))
    width = 0.24
    ax.bar(x - width, generalization.train_macro_f1, width, label="Training (in-sample)")
    ax.bar(x, generalization.cv_macro_f1, width, yerr=generalization.cv_macro_f1_sd, capsize=4, label="Repeated CV (mean ± SD)")
    ax.bar(x + width, generalization.test_macro_f1, width, label="Held-out test")
    ax.set(xticks=x, xticklabels=generalization.scenario.str.replace("_", " "), ylim=(0, 1), ylabel="Macro F1", title="Selected-model generalization comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "generalization_comparison.png", dpi=170)
    plt.close(fig)

    importance_frames["admission"].merge(
        importance_frames["first_semester"], on="feature", how="outer", suffixes=("_admission", "_first_semester")
    ).to_csv(ANALYSIS_DIR / "feature_importance_comparison.csv", index=False)
    metadata = {
        "cv": {"method": "RepeatedStratifiedKFold", "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
               "random_state": RANDOM_STATE, "same_folds_across_models_and_scenarios": True,
               "data_scope": "baseline training indices only"},
        "permutation_importance": {"scoring": "macro F1", "n_repeats": PERMUTATION_REPEATS,
                                   "random_state": RANDOM_STATE, "data_scope": "baseline training indices only",
                                   "raw_features": True},
        "baseline_split": {"train_rows": len(train_idx), "test_rows": len(test_idx),
                           "test_size": 0.2, "random_state": RANDOM_STATE, "stratified": True},
    }
    (ANALYSIS_DIR / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = make_report(baseline, cv_summary, generalization, class_metrics, confusion_data, importance_frames, paired)
    (ANALYSIS_DIR / "experimental_analysis.md").write_text(report, encoding="utf-8")
    print("\nRepeated CV summary (macro F1):")
    print(cv_summary[["scenario", "model", "macro_f1_mean", "macro_f1_std"]].sort_values(["scenario", "macro_f1_mean"], ascending=[True, False]).to_string(index=False))
    print("\nGeneralization:")
    print(generalization.to_string(index=False))
    print(f"\nAnalysis saved to {ANALYSIS_DIR}")


def refresh_report_from_artifacts() -> None:
    """Refresh paired comparisons and Markdown without refitting any models."""
    baseline = json.loads((RESULTS_DIR / "metrics" / "experiment_results.json").read_text(encoding="utf-8"))
    cv_summary = pd.read_csv(ANALYSIS_DIR / "repeated_cv_summary.csv")
    cv_folds = pd.read_csv(ANALYSIS_DIR / "repeated_cv_fold_scores.csv")
    generalization = pd.read_csv(ANALYSIS_DIR / "generalization_metrics.csv")
    class_metrics = pd.read_csv(ANALYSIS_DIR / "test_per_class_metrics.csv")
    confusions = json.loads((ANALYSIS_DIR / "confusion_matrices.json").read_text(encoding="utf-8"))
    for scenario in EXPERIMENTS:
        plot_cv_comparison(cv_summary, cv_folds, scenario)
    paired_rows = []
    for scenario in EXPERIMENTS:
        fold_scores = pd.read_csv(ANALYSIS_DIR / f"{scenario}_paired_fold_macro_f1.csv", index_col=0)
        base_cv = pd.read_csv(RESULTS_DIR / "metrics" / f"{scenario}_cv_results.csv").set_index("model")
        leader = cv_summary[cv_summary.scenario == scenario].sort_values("macro_f1_mean", ascending=False).iloc[0].model
        for competitor in fold_scores.columns:
            if competitor == leader:
                continue
            delta = fold_scores[leader] - fold_scores[competitor]
            paired_rows.append({"scenario": scenario, "model_a": leader, "model_b": competitor,
                                "mean_paired_macro_f1_delta_a_minus_b": delta.mean(),
                                "sd_paired_macro_f1_delta": delta.std(ddof=1),
                                "folds_a_won": int((delta > 0).sum()), "folds_tied": int((delta == 0).sum()),
                                "folds_total": len(delta),
                                "baseline_single_5fold_mean_macro_f1_a": base_cv.loc[leader, "cv_macro_f1_mean"],
                                "baseline_single_5fold_mean_macro_f1_b": base_cv.loc[competitor, "cv_macro_f1_mean"]})
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(ANALYSIS_DIR / "paired_model_differences.csv", index=False)
    importance = {scenario: pd.read_csv(ANALYSIS_DIR / f"{scenario}_feature_importance.csv") for scenario in EXPERIMENTS}
    metadata = {
        "cv": {"method": "RepeatedStratifiedKFold", "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
               "random_state": RANDOM_STATE, "same_folds_across_models_and_scenarios": True,
               "data_scope": "baseline training indices only"},
        "permutation_importance": {"scoring": "macro F1", "n_repeats": PERMUTATION_REPEATS,
                                   "random_state": RANDOM_STATE, "data_scope": "baseline training indices only",
                                   "raw_features": True},
        "baseline_split": {"train_rows": baseline["train_rows"], "test_rows": baseline["test_rows"],
                           "test_size": 0.2, "random_state": RANDOM_STATE, "stratified": True},
    }
    (ANALYSIS_DIR / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = make_report(baseline, cv_summary, generalization, class_metrics, confusions, importance, paired)
    (ANALYSIS_DIR / "experimental_analysis.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "--report-only" in sys.argv:
        refresh_report_from_artifacts()
    else:
        run()
