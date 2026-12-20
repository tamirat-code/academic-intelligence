"""Leakage-safe Phase 3 grid search, selection, and final test evaluation.

All tuning artifacts are written under results/tuning/. Baseline and Phase 2
artifacts under results/metrics, results/plots, results/models, and
results/analysis are read-only inputs to this workflow.
"""

import json
import inspect
import ast
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import CLASS_NAMES, EXPERIMENTS, RANDOM_STATE, RESULTS_DIR, TARGET
from .data import load_data
from .models import classifier_definitions
from .preprocessing import make_preprocessor

TUNING_DIR = RESULTS_DIR / "tuning"
N_SPLITS = 5


def build_search_spaces() -> dict[str, list[dict]]:
    """Small, explicit grids covering useful model complexity/class balance."""
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        # sklearn >= 1.10 uses alpha and l1_ratio; alpha is 1/C. Keep L2,
        # matching the baseline, because multinomial L1 requires SAGA and did
        # not converge reliably within the baseline iteration budget.
        logistic_grid = [
            {"classifier__alpha": [0.1, 1.0, 10.0], "classifier__l1_ratio": [0.0],
             "classifier__solver": ["lbfgs", "newton-cg"], "classifier__class_weight": [None, "balanced"]},
        ]
    else:
        # Older sklearn uses explicit C, penalty, and compatible L2 solvers.
        logistic_grid = [
            {"classifier__C": [0.1, 1.0, 10.0], "classifier__penalty": ["l2"],
             "classifier__solver": ["lbfgs", "newton-cg"], "classifier__class_weight": [None, "balanced"]},
        ]
    return {
        "Logistic Regression": logistic_grid,
        "Random Forest": [{
            "classifier__n_estimators": [200, 400],
            "classifier__max_depth": [None, 20],
            "classifier__min_samples_split": [2],
            "classifier__min_samples_leaf": [1, 3],
            "classifier__class_weight": [None, "balanced"],
        }],
        "Decision Tree": [{
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_split": [2, 10],
            "classifier__min_samples_leaf": [1, 3],
            "classifier__class_weight": [None, "balanced"],
        }],
        "Support Vector Machine": [
            {"classifier__kernel": ["rbf"], "classifier__C": [0.5, 2.0, 10.0],
             "classifier__gamma": ["scale", 0.01], "classifier__class_weight": [None, "balanced"]},
            {"classifier__kernel": ["linear"], "classifier__C": [0.5, 2.0, 10.0],
             "classifier__class_weight": [None, "balanced"]},
        ],
        "K-Nearest Neighbors": [{
            "classifier__n_neighbors": [5, 11, 21],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["minkowski"],
            "classifier__p": [1, 2],
        }],
        "Gradient Boosting": [{
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [1, 3],
            "classifier__min_samples_leaf": [1, 5],
            "classifier__subsample": [0.8, 1.0],
        }],
    }


def scoring_metrics() -> dict:
    return {
        "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
        "macro_precision": make_scorer(precision_score, average="macro", zero_division=0),
        "macro_recall": make_scorer(recall_score, average="macro", zero_division=0),
        "weighted_f1": make_scorer(f1_score, average="weighted", zero_division=0),
        "accuracy": make_scorer(accuracy_score),
        "dropout_recall": make_scorer(recall_score, labels=["Dropout"], average="macro", zero_division=0),
        "enrolled_recall": make_scorer(recall_score, labels=["Enrolled"], average="macro", zero_division=0),
    }


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def pipeline_for(features, estimator) -> Pipeline:
    return Pipeline([
        ("preprocessor", make_preprocessor(features)),
        ("classifier", clone(estimator)),
    ])


def parameter_effects(cv_results: dict, scenario: str, model: str) -> pd.DataFrame:
    """Summarize marginal mean-CV-F1 differences; interactions may confound."""
    rows = []
    params_list = cv_results["params"]
    score_values = cv_results["mean_test_macro_f1"]
    param_names = sorted({key.removeprefix("classifier__") for params in params_list for key in params
                          if key.startswith("classifier__")})
    for param in param_names:
        grouped: dict[str, list[float]] = {}
        for params, score in zip(params_list, score_values):
            key = f"classifier__{param}"
            if key in params:
                grouped.setdefault(repr(params[key]), []).append(float(score))
        means = {value: float(np.mean(scores)) for value, scores in grouped.items()}
        marginal_range = max(means.values()) - min(means.values()) if means else 0.0
        for value, scores in grouped.items():
            rows.append({"scenario": scenario, "model": model, "parameter": param,
                         "value": value, "mean_macro_f1_over_other_grid_values": means[value],
                         "best_macro_f1_at_value": max(scores), "combinations": len(scores),
                         "marginal_range": marginal_range})
    result = pd.DataFrame(rows)
    return result


def choose_scenario_model(results: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Macro-F1 one-standard-error rule, then CV-only secondary criteria.

    Among models within one SE of the maximum mean CV macro F1, prefer higher
    Dropout recall, then Enrolled recall, then lower fold SD and train/validation
    gap. Test metrics are unavailable to this function by design.
    """
    top = results.loc[results.mean_test_macro_f1.idxmax()]
    one_se = top.std_test_macro_f1 / np.sqrt(N_SPLITS)
    eligible = results[results.mean_test_macro_f1 >= top.mean_test_macro_f1 - one_se].copy()
    eligible["train_validation_gap"] = eligible.mean_train_macro_f1 - eligible.mean_test_macro_f1
    eligible["lower_min_class_recall"] = eligible[["mean_test_dropout_recall", "mean_test_enrolled_recall"]].min(axis=1)
    eligible = eligible.sort_values(
        ["mean_test_dropout_recall", "mean_test_enrolled_recall", "std_test_macro_f1",
         "train_validation_gap", "mean_test_macro_f1"],
        ascending=[False, False, True, True, False], kind="mergesort",
    )
    winner = eligible.iloc[0]
    return winner, eligible


def baseline_cv_generalization(model, X, y, splits) -> dict:
    train_scores, validation_scores = [], []
    for train_rows, valid_rows in splits:
        fitted = clone(model)
        fitted.fit(X.iloc[train_rows], y.iloc[train_rows])
        train_scores.append(f1_score(y.iloc[train_rows], fitted.predict(X.iloc[train_rows]), average="macro", zero_division=0))
        validation_scores.append(f1_score(y.iloc[valid_rows], fitted.predict(X.iloc[valid_rows]), average="macro", zero_division=0))
    return {"cv_train_macro_f1": float(np.mean(train_scores)),
            "cv_validation_macro_f1": float(np.mean(validation_scores)),
            "cv_gap": float(np.mean(np.array(train_scores) - np.array(validation_scores)))}


def save_comparison_chart(scenario: str, comparison: pd.DataFrame) -> None:
    models = comparison.model.tolist()
    x = np.arange(len(models))
    width = 0.24
    fig, ax = plt.subplots(figsize=(13, 6.5))
    series = [
        ("Phase 1: single 5-fold", "phase1_mean", "phase1_std", "#9aa6b2"),
        ("Phase 2: repeated CV", "phase2_mean", "phase2_std", "#4b8c73"),
        ("Phase 3: optimized grid", "optimized_mean", "optimized_std", "#3973ac"),
    ]
    for i, (label, mean_col, sd_col, color) in enumerate(series):
        ax.bar(x + (i - 1) * width, comparison[mean_col], width,
               yerr=comparison[sd_col], capsize=3, label=label, color=color)
    ax.set(xticks=x, xticklabels=models, ylim=(0, 1), ylabel="CV macro F1 (mean ± SD)",
           title=f"{scenario.replace('_', ' ').title()}: baseline and tuned CV performance")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(TUNING_DIR / "comparison" / f"{scenario}_cv_comparison.png", dpi=170)
    plt.close(fig)


def evaluate_selected_on_test(model, X_test, y_test) -> tuple[dict, dict, list[list[int]]]:
    """One prediction pass for final test metrics and confusion matrix."""
    pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
    }
    report = classification_report(y_test, pred, labels=CLASS_NAMES, output_dict=True, zero_division=0)
    for cls in CLASS_NAMES:
        metrics[f"{slug(cls)}_precision"] = float(report[cls]["precision"])
        metrics[f"{slug(cls)}_recall"] = float(report[cls]["recall"])
        metrics[f"{slug(cls)}_f1"] = float(report[cls]["f1-score"])
    cm = confusion_matrix(y_test, pred, labels=CLASS_NAMES)
    return metrics, report, cm.tolist()


def save_confusion_plot(scenario: str, model_name: str, matrix: list[list[int]]) -> None:
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted class", ylabel="Actual class",
           title=f"{scenario.replace('_', ' ').title()} — optimized {model_name}")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(TUNING_DIR / scenario / "confusion_matrix.png", dpi=170)
    plt.close(fig)


def make_report(results: pd.DataFrame, selections: dict, final_results: dict,
                generalization: pd.DataFrame, comparison: pd.DataFrame,
                parameter_effects_frame: pd.DataFrame, phase2_test: dict) -> str:
    lines = [
        "# Phase 3: Hyperparameter Optimization", "",
        "## Method", "",
        "Each of the six classifiers was optimized separately for admission (24 features) and first-semester (30 features). GridSearchCV used the same shuffled StratifiedKFold five-fold splits as Phase 1 (`random_state=42`), on the original training partition only. Macro F1 was the refit/optimization metric. Macro precision, macro recall, weighted F1, accuracy, Dropout recall, and Enrolled recall were recorded for every candidate. All preprocessing remained inside each sklearn Pipeline and was refit within each CV training fold.", "",
        "The held-out test rows were not passed to any search or model-selection operation. After both scenario selections were finalized, each selected pipeline was evaluated once on the untouched test split. Baseline and Phase 2 outputs were read for comparison and left unchanged.", "",
        "The grids are deliberately compact: Logistic Regression varies regularization strength, solver, and class weights while retaining the baseline L2 penalty. In scikit-learn 1.10, `alpha` is the inverse of C; L1 was excluded after the installed multinomial SAGA fits reached the iteration limit without convergence. Trees vary depth, leaf/split constraints, and class weights; SVM varies kernel, C, gamma, and class weights; KNN varies neighbors, voting weights, and Minkowski distance power; Gradient Boosting varies estimator count, learning rate, depth, leaf size, and subsampling. Exact values and all candidate scores are saved per scenario.", "",
        "## Results for every optimized classifier", "",
        "CV values are mean ± SD over the five validation folds for the best grid candidate of each classifier.", "",
    ]
    for scenario in EXPERIMENTS:
        lines += [f"### {scenario.replace('_', ' ').title()}", "",
                  "| Classifier | Best CV macro F1 | Macro precision | Macro recall | Weighted F1 | Dropout recall | Enrolled recall |", "|---|---:|---:|---:|---:|---:|---:|"]
        frame = results[results.scenario == scenario].sort_values("mean_test_macro_f1", ascending=False)
        for row in frame.itertuples():
            lines.append(f"| {row.model} | {row.mean_test_macro_f1:.4f} ± {row.std_test_macro_f1:.4f} | {row.mean_test_macro_precision:.4f} ± {row.std_test_macro_precision:.4f} | {row.mean_test_macro_recall:.4f} ± {row.std_test_macro_recall:.4f} | {row.mean_test_weighted_f1:.4f} ± {row.std_test_weighted_f1:.4f} | {row.mean_test_dropout_recall:.4f} | {row.mean_test_enrolled_recall:.4f} |")
        lines.append("")
        lines.append("Best parameter configurations:")
        for row in frame.itertuples():
            lines.append(f"- {row.model}: `{row.best_params}`")
        lines.append("Full CV scores for every candidate are in `grid_search/`.")
        lines.append("")

    lines += ["## Final model selection", "", "Selection used training-only CV. First, models within one standard error of the highest mean CV macro F1 were treated as statistically close candidates. Within that set, the selection favored higher Dropout recall, then higher Enrolled recall, lower macro-F1 fold SD, lower training-to-validation gap, and finally higher mean macro F1. Test results did not enter this decision.", ""]
    for scenario, chosen in selections.items():
        lines.append(f"**{scenario}: {chosen['model']}** was selected ({chosen['mean_test_macro_f1']:.4f} mean CV macro F1 ± {chosen['std_test_macro_f1']:.4f}; Dropout recall {chosen['mean_test_dropout_recall']:.4f}; Enrolled recall {chosen['mean_test_enrolled_recall']:.4f}). Eligible one-SE candidates: {', '.join(chosen['eligible_models'])}.")
    lines.append("")

    lines += ["## Comparison with Phases 1 and 2", "", "| Scenario | Classifier | Phase 1 CV macro F1 | Phase 2 repeated CV macro F1 | Phase 3 optimized CV macro F1 | Phase 3 − Phase 1 |", "|---|---|---:|---:|---:|---:|"]
    for row in comparison.sort_values(["scenario", "optimized_mean"], ascending=[True, False]).itertuples():
        lines.append(f"| {row.scenario} | {row.model} | {row.phase1_mean:.4f} ± {row.phase1_std:.4f} | {row.phase2_mean:.4f} ± {row.phase2_std:.4f} | {row.optimized_mean:.4f} ± {row.optimized_std:.4f} | {row.optimized_mean - row.phase1_mean:+.4f} |")
    lines += ["", "Phase 1 and Phase 3 used the same five-fold split scheme, so their CV score changes are the most directly comparable. Phase 2 used 25 repeated folds; it is a more stable but not identical estimate. Grid search selects the best result among many candidates, so its CV score can be optimistically biased even though every fold is leakage-safe. Final test metrics below provide a single post-selection check and were not used to revise the selection.", ""]

    lines += ["## Generalization and training gap", "", "| Scenario | Phase 2 baseline selected model CV gap | Tuned selected model train-fold F1 | Tuned selected model validation F1 | Tuned CV gap |", "|---|---:|---:|---:|---:|"]
    for row in generalization.itertuples():
        lines.append(f"| {row.scenario} | {row.phase2_baseline_cv_gap:.4f} | {row.tuned_train_cv_macro_f1:.4f} | {row.tuned_validation_macro_f1:.4f} | {row.tuned_cv_gap:.4f} |")
    admission_gap = generalization[generalization.scenario == "admission"].iloc[0]
    semester_gap = generalization[generalization.scenario == "first_semester"].iloc[0]
    admission_gap_change = admission_gap.tuned_cv_gap - admission_gap.phase2_baseline_cv_gap
    semester_gap_change = semester_gap.tuned_cv_gap - semester_gap.phase2_baseline_cv_gap
    lines += ["", f"The gaps compare fold-training to validation performance using five folds for both the Phase 2 baseline-selected pipeline and tuned selected pipeline. Admission's gap increased by {admission_gap_change:+.4f} ({admission_gap.phase2_baseline_cv_gap:.4f} to {admission_gap.tuned_cv_gap:.4f}), so overfitting increased for the selected Random Forest. First-semester's gap decreased by {semester_gap_change:+.4f} ({semester_gap.phase2_baseline_cv_gap:.4f} to {semester_gap.tuned_cv_gap:.4f}), consistent with reduced in-fold overfitting for Logistic Regression. The CV mean is post-search and may be optimistic; neither gap alone establishes out-of-sample generalization.", ""]

    lines += ["## Final test evaluation", "", "| Scenario | Selected model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Dropout recall | Enrolled recall |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scenario, result in final_results.items():
        m = result["metrics"]
        lines.append(f"| {scenario} | {result['model']} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['dropout_recall']:.4f} | {m['enrolled_recall']:.4f} |")
    lines += ["", "### Per-class test metrics", "", "| Scenario | Model | Class | Precision | Recall | F1 | Support |", "|---|---|---|---:|---:|---:|---:|"]
    for scenario, result in final_results.items():
        for cls in CLASS_NAMES:
            row = result["classification_report"][cls]
            lines.append(f"| {scenario} | {result['model']} | {cls} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |")
    lines += ["", "Per-class metrics and confusion matrices are also saved in each scenario folder. These held-out results were computed once after selection.", ""]

    lines += ["## Test-set change from the Phase 1 selected baselines", "", "| Scenario | Tuned model | Baseline model | Macro F1 change | Dropout recall change | Enrolled recall change |", "|---|---|---|---:|---:|---:|"]
    for scenario, result in final_results.items():
        before = phase2_test[scenario]
        after = result["metrics"]
        lines.append(f"| {scenario} | {result['model']} | {before['model']} | {after['macro_f1'] - before['macro_f1']:+.4f} | {after['dropout_recall'] - before['dropout_recall']:+.4f} | {after['enrolled_recall'] - before['enrolled_recall']:+.4f} |")
    lines += ["", "Macro F1 and Enrolled recall increased in both scenarios compared with the Phase 1 selected models. Dropout recall increased slightly in admission but decreased in the first-semester scenario. This is a class tradeoff despite the higher aggregate macro F1. Test scores were not used to choose models or tune parameters.", ""]

    lines += ["## Which hyperparameters mattered", "", "The `parameter_effects.csv` files summarize the marginal mean CV macro-F1 by parameter value across other grid settings. These ranges are descriptive and can include parameter interactions; they are not causal effects. The most prominent tested settings are:", ""]
    for scenario in EXPERIMENTS:
        lines.append(f"### {scenario.replace('_', ' ').title()}")
        effect = (parameter_effects_frame[parameter_effects_frame.scenario == scenario]
                  .sort_values("marginal_range", ascending=False)
                  .drop_duplicates(["model", "parameter"]).head(8))
        for row in effect.itertuples():
            lines.append(f"- {row.model}: `{row.parameter}` had the largest observed marginal score range ({row.marginal_range:.4f}) across values in this grid.")
        lines.append("")

    lines += ["## Limitations and recommendations", "", "- The compact grids cover only a subset of useful settings; results do not prove a global optimum.\n- Grid search evaluates many candidates, so the best CV score is subject to selection optimism. An independent external cohort or later prospective cohort is needed for stronger generalization evidence.\n- Fold scores are based on five folds and can vary with cohort composition; use the Phase 2 repeated-CV analysis as a stability reference.\n- Class imbalance persists. Dropout and Enrolled recall should be considered alongside false alerts and advisor capacity; no test-driven threshold changes were made.\n- The dataset represents a particular institution and period. Fairness, privacy, and temporal validity need assessment before operational use.\n- First-semester predictors are useful only if they are available before the intervention window and before the outcome is determined.\n\nRecommendations: review the saved hyperparameters and CV tradeoffs, keep the Phase 1 and Phase 2 results as immutable references, then use the untouched test result only as this one final comparison. If further model changes are made, validate on a new cohort rather than repeatedly reusing this test set. Evaluate class-specific impact and subgroup fairness before any human-reviewed pilot.", "", "## Output inventory", "", "All new files are under `results/tuning/`; no baseline results, Phase 2 analysis outputs, or baseline model files were overwritten.", ""]
    return "\n".join(lines)


def run() -> None:
    data = load_data()
    baseline = json.loads((RESULTS_DIR / "metrics" / "experiment_results.json").read_text(encoding="utf-8"))
    phase2_cv = pd.read_csv(RESULTS_DIR / "analysis" / "repeated_cv_summary.csv")
    phase2_generalization = pd.read_csv(RESULTS_DIR / "analysis" / "generalization_metrics.csv")
    phase1_cv = {scenario: pd.read_csv(RESULTS_DIR / "metrics" / f"{scenario}_cv_results.csv") for scenario in EXPERIMENTS}

    # Create only new Phase 3 directories; baseline locations are never write targets.
    for folder in ("admission", "first_semester", "comparison"):
        (TUNING_DIR / folder).mkdir(parents=True, exist_ok=True)
    for scenario in EXPERIMENTS:
        (TUNING_DIR / scenario / "grid_search").mkdir(exist_ok=True)
        (TUNING_DIR / scenario / "models").mkdir(exist_ok=True)

    y = data[TARGET]
    train_idx = pd.Index(baseline["train_index"])
    test_idx = pd.Index(baseline["test_index"])
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    split_template = None
    estimator_definitions = classifier_definitions()
    search_spaces = build_search_spaces()
    scorers = scoring_metrics()
    all_best_rows, selected_models, selections = [], {}, {}
    generalization_rows, comparison_frames, effect_frames = [], [], []

    # Phase 3 optimization and final model selection use training data only.
    for scenario, features in EXPERIMENTS.items():
        X_train = data.loc[train_idx, features]
        y_train = y.loc[train_idx]
        (TUNING_DIR / scenario / "search_spaces.json").write_text(
            json.dumps(search_spaces, indent=2, default=str), encoding="utf-8"
        )
        splits = list(cv.split(X_train, y_train))
        if split_template is None:
            split_template = splits
        else:
            assert all(np.array_equal(a, c) and np.array_equal(b, d)
                       for (a, b), (c, d) in zip(split_template, splits)), "CV folds differ across scenarios."
        per_model_rows, model_payloads = [], {}
        print(f"\nTuning {scenario} on {len(train_idx)} training rows; {len(splits)} shared stratified folds")

        for model_name, estimator in estimator_definitions.items():
            result_path = TUNING_DIR / scenario / "grid_search" / f"{slug(model_name)}_cv_results.csv"
            model_path = TUNING_DIR / scenario / "models" / f"best_{slug(model_name)}.joblib"
            expected_candidates = sorted(json.dumps(p, sort_keys=True, default=str)
                                         for p in ParameterGrid(search_spaces[model_name]))
            cache_valid = result_path.exists() and model_path.exists()
            if cache_valid:
                cv_results = pd.read_csv(result_path)
                try:
                    cached_candidates = sorted(json.dumps(ast.literal_eval(value), sort_keys=True, default=str)
                                               for value in cv_results["params"].tolist())
                    cache_valid = cached_candidates == expected_candidates
                except (ValueError, SyntaxError, KeyError):
                    cache_valid = False
            if cache_valid:
                print(f"  Reusing complete matching search: {model_name}")
                result_dict = cv_results.to_dict(orient="list")
                result_dict["params"] = [ast.literal_eval(value) for value in result_dict["params"]]
                pipeline = joblib.load(model_path)
            else:
                pipeline = pipeline_for(features, estimator)
                search = GridSearchCV(
                    estimator=pipeline,
                    param_grid=search_spaces[model_name],
                    scoring=scorers,
                    refit="macro_f1",
                    cv=splits,
                    return_train_score=True,
                    n_jobs=-1,
                    pre_dispatch="2*n_jobs",
                    error_score="raise",
                    verbose=0,
                )
                search.fit(X_train, y_train)
                result_dict = search.cv_results_
                cv_results = pd.DataFrame(result_dict)
                cv_results.to_csv(result_path, index=False)
                pipeline = search.best_estimator_
                joblib.dump(pipeline, model_path)
            effects = parameter_effects(result_dict, scenario, model_name)
            if not effects.empty:
                effect_frames.append(effects)
            best_i = int(np.argmin(result_dict["rank_test_macro_f1"]))
            best_params = result_dict["params"][best_i]
            row = {
                "scenario": scenario,
                "model": model_name,
                "candidate_count": len(result_dict["params"]),
                "mean_test_macro_f1": float(result_dict["mean_test_macro_f1"][best_i]),
                "std_test_macro_f1": float(result_dict["std_test_macro_f1"][best_i]),
                "mean_test_macro_precision": float(result_dict["mean_test_macro_precision"][best_i]),
                "std_test_macro_precision": float(result_dict["std_test_macro_precision"][best_i]),
                "mean_test_macro_recall": float(result_dict["mean_test_macro_recall"][best_i]),
                "std_test_macro_recall": float(result_dict["std_test_macro_recall"][best_i]),
                "mean_test_weighted_f1": float(result_dict["mean_test_weighted_f1"][best_i]),
                "std_test_weighted_f1": float(result_dict["std_test_weighted_f1"][best_i]),
                "mean_test_accuracy": float(result_dict["mean_test_accuracy"][best_i]),
                "std_test_accuracy": float(result_dict["std_test_accuracy"][best_i]),
                "mean_test_dropout_recall": float(result_dict["mean_test_dropout_recall"][best_i]),
                "std_test_dropout_recall": float(result_dict["std_test_dropout_recall"][best_i]),
                "mean_test_enrolled_recall": float(result_dict["mean_test_enrolled_recall"][best_i]),
                "std_test_enrolled_recall": float(result_dict["std_test_enrolled_recall"][best_i]),
                "mean_train_macro_f1": float(result_dict["mean_train_macro_f1"][best_i]),
                "std_train_macro_f1": float(result_dict["std_train_macro_f1"][best_i]),
                "train_validation_gap": float(result_dict["mean_train_macro_f1"][best_i] - result_dict["mean_test_macro_f1"][best_i]),
                "best_params": json.dumps(best_params, sort_keys=True, default=str),
            }
            per_model_rows.append(row)
            model_payloads[model_name] = {"pipeline": pipeline, "best_params": best_params}
            print(f"  {model_name}: best CV macro F1={row['mean_test_macro_f1']:.4f} across {row['candidate_count']} settings")

        scenario_results = pd.DataFrame(per_model_rows).sort_values("mean_test_macro_f1", ascending=False)
        scenario_results.to_csv(TUNING_DIR / scenario / "optimization_results.csv", index=False)
        param_json = {
            row["model"]: {
                "best_params": model_payloads[row["model"]]["best_params"],
                "best_cv_macro_f1": row["mean_test_macro_f1"],
                "cv_macro_f1_std": row["std_test_macro_f1"],
                "mean_cv_macro_precision": row["mean_test_macro_precision"],
                "mean_cv_macro_recall": row["mean_test_macro_recall"],
                "std_cv_macro_recall": row["std_test_macro_recall"],
                "mean_cv_weighted_f1": row["mean_test_weighted_f1"],
                "std_cv_weighted_f1": row["std_test_weighted_f1"],
                "mean_cv_dropout_recall": row["mean_test_dropout_recall"],
                "std_cv_dropout_recall": row["std_test_dropout_recall"],
                "mean_cv_enrolled_recall": row["mean_test_enrolled_recall"],
                "std_cv_enrolled_recall": row["std_test_enrolled_recall"],
                "candidate_count": row["candidate_count"],
            }
            for row in per_model_rows
        }
        (TUNING_DIR / scenario / "best_hyperparameters.json").write_text(json.dumps(param_json, indent=2, default=str), encoding="utf-8")

        winner, eligible = choose_scenario_model(scenario_results)
        selected_name = winner["model"]
        selected_pipeline = model_payloads[selected_name]["pipeline"]
        selected_path = TUNING_DIR / scenario / "models" / "selected_model.joblib"
        joblib.dump(selected_pipeline, selected_path)
        selected_models[scenario] = selected_pipeline
        selections[scenario] = {
            "model": selected_name,
            "mean_test_macro_f1": float(winner.mean_test_macro_f1),
            "std_test_macro_f1": float(winner.std_test_macro_f1),
            "mean_test_dropout_recall": float(winner.mean_test_dropout_recall),
            "mean_test_enrolled_recall": float(winner.mean_test_enrolled_recall),
            "eligible_models": eligible.model.tolist(),
            "selection_rule": "highest Dropout recall, then Enrolled recall, lower macro-F1 SD, lower train-validation gap, and higher mean macro F1 within one SE of top CV macro F1",
            "model_path": str(selected_path.relative_to(TUNING_DIR)),
        }
        (TUNING_DIR / scenario / "selection.json").write_text(json.dumps(selections[scenario], indent=2), encoding="utf-8")

        # Phase 2 selected baseline model CV train/validation gap on these exact folds.
        baseline_model_name = baseline["experiments"][scenario]["selected_model"]
        phase2_model = joblib.load(RESULTS_DIR / baseline["experiments"][scenario]["model_file"])
        baseline_gap = baseline_cv_generalization(phase2_model, X_train, y_train, splits)
        tuned_train_f1 = float(winner.mean_train_macro_f1)
        tuned_valid_f1 = float(winner.mean_test_macro_f1)
        generalization_rows.append({
            "scenario": scenario,
            "phase2_baseline_model": baseline_model_name,
            "phase2_baseline_cv_train_macro_f1": baseline_gap["cv_train_macro_f1"],
            "phase2_baseline_cv_validation_macro_f1": baseline_gap["cv_validation_macro_f1"],
            "phase2_baseline_cv_gap": baseline_gap["cv_gap"],
            "tuned_selected_model": selected_name,
            "tuned_train_cv_macro_f1": tuned_train_f1,
            "tuned_validation_macro_f1": tuned_valid_f1,
            "tuned_cv_gap": tuned_train_f1 - tuned_valid_f1,
        })

        # Phase 1/2 CV comparison is training-only and preserves all earlier outputs.
        p1 = phase1_cv[scenario].set_index("model")
        p2 = phase2_cv[phase2_cv.scenario == scenario].set_index("model")
        comparison = scenario_results[["scenario", "model", "mean_test_macro_f1", "std_test_macro_f1"]].copy()
        comparison = comparison.set_index("model")
        comparison["phase1_mean"] = p1.loc[comparison.index, "cv_macro_f1_mean"]
        comparison["phase1_std"] = p1.loc[comparison.index, "cv_macro_f1_std"]
        comparison["phase2_mean"] = p2.loc[comparison.index, "macro_f1_mean"]
        comparison["phase2_std"] = p2.loc[comparison.index, "macro_f1_std"]
        comparison = comparison.rename(columns={"mean_test_macro_f1": "optimized_mean", "std_test_macro_f1": "optimized_std"}).reset_index()
        comparison_frames.append(comparison)
        save_comparison_chart(scenario, comparison)
        if not eligible.empty:
            print(f"  Selected by training CV tie-break: {selected_name}; one-SE set: {eligible.model.tolist()}")

        all_best_rows.extend(per_model_rows)

    # At this point both final model choices are fixed. Test access starts only now.
    final_results = {}
    final_comparison_rows = []
    for scenario, features in EXPERIMENTS.items():
        X_test = data.loc[test_idx, features]
        y_test = y.loc[test_idx]
        model_name = selections[scenario]["model"]
        pipeline = selected_models[scenario]
        metrics, report, matrix = evaluate_selected_on_test(pipeline, X_test, y_test)
        final_results[scenario] = {"model": model_name, "metrics": metrics,
                                   "classification_report": report,
                                   "confusion_matrix": {"class_order": list(CLASS_NAMES), "matrix": matrix}}
        scenario_dir = TUNING_DIR / scenario
        (scenario_dir / "final_test_metrics.json").write_text(json.dumps(final_results[scenario], indent=2), encoding="utf-8")
        pd.DataFrame([{"actual": actual, **{predicted: matrix[i][j] for j, predicted in enumerate(CLASS_NAMES)}}
                      for i, actual in enumerate(CLASS_NAMES)]).to_csv(scenario_dir / "confusion_matrix.csv", index=False)
        save_confusion_plot(scenario, model_name, matrix)
        final_comparison_rows.append({"scenario": scenario, "selected_model": model_name, **metrics})
        print(f"\nFinal test evaluation — {scenario}: {model_name}")
        print(pd.Series(metrics).round(4).to_string())

    results = pd.DataFrame(all_best_rows)
    comparison_all = pd.concat(comparison_frames, ignore_index=True)
    generalization = pd.DataFrame(generalization_rows)
    effects = pd.concat(effect_frames, ignore_index=True) if effect_frames else pd.DataFrame()
    results.to_csv(TUNING_DIR / "comparison" / "all_optimized_models.csv", index=False)
    comparison_all.to_csv(TUNING_DIR / "comparison" / "phase_comparison.csv", index=False)
    generalization.to_csv(TUNING_DIR / "comparison" / "generalization_comparison.csv", index=False)
    effects.to_csv(TUNING_DIR / "comparison" / "parameter_effects.csv", index=False)
    pd.DataFrame(final_comparison_rows).to_csv(TUNING_DIR / "comparison" / "selected_test_metrics.csv", index=False)
    (TUNING_DIR / "comparison" / "selected_models.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    phase2_test = {}
    for scenario, experiment in baseline["experiments"].items():
        phase2_test[scenario] = {
            "model": experiment["selected_model"],
            "macro_f1": experiment["test_metrics"]["macro_f1"],
            "dropout_recall": experiment["test_metrics"]["dropout_recall"],
            "enrolled_recall": experiment["classification_report"]["Enrolled"]["recall"],
        }
    report = make_report(results, selections, final_results, generalization, comparison_all, effects, phase2_test)
    (TUNING_DIR / "hyperparameter_optimization_report.md").write_text(report, encoding="utf-8")
    print(f"\nTuning outputs saved under {TUNING_DIR}")


def refresh_report() -> None:
    """Regenerate Markdown from saved artifacts without fitting/predicting."""
    baseline = json.loads((RESULTS_DIR / "metrics" / "experiment_results.json").read_text(encoding="utf-8"))
    results = pd.read_csv(TUNING_DIR / "comparison" / "all_optimized_models.csv")
    selections = json.loads((TUNING_DIR / "comparison" / "selected_models.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(TUNING_DIR / "comparison" / "phase_comparison.csv")
    generalization = pd.read_csv(TUNING_DIR / "comparison" / "generalization_comparison.csv")
    effects = pd.read_csv(TUNING_DIR / "comparison" / "parameter_effects.csv")
    final_results = {
        scenario: json.loads((TUNING_DIR / scenario / "final_test_metrics.json").read_text(encoding="utf-8"))
        for scenario in EXPERIMENTS
    }
    phase2_test = {}
    for scenario, experiment in baseline["experiments"].items():
        phase2_test[scenario] = {"model": experiment["selected_model"],
                                 "macro_f1": experiment["test_metrics"]["macro_f1"],
                                 "dropout_recall": experiment["test_metrics"]["dropout_recall"],
                                 "enrolled_recall": experiment["classification_report"]["Enrolled"]["recall"]}
    report = make_report(results, selections, final_results, generalization, comparison, effects, phase2_test)
    (TUNING_DIR / "hyperparameter_optimization_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    import sys
    if "--report-only" in sys.argv:
        refresh_report()
    else:
        run()
