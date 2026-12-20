"""Phase 5 SHAP explanations for the fixed tuned models.

Explainers operate on the already-fitted pipeline transformer and classifier.
No model is fitted, tuned, calibrated, or evaluated on test rows in this module.
All new artifacts are written beneath results/explainability/.
"""

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn

from .config import CATEGORICAL_FEATURES, CLASS_NAMES, EXPERIMENTS, RESULTS_DIR, TARGET
from .data import load_data

EXPLAINABILITY_DIR = RESULTS_DIR / "explainability"
BACKGROUND_PER_CLASS = 20
EXPLAIN_PER_CLASS = 30
RANDOM_STATE = 42
ADDITIVITY_TOLERANCE = 5e-3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dense(array) -> np.ndarray:
    return array.toarray() if hasattr(array, "toarray") else np.asarray(array)


def normalize_shap_values(values, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Normalize SHAP's list/array multiclass forms to (rows, features, classes)."""
    if isinstance(values, list):
        result = np.stack([np.asarray(value) for value in values], axis=-1)
    else:
        result = np.asarray(values)
    if result.shape == (n_samples, n_classes, n_features):
        result = np.transpose(result, (0, 2, 1))
    if result.shape != (n_samples, n_features, n_classes):
        raise ValueError(f"Unexpected multiclass SHAP value shape {result.shape}")
    return result


def normalize_base_values(base_values, n_samples: int, n_classes: int) -> np.ndarray:
    base = np.asarray(base_values)
    if base.shape == (n_classes,):
        return np.broadcast_to(base, (n_samples, n_classes))
    if base.shape == (n_samples, n_classes):
        return base
    if base.shape == (n_classes, n_samples):
        return base.T
    raise ValueError(f"Unexpected SHAP base value shape {base.shape}")


def transformed_to_raw_mapping(preprocessor, features: tuple[str, ...]) -> tuple[list[str], list[str]]:
    categorical = [feature for feature in CATEGORICAL_FEATURES if feature in features]
    numeric = [feature for feature in features if feature not in categorical]
    numeric_names = list(preprocessor.named_transformers_["numeric"].get_feature_names_out())
    onehot = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    categorical_names = list(onehot.get_feature_names_out(categorical))
    transformed_names = numeric_names + categorical_names
    raw_mapping = numeric + [feature for feature, categories in zip(categorical, onehot.categories_)
                             for _ in categories]
    if len(transformed_names) != len(raw_mapping):
        raise ValueError("One-hot transformed feature mapping length mismatch")
    return transformed_names, raw_mapping


def aggregate_shap(shap_values: np.ndarray, raw_mapping: list[str], raw_features: tuple[str, ...]):
    n_rows, _, n_classes = shap_values.shape
    signed = np.zeros((n_rows, len(raw_features), n_classes), dtype=float)
    absolute = np.zeros_like(signed)
    for raw_index, feature in enumerate(raw_features):
        columns = [i for i, source_name in enumerate(raw_mapping) if source_name == feature]
        if not columns:
            raise ValueError(f"No transformed SHAP columns map to raw feature {feature!r}")
        signed[:, raw_index, :] = shap_values[:, columns, :].sum(axis=1)
        absolute[:, raw_index, :] = np.abs(shap_values[:, columns, :]).sum(axis=1)
    return signed, absolute


def choose_training_samples(y_train: pd.Series) -> tuple[list[int], list[int]]:
    """Disjoint deterministic class-stratified background/explanation rows."""
    rng = np.random.default_rng(RANDOM_STATE)
    background, explanation = [], []
    for class_name in CLASS_NAMES:
        class_indices = y_train.index[y_train == class_name].to_numpy()
        shuffled = rng.permutation(class_indices)
        needed = BACKGROUND_PER_CLASS + EXPLAIN_PER_CLASS
        if len(shuffled) < needed:
            raise ValueError(f"Not enough training rows for {class_name} explanations")
        background.extend(int(i) for i in shuffled[:BACKGROUND_PER_CLASS])
        explanation.extend(int(i) for i in shuffled[BACKGROUND_PER_CLASS:needed])
    return sorted(background), sorted(explanation)


def local_display_value(feature: str, value) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{feature} = {value:.3g}"
    return f"{feature} = {value}"


def save_global_plot(scenario: str, table: pd.DataFrame, class_name: str | None = None) -> None:
    if class_name is None:
        frame = (table.groupby("feature", as_index=False)["mean_abs_shap"].mean()
                 .sort_values("mean_abs_shap", ascending=False).head(15))
        title = f"{scenario.replace('_', ' ').title()}: global mean absolute SHAP"
        filename = f"{scenario}_global_shap.png"
    else:
        frame = table[table.class_name == class_name].sort_values("mean_abs_shap", ascending=False).head(15)
        title = f"{scenario.replace('_', ' ').title()}: {class_name} class SHAP importance"
        filename = f"{scenario}_{class_name.lower()}_shap.png"
    frame = frame.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(frame.feature, frame.mean_abs_shap, color="#3973ac")
    ax.set(xlabel="Mean absolute grouped SHAP value", title=title)
    fig.tight_layout()
    fig.savefig(EXPLAINABILITY_DIR / "plots" / filename, dpi=180)
    plt.close(fig)


def save_local_plot(scenario: str, class_name: str, sample_id: int, actual: str,
                    predicted: str, class_index: int, base: float, output: float,
                    raw_values: pd.Series, signed_values: np.ndarray, raw_features: tuple[str, ...],
                    output_space: str) -> None:
    importance = np.abs(signed_values)
    order = np.argsort(importance)[-12:]
    order = order[np.argsort(signed_values[order])]
    labels = [local_display_value(raw_features[i], raw_values[raw_features[i]]) for i in order]
    contributions = signed_values[order]
    colors = ["#c94c4c" if value > 0 else "#3973ac" for value in contributions]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(labels, contributions, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"SHAP contribution in {output_space} space")
    ax.set_title(f"{scenario.replace('_', ' ').title()} — training row {sample_id}\n"
                 f"Actual: {actual} | Predicted: {predicted} | Explained class: {class_name}\n"
                 f"Base {base:.4g} + contributions = output {output:.4g}")
    fig.tight_layout()
    fig.savefig(EXPLAINABILITY_DIR / "plots" / f"{scenario}_individual_{class_name.lower()}_{sample_id}.png", dpi=180)
    plt.close(fig)


def explain_scenario(scenario: str, features: tuple[str, ...], data: pd.DataFrame,
                     train_indices: list[int], selected: dict) -> dict:
    model_path = RESULTS_DIR / "tuning" / selected["model_path"]
    pipeline = joblib.load(model_path)
    if not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps:
        raise ValueError(f"Saved selected estimator is not a pipeline: {scenario}")
    if len(features) != (24 if scenario == "admission" else 30):
        raise ValueError(f"Unexpected feature count for {scenario}")
    if any("2nd sem" in feature.lower() for feature in features):
        raise ValueError("Second-semester input detected")

    train_idx = pd.Index(train_indices)
    X_train = data.loc[train_idx, features]
    y_train = data.loc[train_idx, TARGET]
    background_ids, explain_ids = choose_training_samples(y_train)
    if set(background_ids) & set(explain_ids) or not set(background_ids + explain_ids).issubset(set(train_idx)):
        raise ValueError("Explanation rows are not disjoint training-only samples")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    background = dense(preprocessor.transform(data.loc[background_ids, features]))
    explained_raw = data.loc[explain_ids, features]
    explained = dense(preprocessor.transform(explained_raw))
    transformed_names, raw_mapping = transformed_to_raw_mapping(preprocessor, features)
    if explained.shape[1] != len(transformed_names):
        raise ValueError("Transformed feature-name count does not match pipeline output")

    if type(classifier).__name__ == "RandomForestClassifier":
        explainer_name = "shap.TreeExplainer"
        output_space = "class probability"
        explainer = shap.TreeExplainer(
            classifier, data=background, feature_perturbation="interventional",
            model_output="probability", feature_names=transformed_names,
        )
        expected_outputs = classifier.predict_proba(explained)
    elif type(classifier).__name__ == "LogisticRegression":
        explainer_name = "shap.LinearExplainer"
        output_space = "multiclass decision score (logit/margin)"
        masker = shap.maskers.Independent(background)
        explainer = shap.LinearExplainer(classifier, masker, feature_names=transformed_names)
        expected_outputs = classifier.decision_function(explained)
    else:
        raise TypeError(f"No selected-model explainer configured for {type(classifier).__name__}")

    explanation = explainer(explained)
    shap_values = normalize_shap_values(explanation.values, len(explain_ids), len(transformed_names), len(CLASS_NAMES))
    base_values = normalize_base_values(explanation.base_values, len(explain_ids), len(CLASS_NAMES))
    residuals = base_values + shap_values.sum(axis=1) - expected_outputs
    max_additivity_error = float(np.max(np.abs(residuals)))
    if max_additivity_error > ADDITIVITY_TOLERANCE:
        raise ValueError(f"SHAP additivity check failed for {scenario}: max residual {max_additivity_error}")

    grouped_signed, grouped_absolute = aggregate_shap(shap_values, raw_mapping, features)
    sample_predictions = classifier.predict(explained)
    probability_values = classifier.predict_proba(explained)
    sample_frame = pd.DataFrame({"sample_id": explain_ids,
                                 "actual": data.loc[explain_ids, TARGET].to_numpy(),
                                 "predicted": sample_predictions,
                                 "max_class_probability": probability_values.max(axis=1)})
    for class_i, class_name in enumerate(CLASS_NAMES):
        sample_frame[f"probability_{class_name.lower()}"] = probability_values[:, class_i]

    global_rows, transformed_rows, shap_long_rows = [], [], []
    for class_i, class_name in enumerate(CLASS_NAMES):
        for feature_i, feature in enumerate(features):
            global_rows.append({
                "scenario": scenario, "class_name": class_name, "feature": feature,
                "mean_abs_shap": float(grouped_absolute[:, feature_i, class_i].mean()),
                "mean_signed_shap": float(grouped_signed[:, feature_i, class_i].mean()),
                "output_space": output_space,
                "rank": int(np.argsort(-grouped_absolute[:, :, class_i].mean(axis=0)).tolist().index(feature_i) + 1),
            })
        for transformed_i, transformed_feature in enumerate(transformed_names):
            transformed_rows.append({
                "scenario": scenario, "class_name": class_name, "transformed_feature": transformed_feature,
                "raw_feature": raw_mapping[transformed_i],
                "mean_abs_shap": float(np.abs(shap_values[:, transformed_i, class_i]).mean()),
                "mean_signed_shap": float(shap_values[:, transformed_i, class_i].mean()),
                "output_space": output_space,
            })
        for row_i, sample_id in enumerate(explain_ids):
            for feature_i, feature in enumerate(features):
                shap_long_rows.append({
                    "scenario": scenario, "sample_id": sample_id,
                    "actual": data.at[sample_id, TARGET], "predicted": sample_predictions[row_i],
                    "explained_class": class_name, "feature": feature,
                    "feature_value": data.at[sample_id, feature],
                    "shap_value": grouped_signed[row_i, feature_i, class_i],
                    "mean_abs_contribution_component": grouped_absolute[row_i, feature_i, class_i],
                    "base_value": base_values[row_i, class_i],
                    "model_output": expected_outputs[row_i, class_i],
                    "output_space": output_space,
                })

    global_table = pd.DataFrame(global_rows)
    overall = (global_table.groupby(["scenario", "feature"], as_index=False)
               .agg(mean_abs_shap=("mean_abs_shap", "mean"),
                    mean_signed_shap_across_classes=("mean_signed_shap", "mean")))
    overall["rank"] = overall.groupby("scenario")["mean_abs_shap"].rank(method="dense", ascending=False).astype(int)

    output_dir = EXPLAINABILITY_DIR / scenario
    output_dir.mkdir(parents=True, exist_ok=True)
    global_table.to_csv(output_dir / "class_feature_importance.csv", index=False)
    overall.sort_values("mean_abs_shap", ascending=False).to_csv(output_dir / "global_feature_importance.csv", index=False)
    pd.DataFrame(transformed_rows).to_csv(output_dir / "transformed_onehot_importance.csv", index=False)
    sample_frame.to_csv(output_dir / "explained_training_samples.csv", index=False)
    pd.DataFrame(shap_long_rows).to_csv(output_dir / "grouped_shap_values.csv", index=False)

    for class_name in CLASS_NAMES:
        save_global_plot(scenario, global_table, class_name)
    save_global_plot(scenario, global_table)

    local_examples = []
    for class_name in CLASS_NAMES:
        candidates = sample_frame[(sample_frame.actual == class_name) & (sample_frame.predicted == class_name)]
        if candidates.empty:
            candidates = sample_frame[sample_frame.actual == class_name]
        selected_sample = candidates.sort_values("sample_id").iloc[0]
        sample_id = int(selected_sample.sample_id)
        row_pos = explain_ids.index(sample_id)
        class_i = CLASS_NAMES.index(class_name)
        signed = grouped_signed[row_pos, :, class_i]
        save_local_plot(scenario, class_name, sample_id, selected_sample.actual,
                        selected_sample.predicted, class_i, float(base_values[row_pos, class_i]),
                        float(expected_outputs[row_pos, class_i]), data.loc[sample_id, features],
                        signed, features, output_space)
        local = pd.DataFrame({"feature": features, "feature_value": data.loc[sample_id, features].to_numpy(),
                              "shap_value": signed, "mean_abs_contribution_component": grouped_absolute[row_pos, :, class_i]})
        local["abs_shap"] = local.shap_value.abs()
        local = local.sort_values("abs_shap", ascending=False)
        for rank, item in enumerate(local.itertuples(), start=1):
            local_examples.append({
                "scenario": scenario, "sample_id": sample_id,
                "actual": selected_sample.actual, "predicted": selected_sample.predicted,
                "explained_class": class_name, "rank": rank, "feature": item.feature,
                "feature_value": item.feature_value, "shap_value": item.shap_value,
                "base_value": float(base_values[row_pos, class_i]),
                "model_output": float(expected_outputs[row_pos, class_i]),
                "output_space": output_space,
            })

    pd.DataFrame(local_examples).to_csv(output_dir / "individual_explanations.csv", index=False)
    return {
        "scenario": scenario, "selected_model": selected["model"],
        "selected_model_path": str(model_path.relative_to(RESULTS_DIR)),
        "selected_model_sha256": sha256(model_path), "explainer": explainer_name,
        "output_space": output_space, "raw_feature_count": len(features),
        "transformed_feature_count": len(transformed_names),
        "class_order": list(CLASS_NAMES), "background_indices": background_ids,
        "explained_training_indices": explain_ids,
        "background_rows": len(background_ids), "explained_training_rows": len(explain_ids),
        "max_additivity_residual": max_additivity_error,
        "additivity_tolerance": ADDITIVITY_TOLERANCE,
        "second_semester_features": [],
        "explanation_output_files": [
            f"{scenario}/global_feature_importance.csv",
            f"{scenario}/class_feature_importance.csv",
            f"{scenario}/transformed_onehot_importance.csv",
            f"{scenario}/grouped_shap_values.csv",
            f"{scenario}/individual_explanations.csv",
        ],
    }


def make_report(results: dict, metadata: dict, cross_scenario: pd.DataFrame) -> str:
    lines = [
        "# Phase 5: Model Explainability", "",
        "## Objective and scope", "",
        "This analysis explains the fixed Phase 3 tuned Admission Random Forest and First-Semester Logistic Regression. It loads the saved fitted sklearn pipelines without fitting, retuning, recalibrating, or using test rows. The background and explanation samples are disjoint examples drawn only from the Phase 1 training partition. SHAP values describe how model outputs vary relative to the selected background; they do not identify causal effects.", "",
        "## Model and explainer choices", "",
        "| Scenario | Saved model | Explainer | Output explained | Raw / transformed features | Background / explained rows | Max additivity residual |", "|---|---|---|---|---:|---:|---:|",
    ]
    for scenario, result in results.items():
        lines.append(f"| {scenario} | {result['selected_model']} | {result['explainer']} | {result['output_space']} | {result['raw_feature_count']} / {result['transformed_feature_count']} | {result['background_rows']} / {result['explained_training_rows']} | {result['max_additivity_residual']:.2e} |")
    lines += ["", "TreeExplainer is appropriate for the fitted Random Forest and was configured with an interventional training background and probability output. LinearExplainer is appropriate for Logistic Regression; its additive explanations are in the classifier's multiclass decision-score (logit/margin) space. The separate output units mean raw SHAP magnitudes should not be compared directly across these models. Feature rankings and patterns are compared descriptively.", ""]

    for scenario in EXPERIMENTS:
        global_table = pd.read_csv(EXPLAINABILITY_DIR / scenario / "global_feature_importance.csv")
        class_table = pd.read_csv(EXPLAINABILITY_DIR / scenario / "class_feature_importance.csv")
        lines += [f"## {scenario.replace('_', ' ').title()} global explanations", "",
                  "Mean absolute grouped SHAP values sum absolute contributions from one-hot columns back to their original raw feature before averaging. This avoids reporting every dummy as a separate input in the main global table.", "",
                  "| Rank | Raw feature | Mean absolute SHAP across classes |", "|---:|---|---:|"]
        for row in global_table.sort_values("rank").head(12).itertuples():
            lines.append(f"| {int(row.rank)} | {row.feature} | {row.mean_abs_shap:.6g} |")
        for class_name in CLASS_NAMES:
            top = class_table[class_table.class_name == class_name].sort_values("rank").head(5)
            lines += ["", f"### {class_name}", "", "Top features by class-specific mean absolute SHAP:"]
            for row in top.itertuples():
                lines.append(f"- {row.feature}: {row.mean_abs_shap:.6g}")
        lines.append("")

    lines += ["## Cross-scenario comparison", "", "The two models share 24 admission-time inputs. The first-semester model adds six semester features. The table compares ranks from each model's own mean absolute attribution; raw magnitude differences are not compared because one explanation is in probability space and the other in decision-score space.", "", "| Feature | Admission rank | First-semester rank | First-semester-only input |", "|---|---:|---:|---|"]
    for row in cross_scenario.sort_values("admission_rank").head(15).itertuples():
        lines.append(f"| {row.feature} | {row.admission_rank if pd.notna(row.admission_rank) else '—'} | {row.first_semester_rank if pd.notna(row.first_semester_rank) else '—'} | {'Yes' if row.first_semester_only else 'No'} |")
    lines += ["", "First-semester features can be highly relied upon by the later prediction model, but this is an association within the fitted predictor. It does not show that changing a student's course load or grades would change the eventual outcome.", ""]

    lines += ["## Individual training-example explanations", "", "One training row per true class is shown for each model. The plots identify the row index, actual and predicted class, explained class output, and top grouped feature contributions. These are training examples selected deterministically from the explanation sample, not test examples.", "", "Individual plot files use the pattern `{scenario}_individual_{class}_{row_id}.png`; complete grouped attributions are saved in each scenario's `individual_explanations.csv` and `grouped_shap_values.csv`.", ""]
    for scenario, result in results.items():
        lines.append(f"**{scenario}:** explanation sample contains training indices {min(result['explained_training_indices'])}–{max(result['explained_training_indices'])}; exact sampled row IDs and per-class selected examples are in the scenario CSV and metadata.")
    lines += ["", "## Limitations and interpretation cautions", "", "- Correlated and redundant inputs can share or redistribute SHAP credit. One-hot dummy columns are dependent; their grouped sum is useful for a raw-feature view but does not remove dependence assumptions. Interventional masking can create combinations that are rare or impossible in the observed data.\n- The Random Forest explainer uses a sampled background; results depend on that reference distribution and the subset of rows explained.\n- Logistic Regression explanations are additive in decision-score space, not probability points. Multiclass margins should not be described as direct probability changes.\n- Global mean absolute SHAP is model reliance for these sampled rows, not a causal effect, intervention target, or universal ranking. Sign means the feature contribution moves that class output up or down relative to the explainer baseline.\n- Model-agnostic explainers such as Kernel/Permutation SHAP can work on the full pipeline but require many model evaluations and have the same feature-dependence concerns. Model-specific Tree/Linear explainers are more computationally efficient here, but still depend on representation and background assumptions.\n- Explanations are based on training records, and hyperparameters were selected using training CV. They are descriptive of the fitted models, not independent validation of explanation faithfulness or fairness.\n- No test records, second-semester fields, retraining, or hyperparameter changes were used.", ""]
    lines += ["## Reproducibility and audit", "", f"SHAP version: {metadata['shap_version']}; scikit-learn version: {metadata['sklearn_version']}; random seed: {metadata['random_state']}. Background size: {metadata['background_per_class']} per target class; explanation size: {metadata['explain_per_class']} per target class. Selected model hashes and exact row indices are saved in `reproducibility_metadata.json`.", "", "Additivity was checked against Random Forest class probabilities and Logistic Regression decision scores. Maximum residuals are listed above and in metadata. Model files were loaded from `results/tuning/`; this phase did not modify those model artifacts.", "", "## Files", "", "All explainability tables, plots, sampled row details, and audit metadata are under `results/explainability/`.", ""]
    return "\n".join(lines)


def run() -> None:
    for folder in ("plots", "analysis"):
        (EXPLAINABILITY_DIR / folder).mkdir(parents=True, exist_ok=True)
    for scenario in EXPERIMENTS:
        (EXPLAINABILITY_DIR / scenario).mkdir(parents=True, exist_ok=True)

    dataset = load_data()
    baseline = json.loads((RESULTS_DIR / "metrics" / "experiment_results.json").read_text(encoding="utf-8"))
    selected = json.loads((RESULTS_DIR / "tuning" / "comparison" / "selected_models.json").read_text(encoding="utf-8"))
    train_indices = baseline["train_index"]
    results = {}
    for scenario, features in EXPERIMENTS.items():
        print(f"Explaining saved {selected[scenario]['model']} pipeline for {scenario}...", flush=True)
        results[scenario] = explain_scenario(scenario, features, dataset, train_indices, selected[scenario])

    cross = []
    admission = pd.read_csv(EXPLAINABILITY_DIR / "admission" / "global_feature_importance.csv").set_index("feature")
    semester = pd.read_csv(EXPLAINABILITY_DIR / "first_semester" / "global_feature_importance.csv").set_index("feature")
    for feature in sorted(set(admission.index) | set(semester.index)):
        cross.append({"feature": feature,
                      "admission_rank": admission.loc[feature, "rank"] if feature in admission.index else np.nan,
                      "first_semester_rank": semester.loc[feature, "rank"] if feature in semester.index else np.nan,
                      "first_semester_only": feature not in admission.index})
    cross_frame = pd.DataFrame(cross)
    cross_frame.to_csv(EXPLAINABILITY_DIR / "analysis" / "cross_scenario_rank_comparison.csv", index=False)
    metadata = {
        "shap_version": shap.__version__, "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "random_state": RANDOM_STATE, "background_per_class": BACKGROUND_PER_CLASS,
        "explain_per_class": EXPLAIN_PER_CLASS,
        "train_indices": train_indices, "train_test_split": {"test_size": 0.2, "stratified": True, "random_state": 42},
        "test_data_used": False, "model_retrained_or_retuned": False,
        "features_by_scenario": {scenario: list(features) for scenario, features in EXPERIMENTS.items()},
        "models": results,
        "explainers": {"RandomForestClassifier": "TreeExplainer, interventional, model_output=probability",
                       "LogisticRegression": "LinearExplainer, independent masker, decision-score output"},
    }
    (EXPLAINABILITY_DIR / "reproducibility_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = make_report(results, metadata, cross_frame)
    (EXPLAINABILITY_DIR / "explainability_report.md").write_text(report, encoding="utf-8")
    print(f"\nExplainability outputs saved under {EXPLAINABILITY_DIR}")


if __name__ == "__main__":
    run()
