"""Run both prediction experiments and persist all artifacts."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from .config import EXPERIMENTS, RESULTS_DIR, TARGET
from .data import load_data, make_split
from .evaluation import evaluate_model
from .models import evaluate_candidates
from .visualization import save_confusion_plot, save_cv_plot


def run() -> None:
    data = load_data()
    y = data[TARGET]
    train_idx, test_idx = make_split(y)
    results_dir = RESULTS_DIR
    for subdir in ("metrics", "plots", "models"):
        (results_dir / subdir).mkdir(parents=True, exist_ok=True)

    summary = {
        "dataset_rows": len(data),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_index": train_idx.tolist(),
        "test_index": test_idx.tolist(),
        "split": {"test_size": 0.2, "random_state": 42, "stratified": True},
        "experiments": {},
    }
    all_test_rows = []
    for experiment, features in EXPERIMENTS.items():
        X = data.loc[:, features]
        X_train, X_test = X.loc[train_idx], X.loc[test_idx]
        y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        cv_rows, best = evaluate_candidates(X_train, y_train, features)
        cv_frame = pd.DataFrame(cv_rows).sort_values("cv_macro_f1_mean", ascending=False)
        cv_path = results_dir / "metrics" / f"{experiment}_cv_results.csv"
        cv_frame.to_csv(cv_path, index=False)
        save_cv_plot(cv_frame, results_dir / "plots" / f"{experiment}_cv_macro_f1.png")

        test_metrics, report = evaluate_model(best["pipeline"], X_test, y_test)
        model_path = results_dir / "models" / f"{experiment}_best_model.joblib"
        joblib.dump(best["pipeline"], model_path)
        save_confusion_plot(
            best["pipeline"], X_test, y_test,
            f"{experiment.replace('_', ' ').title()} — {best['name']}",
            results_dir / "plots" / f"{experiment}_confusion_matrix.png",
        )
        experiment_summary = {
            "feature_count": len(features),
            "features": list(features),
            "selected_model": best["name"],
            "selection_metric": "mean stratified 5-fold training CV macro F1",
            "selection_score": best["cv_macro_f1"],
            "test_metrics": test_metrics,
            "classification_report": report,
            "cv_results_file": str(cv_path.relative_to(results_dir)),
            "model_file": str(model_path.relative_to(results_dir)),
        }
        summary["experiments"][experiment] = experiment_summary
        all_test_rows.append({"experiment": experiment, "selected_model": best["name"], **test_metrics})
        print(f"\n{experiment}: {best['name']} (CV macro F1={best['cv_macro_f1']:.4f})")
        print(pd.Series(test_metrics).round(4).to_string())
        print("Dropout:", {key: round(test_metrics[f"dropout_{key}"], 4) for key in ("precision", "recall", "f1")})

    (results_dir / "metrics" / "experiment_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(all_test_rows).to_csv(results_dir / "metrics" / "test_metrics.csv", index=False)
    print(f"\nSaved results and artifacts under: {results_dir}")


if __name__ == "__main__":
    run()
