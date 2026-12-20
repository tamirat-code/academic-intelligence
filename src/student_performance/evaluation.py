"""Held-out test metrics and detailed classification report."""

from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score

from .config import CLASS_NAMES


def evaluate_model(model, X_test, y_test) -> tuple[dict, dict]:
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
    }
    report = classification_report(
        y_test, predictions, labels=CLASS_NAMES, output_dict=True, zero_division=0
    )
    metrics.update(
        {
            "dropout_precision": float(report["Dropout"]["precision"]),
            "dropout_recall": float(report["Dropout"]["recall"]),
            "dropout_f1": float(report["Dropout"]["f1-score"]),
        }
    )
    return metrics, report
