"""Save compact plots for model comparison and final test performance."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from .config import CLASS_NAMES


def save_cv_plot(cv: pd.DataFrame, path) -> None:
    ordered = cv.sort_values("cv_macro_f1_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ordered["model"], ordered["cv_macro_f1_mean"], xerr=ordered["cv_macro_f1_std"], color="#3973ac")
    ax.set(xlabel="Stratified CV macro F1 (mean ± standard deviation)", title="Training set model selection")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_confusion_plot(model, X_test, y_test, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, labels=CLASS_NAMES, display_labels=CLASS_NAMES,
        cmap="Blues", values_format="d", ax=ax, colorbar=False,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
