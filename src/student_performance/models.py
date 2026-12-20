"""Classifier definitions and training-only cross-validation."""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import CV_FOLDS, RANDOM_STATE
from .preprocessing import make_preprocessor


def classifier_definitions() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=1
        ),
        "Support Vector Machine": SVC(),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate_candidates(X_train, y_train, features: tuple[str, ...]) -> tuple[object, object]:
    """Return the CV table and best fitted training-only pipeline.

    Macro F1 is the selection metric. Every fold fits its own transformer
    because preprocessing is a step in each sklearn Pipeline.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(f1_score, average="macro", zero_division=0)
    rows = []
    best_name, best_score, best_pipeline = None, float("-inf"), None
    for name, estimator in classifier_definitions().items():
        pipeline = Pipeline(
            [("preprocessor", make_preprocessor(features)), ("classifier", estimator)]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"macro_f1": scorer},
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        )
        mean_score = float(scores["test_macro_f1"].mean())
        rows.append(
            {
                "model": name,
                "cv_macro_f1_mean": mean_score,
                "cv_macro_f1_std": float(scores["test_macro_f1"].std(ddof=1)),
                "cv_folds": CV_FOLDS,
            }
        )
        if mean_score > best_score:
            best_name, best_score, best_pipeline = name, mean_score, pipeline
    best_pipeline.fit(X_train, y_train)
    return rows, {"name": best_name, "pipeline": best_pipeline, "cv_macro_f1": best_score}
