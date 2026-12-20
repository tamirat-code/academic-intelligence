"""Project settings and explicit feature definitions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "data.csv"
RESULTS_DIR = ROOT / "results"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "Target"
CLASS_NAMES = ("Dropout", "Enrolled", "Graduate")

CATEGORICAL_FEATURES = (
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
)

ADMISSION_FEATURES = (
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)

FIRST_SEMESTER_FEATURES = (
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
)

EXPERIMENTS = {
    "admission": ADMISSION_FEATURES,
    "first_semester": ADMISSION_FEATURES + FIRST_SEMESTER_FEATURES,
}


def validate_feature_definitions(columns: list[str] | tuple[str, ...]) -> None:
    """Fail early if feature counts, columns, or temporal boundaries drift."""
    available = set(columns)
    expected = {
        "Target",
        *ADMISSION_FEATURES,
        *FIRST_SEMESTER_FEATURES,
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
    }
    missing = sorted(expected - available)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    if len(ADMISSION_FEATURES) != 24 or len(FIRST_SEMESTER_FEATURES) != 6:
        raise ValueError("Feature definition counts must remain 24 and 6.")
    for name, features in EXPERIMENTS.items():
        if len(features) != (24 if name == "admission" else 30):
            raise ValueError(f"Unexpected feature count for {name}.")
        if any("2nd sem" in feature for feature in features):
            raise ValueError(f"Second-semester feature included in {name}.")
    if not set(CATEGORICAL_FEATURES).issubset(ADMISSION_FEATURES):
        raise ValueError("Categorical features must belong to admission features.")
