"""Data loading, validation, and reproducible split creation."""

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, RANDOM_STATE, TARGET, TEST_SIZE, validate_feature_definitions


def load_data(path=DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    frame.columns = frame.columns.str.strip()
    validate_feature_definitions(tuple(frame.columns))
    if frame[TARGET].isna().any():
        raise ValueError("Target contains missing values.")
    return frame


def make_split(y: pd.Series) -> tuple[pd.Index, pd.Index]:
    train_idx, test_idx = train_test_split(
        y.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return pd.Index(train_idx), pd.Index(test_idx)
