"""Train/test splitting with data-leakage guards."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


class PreprocessingError(RuntimeError):
    """Raised when preprocessing cannot be completed."""


class DataLeakageError(PreprocessingError):
    """Raised when information from the test set could reach training."""


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def stratified_split(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    test_size: float,
    random_state: int,
    stratify: bool = True,
) -> SplitData:
    """Shuffle and split into train/test. With ``stratify`` the class proportions are preserved.

    The original row index is kept, so every row can be traced back to the raw file.
    """
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
            stratify=target if stratify else None,
        )
    except ValueError as exc:
        raise PreprocessingError(f"Could not split the data: {exc}") from exc
    return SplitData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def check_no_leakage(split: SplitData, target_column: str) -> dict[str, int | bool]:
    """Verify that train and test are fully separated before anything is fitted.

    Raises:
        DataLeakageError: The target is among the features, a row index is in both sets,
            or an identical feature row appears in both sets.
    """
    if target_column in split.X_train.columns or target_column in split.X_test.columns:
        raise DataLeakageError(f"Target column '{target_column}' is present in the features")

    shared_indices = split.X_train.index.intersection(split.X_test.index)
    if len(shared_indices):
        raise DataLeakageError(f"{len(shared_indices)} row(s) are in both train and test: {list(shared_indices[:5])}")

    shared_rows = pd.merge(split.X_train.drop_duplicates(), split.X_test.drop_duplicates(), how="inner")
    if len(shared_rows):
        raise DataLeakageError(f"{len(shared_rows)} identical feature row(s) appear in both train and test")

    return {"target_in_features": False, "shared_row_indices": 0, "shared_feature_rows": 0}


def class_distribution(labels: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in labels.value_counts().sort_index().items()}
