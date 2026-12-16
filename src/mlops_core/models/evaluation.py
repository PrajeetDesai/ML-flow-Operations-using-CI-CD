"""Classification metrics, confusion matrices, classification reports and cross-validation.

Precision, recall and F1 are macro-averaged: every class counts equally, regardless of its size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

METRIC_NAMES = ("accuracy", "precision", "recall", "f1")
CV_SCORING = {"accuracy": "accuracy", "precision": "precision_macro", "recall": "recall_macro", "f1": "f1_macro"}
DECIMALS = 6


def _to_builtin(value: Any) -> Any:
    """Recursively convert numpy scalars so results serialize cleanly to JSON."""
    if isinstance(value, dict):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), DECIMALS)
    return value


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    labels: list[str]
    confusion_matrix: list[list[int]]  # rows = actual class, columns = predicted class
    classification_report: dict[str, Any]
    classification_report_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "labels": self.labels,
            "confusion_matrix": self.confusion_matrix,
            "classification_report": self.classification_report,
        }


def evaluate_classifier(model: ClassifierMixin, features: pd.DataFrame, labels: pd.Series) -> EvaluationResult:
    """Score a fitted classifier on a labelled dataset."""
    predictions = model.predict(features)
    classes = list(model.classes_)
    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1": f1_score(labels, predictions, average="macro", zero_division=0),
    }
    report = classification_report(labels, predictions, labels=classes, output_dict=True, zero_division=0)
    report_text = classification_report(labels, predictions, labels=classes, digits=4, zero_division=0)
    return EvaluationResult(
        metrics=_to_builtin(metrics),
        labels=[str(label) for label in classes],
        confusion_matrix=_to_builtin(confusion_matrix(labels, predictions, labels=classes).tolist()),
        classification_report=_to_builtin(report),
        classification_report_text=report_text,
    )


def cross_validate_classifier(
    estimator: ClassifierMixin,
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    folds: int,
    random_state: int,
) -> dict[str, dict[str, Any]]:
    """Stratified k-fold cross-validation; per metric: mean, std and the individual fold scores."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(estimator, features, labels, cv=splitter, scoring=CV_SCORING, error_score="raise")
    return {
        metric: _to_builtin(
            {
                "mean": np.mean(scores[f"test_{metric}"]),
                "std": np.std(scores[f"test_{metric}"]),
                "folds": scores[f"test_{metric}"].tolist(),
            }
        )
        for metric in METRIC_NAMES
    }
