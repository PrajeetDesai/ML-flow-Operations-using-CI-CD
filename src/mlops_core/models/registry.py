"""Candidate classifiers available to the training stage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

MODEL_CLASSES: dict[str, type[ClassifierMixin]] = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}

# Applied before the configured hyperparameters, which override them.
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"solver": "lbfgs", "max_iter": 1000},
    "random_forest": {"n_estimators": 300},
}


def build_model(name: str, params: Mapping[str, Any] | None = None, *, random_state: int) -> ClassifierMixin:
    """Create an unfitted classifier with a fixed ``random_state``.

    Raises:
        ValueError: Unknown model name or hyperparameter.
    """
    model_class = MODEL_CLASSES.get(name)
    if model_class is None:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODEL_CLASSES)}")

    model = model_class(random_state=random_state)
    try:
        model.set_params(**{**DEFAULT_PARAMS.get(name, {}), **(params or {})})
    except ValueError as exc:
        raise ValueError(f"Invalid hyperparameters for '{name}': {exc}") from exc
    return model
