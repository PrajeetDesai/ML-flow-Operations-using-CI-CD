"""Save and load model objects (estimators, pipelines, preprocessors) with joblib."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)


def save_model(model: Any, path: str | Path) -> Path:
    """Serialize ``model`` to ``path``, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved model to %s", path)
    return path


def load_model(path: str | Path) -> Any:
    """Load a model saved with ``save_model``.

    joblib uses pickle: only load files from a trusted source.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model
