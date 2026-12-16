"""Model building, training, evaluation, selection and persistence."""

from mlops_core.models.evaluation import (
    METRIC_NAMES,
    EvaluationResult,
    cross_validate_classifier,
    evaluate_classifier,
)
from mlops_core.models.persistence import load_model, save_model
from mlops_core.models.registry import MODEL_CLASSES, build_model
from mlops_core.models.training import (
    CandidateResult,
    Selection,
    TrainingError,
    select_best_model,
    train_candidate,
)

__all__ = [
    "METRIC_NAMES",
    "MODEL_CLASSES",
    "CandidateResult",
    "EvaluationResult",
    "Selection",
    "TrainingError",
    "build_model",
    "cross_validate_classifier",
    "evaluate_classifier",
    "load_model",
    "save_model",
    "select_best_model",
    "train_candidate",
]
