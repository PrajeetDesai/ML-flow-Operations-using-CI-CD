"""Train candidate classifiers, compare them and select the best one without touching the test set."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sklearn.base import ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlops_core.models.evaluation import EvaluationResult, cross_validate_classifier, evaluate_classifier
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)


class TrainingError(RuntimeError):
    """Raised when a model cannot be trained or evaluated."""


@dataclass(frozen=True)
class CandidateResult:
    name: str
    params: dict[str, Any]
    cross_validation: dict[str, dict[str, Any]]  # training-set CV: used for model selection
    test: EvaluationResult  # held-out test set: final, unbiased estimate (not used for selection)
    estimator: ClassifierMixin  # fitted on the full training set


@dataclass(frozen=True)
class Selection:
    best: str
    metric: str
    ranking: list[str]
    rationale: str
    close_call: bool = False  # winning margin is within the CV standard deviation


def train_candidate(
    name: str,
    estimator: ClassifierMixin,
    data: Any,
    *,
    cv_folds: int,
    random_state: int,
) -> CandidateResult:
    """Cross-validate on the training set, fit on the full training set, then score on the test set.

    ``data`` provides X_train, y_train, X_test and y_test (already preprocessed).
    """
    # The training data was standardized with statistics from the whole training set. Refitting a
    # StandardScaler inside every CV fold removes that information from the validation folds:
    # re-standardizing with fold-only statistics equals standardizing the raw fold rows directly.
    cv_estimator = Pipeline([("scale", StandardScaler()), ("classifier", clone(estimator))])
    try:
        cv_scores = cross_validate_classifier(
            cv_estimator, data.X_train, data.y_train, folds=cv_folds, random_state=random_state
        )
        fitted = clone(estimator).fit(data.X_train, data.y_train)
        test = evaluate_classifier(fitted, data.X_test, data.y_test)
    except (ValueError, TypeError) as exc:
        raise TrainingError(f"Training '{name}' failed: {exc}") from exc

    params = {key: value for key, value in fitted.get_params(deep=False).items()}
    return CandidateResult(name=name, params=params, cross_validation=cv_scores, test=test, estimator=fitted)


def select_best_model(results: Mapping[str, CandidateResult], metric: str) -> Selection:
    """Rank by mean CV score (higher is better); ties go to the lower std, then to the earlier candidate."""
    if not results:
        raise TrainingError("No candidate models to select from")
    order = list(results)

    def sort_key(name: str) -> tuple[float, float, int]:
        scores = results[name].cross_validation[metric]
        return (-scores["mean"], scores["std"], order.index(name))

    ranking = sorted(order, key=sort_key)
    best = ranking[0]
    best_scores = results[best].cross_validation[metric]
    summary = ", ".join(
        f"{name} {results[name].cross_validation[metric]['mean']:.4f} ± {results[name].cross_validation[metric]['std']:.4f}"
        for name in ranking
    )

    close_call = False
    if len(ranking) == 1:
        reason = "it is the only candidate"
    else:
        runner_up = results[ranking[1]].cross_validation[metric]
        if best_scores["mean"] > runner_up["mean"]:
            reason = f"it has the highest mean cross-validation {metric}"
        elif best_scores["std"] < runner_up["std"]:
            reason = f"it ties on mean cross-validation {metric} and is more stable across folds (lower std)"
        else:
            reason = "it ties on mean and std, and the simpler model listed first is preferred"
        gap = best_scores["mean"] - runner_up["mean"]
        close_call = gap < max(best_scores["std"], runner_up["std"])

    rationale = f"{best} selected because {reason} ({summary})."
    if close_call:
        rationale += (
            f" The gap to {ranking[1]} ({gap:.4f}) is smaller than the fold-to-fold standard deviation,"
            " so the models perform comparably on this data."
        )
    rationale += " The test set was not used for selection."
    return Selection(best=best, metric=metric, ranking=ranking, rationale=rationale, close_call=close_call)
