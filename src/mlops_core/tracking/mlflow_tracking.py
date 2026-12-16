"""Experiment tracking with MLflow.

Every training execution becomes one parent run in the configured experiment:

* parent run   settings, data checksums, datasets, reports, the selected model's metrics and the
               deployable model, registered as a new version of ``registered_model_name`` that
               becomes the 'candidate' (see model_registry)
* nested runs  one per candidate model: hyperparameters, CV and test metrics, per-fold scores,
               confusion matrix, classification report and the candidate's model artifact
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # startup hint aimed at coding assistants

import mlflow
import mlflow.data
import mlflow.sklearn
import numpy
import pandas as pd
import scipy
import skops
import sklearn
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from mlops_core.config import MLflowConfig
from mlops_core.models.evaluation import METRIC_NAMES
from mlops_core.models.training import CandidateResult, Selection
from mlops_core.tracking.connection import check_tracking_server
from mlops_core.tracking.errors import TrackingError
from mlops_core.tracking.model_registry import ModelRegistry
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)

# Requirements of the logged scikit-learn models, pinned to the training environment. Declaring them
# avoids MLflow's slower requirement inference, which loads every model in a subprocess.
MODEL_PIP_REQUIREMENTS = [
    f"scikit-learn=={sklearn.__version__}",
    f"numpy=={numpy.__version__}",
    f"pandas=={pd.__version__}",
    f"scipy=={scipy.__version__}",
    f"skops=={skops.__version__}",
]

# Models are stored with skops rather than pickle: loading a skops file cannot run arbitrary code,
# and it refuses any type not explicitly trusted. These two are plain numpy/scikit-learn data
# structures: numpy.dtype holds the preprocessor's recorded column dtypes and
# sklearn.tree._tree.Tree holds each Random Forest tree.
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]
_MODEL_FORMAT = {
    "serialization_format": mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
    "skops_trusted_types": SKOPS_TRUSTED_TYPES,
    "pip_requirements": MODEL_PIP_REQUIREMENTS,
}


@dataclass(frozen=True)
class DatasetInput:
    frame: pd.DataFrame
    name: str
    source: str
    context: str  # "training" or "evaluation"


@dataclass(frozen=True)
class TrackingResult:
    tracking_uri: str
    experiment_id: str
    experiment_name: str
    run_id: str
    run_name: str
    run_url: str | None
    candidate_run_ids: dict[str, str]
    model_uri: str
    registered_model_name: str | None
    registered_model_version: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare_experiment(settings: MLflowConfig) -> str:
    """Point MLflow at the tracking server and make sure the experiment exists; returns its id."""
    check_tracking_server(settings.tracking_uri)
    mlflow.set_tracking_uri(settings.tracking_uri)
    client = MlflowClient(settings.tracking_uri)
    try:
        experiment = client.get_experiment_by_name(settings.experiment_name)
        if experiment is None:
            experiment_id = client.create_experiment(
                settings.experiment_name, artifact_location=settings.artifact_location
            )
            logger.info("Created MLflow experiment '%s' (id %s)", settings.experiment_name, experiment_id)
        elif experiment.lifecycle_stage == "deleted":
            raise TrackingError(
                f"MLflow experiment '{settings.experiment_name}' is deleted; restore it in the UI or "
                "set another mlflow.experiment_name"
            )
        else:
            experiment_id = experiment.experiment_id
        mlflow.set_experiment(experiment_id=experiment_id)
    except MlflowException as exc:
        raise TrackingError(f"Could not prepare MLflow experiment '{settings.experiment_name}': {exc}") from exc
    return experiment_id


@contextmanager
def _without_known_mlflow_noise() -> Iterator[None]:
    """Silence two MLflow warnings that do not apply here; every other warning still shows."""
    with warnings.catch_warnings():
        # MLflow registers its local-file dataset source twice, so any local path is "ambiguous"
        warnings.filterwarnings("ignore", message="The specified dataset source can be interpreted in multiple ways")
        # The integer columns are the predicted class labels (output schema), which are never missing
        warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column")
        yield


def _run_url(tracking_uri: str, experiment_id: str, run_id: str) -> str | None:
    if tracking_uri.startswith(("http://", "https://")):
        return f"{tracking_uri.rstrip('/')}/#/experiments/{experiment_id}/runs/{run_id}"
    return None


def _candidate_metrics(result: CandidateResult) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name in METRIC_NAMES:
        metrics[f"cv_{name}_mean"] = result.cross_validation[name]["mean"]
        metrics[f"cv_{name}_std"] = result.cross_validation[name]["std"]
        metrics[f"test_{name}"] = result.test.metrics[name]
    return metrics


def _log_candidate(
    name: str,
    result: CandidateResult,
    preprocessor: Any,
    *,
    selected: bool,
    signature: Any,
    input_example: pd.DataFrame,
) -> str:
    with mlflow.start_run(run_name=name, nested=True, tags={"candidate": name, "selected": str(selected).lower()}) as run:
        mlflow.log_params({key: str(value) for key, value in result.params.items()})
        mlflow.log_metrics(_candidate_metrics(result))
        for metric in METRIC_NAMES:
            for fold, score in enumerate(result.cross_validation[metric]["folds"]):
                mlflow.log_metric(f"cv_{metric}_fold", score, step=fold)
        mlflow.log_dict(
            {"labels": result.test.labels, "confusion_matrix": result.test.confusion_matrix},
            "evaluation/confusion_matrix.json",
        )
        mlflow.log_dict(result.test.classification_report, "evaluation/classification_report.json")
        mlflow.log_text(result.test.classification_report_text, "evaluation/classification_report.txt")
        mlflow.sklearn.log_model(
            Pipeline([("preprocessor", preprocessor), ("classifier", result.estimator)]),
            name="model",
            signature=signature,
            input_example=input_example,
            **_MODEL_FORMAT,
        )
        return run.info.run_id


def log_training_run(
    settings: MLflowConfig,
    *,
    run_name: str,
    params: Mapping[str, Any],
    tags: Mapping[str, str],
    description: str,
    candidates: Mapping[str, CandidateResult],
    selection: Selection,
    model: Pipeline,
    input_example: pd.DataFrame,
    datasets: Sequence[DatasetInput],
    target_column: str,
    artifacts: Sequence[Path],
) -> TrackingResult:
    """Log one training execution (parent run + nested candidate runs) and register the selected model.

    Raises:
        TrackingError: The server is unreachable or MLflow rejects a request.
    """
    experiment_id = prepare_experiment(settings)
    preprocessor = model.named_steps["preprocessor"]

    try:
        with (
            _without_known_mlflow_noise(),
            mlflow.start_run(run_name=run_name, tags=dict(tags), description=description) as parent,
        ):
            signature = infer_signature(input_example, model.predict(input_example))
            mlflow.log_params({key: str(value) for key, value in params.items()})
            for dataset in datasets:
                mlflow.log_input(
                    mlflow.data.from_pandas(
                        dataset.frame, source=dataset.source, name=dataset.name, targets=target_column
                    ),
                    context=dataset.context,
                )

            candidate_run_ids = {
                name: _log_candidate(
                    name, result, preprocessor,
                    selected=name == selection.best, signature=signature, input_example=input_example,
                )
                for name, result in candidates.items()
            }

            mlflow.log_metrics(_candidate_metrics(candidates[selection.best]))
            for path in artifacts:
                mlflow.log_artifact(str(path), artifact_path="reports")

            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=settings.registered_model_name,
                **_MODEL_FORMAT,
            )
            version = model_info.registered_model_version
            if settings.registered_model_name and version is not None:
                # Description, metrics and lineage tags, and the 'candidate' alias.
                ModelRegistry(settings, MlflowClient(settings.tracking_uri)).record_new_version(
                    str(version), description=selection.rationale
                )
            run_id = parent.info.run_id
    except MlflowException as exc:
        raise TrackingError(f"MLflow logging failed: {exc}") from exc

    result = TrackingResult(
        tracking_uri=settings.tracking_uri,
        experiment_id=experiment_id,
        experiment_name=settings.experiment_name,
        run_id=run_id,
        run_name=run_name,
        run_url=_run_url(settings.tracking_uri, experiment_id, run_id),
        candidate_run_ids=candidate_run_ids,
        model_uri=model_info.model_uri,
        registered_model_name=settings.registered_model_name if version is not None else None,
        registered_model_version=str(version) if version is not None else None,
    )
    logger.info(
        "MLflow run %s logged to experiment '%s'%s",
        run_id, settings.experiment_name,
        f"; registered {settings.registered_model_name} version {version}" if version is not None else "",
    )
    return result
