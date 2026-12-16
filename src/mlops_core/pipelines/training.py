"""Training stage: processed data -> compare candidates with CV -> evaluate on test -> save the best model.

Run from the project root (after ingestion and preprocessing):
    python scripts/run_training.py [--config configs/config.yaml]

Data-leakage safeguards:
    * Only the preprocessing outputs are used, after checking their recorded checksums and that the
      train and test source rows do not overlap.
    * Models are compared with stratified k-fold cross-validation on the training set only, and
      scaling is refit inside every fold.
    * The test set is used once per model for the final evaluation and never for choosing a model.

Reproducibility: ``training.random_state`` seeds every model and the CV folds, the solver is pinned,
and the outputs contain no timestamps, so a rerun produces identical metrics and model files.

Outputs:
    artifacts/models/model.joblib                 fitted preprocessor + best classifier (accepts raw features)
    artifacts/reports/training/metrics.json       CV and test metrics, confusion matrices, reports, selection
    artifacts/reports/training/scores.json        headline scores only (the DVC metrics file)
    artifacts/reports/training/model_comparison.md  readable comparison report
    artifacts/reports/training/mlflow_run.json    MLflow run id, URL and registered model version of the run
                                                  that produced model.joblib ({"tracked": false} without MLflow)

Experiment tracking (``mlflow.enabled``): the tracking server is checked before training starts;
afterwards the run, every candidate, the metrics, reports and the model are logged to MLflow and
the selected model is registered as a new version. Use --no-mlflow to train without tracking.

Exit codes: 0 = success, 1 = processed data missing, changed or leaking, 2 = configuration or training
error, 3 = experiment tracking failed (MLflow server unreachable or logging rejected).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from sklearn.pipeline import Pipeline

from mlops_core.config import AppConfig
from mlops_core.data.io import file_sha256
from mlops_core.data.validation import DataValidationError
from mlops_core.models.persistence import save_model
from mlops_core.models.registry import build_model
from mlops_core.models.report import render_training_report
from mlops_core.models.training import CandidateResult, Selection, TrainingError, select_best_model, train_candidate
from mlops_core.pipelines.common import library_versions, load_stage_config, parse_stage_args
from mlops_core.pipelines.preprocessing import ProcessedData, load_processed_data, processed_paths
from mlops_core.preprocessing import DataLeakageError
from mlops_core.tracking.errors import TrackingError
from mlops_core.utils.logger import get_logger
from mlops_core.utils.paths import display_path

if TYPE_CHECKING:
    from mlops_core.tracking.mlflow_tracking import TrackingResult

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_DATA_ERROR = 1
EXIT_ERROR = 2
EXIT_TRACKING_ERROR = 3

MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
SCORES_FILE = "scores.json"
REPORT_FILE = "model_comparison.md"
MLFLOW_RUN_FILE = "mlflow_run.json"  # run id/URL/model version; separate so metrics.json stays reproducible


@dataclass(frozen=True)
class TrainingPaths:
    model: Path
    metrics: Path
    scores: Path
    report: Path
    mlflow_run: Path


def training_paths(config: AppConfig) -> TrainingPaths:
    reports = config.paths.reports_dir / "training"
    return TrainingPaths(
        model=config.paths.models_dir / MODEL_FILE,
        metrics=reports / METRICS_FILE,
        scores=reports / SCORES_FILE,
        report=reports / REPORT_FILE,
        mlflow_run=reports / MLFLOW_RUN_FILE,
    )


@dataclass(frozen=True)
class TrainingOutput:
    paths: TrainingPaths
    candidates: dict[str, CandidateResult]
    selection: Selection
    model: Pipeline
    results: dict[str, Any]
    tracking: TrackingResult | None = None


def _build_results(
    config: AppConfig,
    data: ProcessedData,
    candidates: dict[str, CandidateResult],
    selection: Selection,
    paths: TrainingPaths,
) -> dict[str, Any]:
    settings = config.training
    outputs = data.metadata["outputs"]
    best = candidates[selection.best]
    return {
        "dataset": config.data.dataset_name,
        "selection": {
            "selected_model": selection.best,
            "metric": selection.metric,
            "averaging": "macro",
            "method": f"{settings.cv_folds}-fold stratified cross-validation on the training set",
            "ranking": selection.ranking,
            "close_call": selection.close_call,
            "rationale": selection.rationale,
        },
        "models": {
            name: {
                "params": result.params,
                "cross_validation": result.cross_validation,
                "test": result.test.to_dict(),
            }
            for name, result in candidates.items()
        },
        "model": {
            "file": display_path(paths.model),
            "sha256": file_sha256(paths.model),
            "name": selection.best,
            "steps": ["preprocessor", "classifier"],
            "input_features": list(data.X_train.columns),
            "classes": best.test.labels,
        },
        "data": {
            "train_file": outputs["train"]["file"],
            "train_sha256": outputs["train"]["sha256"],
            "test_file": outputs["test"]["file"],
            "test_sha256": outputs["test"]["sha256"],
            "preprocessor_file": outputs["preprocessor"]["file"],
            "preprocessor_sha256": outputs["preprocessor"]["sha256"],
            "train_rows": len(data.X_train),
            "test_rows": len(data.X_test),
            "target_column": data.metadata["target_column"],
        },
        "training": {
            "cv_folds": settings.cv_folds,
            "random_state": settings.random_state,
            "selection_metric": settings.selection_metric,
        },
        "leakage_checks": {
            "processed_files_match_recorded_checksums": True,
            "train_test_source_row_overlap": 0,
            "scaling_refit_inside_each_cv_fold": True,
            "test_set_used_for_selection": False,
        },
        "versions": library_versions(),
    }


def _build_scores(results: dict[str, Any]) -> dict[str, Any]:
    """The headline numbers from ``results``, small enough to compare in ``dvc metrics``/``dvc exp show``."""
    selected, metric = results["selection"]["selected_model"], results["selection"]["metric"]
    models = results["models"]
    return {
        "selected_model": selected,
        "test": models[selected]["test"]["metrics"],
        "cv": {name: scores["mean"] for name, scores in models[selected]["cross_validation"].items()},
        "candidates": {
            name: {
                f"cv_{metric}": details["cross_validation"][metric]["mean"],
                f"test_{metric}": details["test"]["metrics"][metric],
            }
            for name, details in models.items()
        },
    }


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def run_training(config: AppConfig) -> TrainingOutput:
    """Run the training stage.

    Raises:
        FileNotFoundError: Preprocessing outputs are missing (run preprocessing first).
        DataValidationError: Preprocessing outputs changed since they were written.
        DataLeakageError: The recorded train and test rows overlap.
        TrainingError: Invalid model configuration, a failed fit, or outputs cannot be written.
    """
    started = time.perf_counter()
    settings = config.training
    paths = training_paths(config)
    logger.info(
        "Training started: candidates=%s, selection by %d-fold CV %s (macro), random_state=%d",
        list(settings.models), settings.cv_folds, settings.selection_metric, settings.random_state,
    )

    if config.mlflow.enabled:
        # Fail before training if the run could not be recorded.
        from mlops_core.tracking.mlflow_tracking import prepare_experiment

        experiment_id = prepare_experiment(config.mlflow)
        logger.info(
            "MLflow tracking: %s, experiment '%s' (id %s)",
            config.mlflow.tracking_uri, config.mlflow.experiment_name, experiment_id,
        )

    data = load_processed_data(config)
    logger.info(
        "Loaded processed data (checksums verified): train=%d rows, test=%d rows, %d features",
        len(data.X_train), len(data.X_test), data.X_train.shape[1],
    )

    candidates: dict[str, CandidateResult] = {}
    for name, params in settings.models.items():
        try:
            estimator = build_model(name, params, random_state=settings.random_state)
        except ValueError as exc:
            raise TrainingError(str(exc)) from exc

        result = train_candidate(
            name, estimator, data, cv_folds=settings.cv_folds, random_state=settings.random_state
        )
        cv = result.cross_validation[settings.selection_metric]
        test = result.test.metrics
        logger.info(
            "%s: CV %s %.4f ± %.4f | test accuracy %.4f, precision %.4f, recall %.4f, f1 %.4f",
            name, settings.selection_metric, cv["mean"], cv["std"],
            test["accuracy"], test["precision"], test["recall"], test["f1"],
        )
        candidates[name] = result

    selection = select_best_model(candidates, settings.selection_metric)
    logger.info("Selection: %s", selection.rationale)

    # The deployable model takes raw feature values: fitted preprocessor + best classifier.
    model = Pipeline([("preprocessor", data.preprocessor), ("classifier", candidates[selection.best].estimator)])

    try:
        # A run record left by an earlier run would describe a different model.
        paths.mlflow_run.unlink(missing_ok=True)
        save_model(model, paths.model)
        results = _build_results(config, data, candidates, selection, paths)
        paths.metrics.parent.mkdir(parents=True, exist_ok=True)
        _write_json(paths.metrics, results)
        _write_json(paths.scores, _build_scores(results))
        paths.report.write_text(render_training_report(results), encoding="utf-8", newline="\n")
    except OSError as exc:
        raise TrainingError(f"Could not write training outputs: {exc}") from exc

    logger.info(
        "Outputs: %s, %s, %s, %s",
        display_path(paths.model), display_path(paths.metrics), display_path(paths.scores), display_path(paths.report),
    )

    tracking = None
    if config.mlflow.enabled:
        tracking = _log_to_mlflow(config, data, candidates, selection, model, results, paths)
        run_record = {"tracked": True, **tracking.to_dict()}
        logger.info("MLflow run: %s", tracking.run_url or tracking.run_id)
    else:
        run_record = {"tracked": False, "reason": "MLflow tracking was off (--no-mlflow or mlflow.enabled: false)"}
    try:
        _write_json(paths.mlflow_run, run_record)
    except OSError as exc:
        raise TrainingError(f"Could not write {paths.mlflow_run}: {exc}") from exc

    logger.info("Training finished in %.2fs: selected %s", time.perf_counter() - started, selection.best)
    return TrainingOutput(
        paths=paths, candidates=candidates, selection=selection, model=model, results=results, tracking=tracking
    )


def _input_example(data: ProcessedData, rows: int = 5) -> pd.DataFrame:
    """A few test rows in raw units (what the deployed model receives), rebuilt from the fitted scaler."""
    parameters = data.metadata["preprocessing"]["numeric_parameters"]
    scaled = data.X_test.head(rows)
    raw = pd.DataFrame(
        {name: scaled[name] * parameters[name]["scale"] + parameters[name]["mean"] for name in scaled.columns}
    )
    return raw.round(6).reset_index(drop=True)


def _log_to_mlflow(
    config: AppConfig,
    data: ProcessedData,
    candidates: dict[str, CandidateResult],
    selection: Selection,
    model: Pipeline,
    results: dict[str, Any],
    paths: TrainingPaths,
) -> TrackingResult:
    from mlops_core.tracking.mlflow_tracking import DatasetInput, log_training_run

    settings, metadata, dataset = config.training, data.metadata, config.data.dataset_name
    outputs, split = metadata["outputs"], metadata["split"]
    target = metadata["target_column"]
    artifacts = [paths.metrics, paths.report, processed_paths(config).metadata]
    if config.validation_report_path.is_file():
        artifacts.append(config.validation_report_path)

    return log_training_run(
        config.mlflow,
        run_name=f"{dataset}-training",
        params={
            "dataset": dataset,
            "candidates": ",".join(candidates),
            "selected_model": selection.best,
            "selection_metric": settings.selection_metric,
            "cv_folds": settings.cv_folds,
            "random_state": settings.random_state,
            "test_size": split["test_size"],
            "split_random_state": split["random_state"],
            "stratify": split["stratify"],
            "train_rows": len(data.X_train),
            "test_rows": len(data.X_test),
            "n_features": data.X_train.shape[1],
        },
        tags={
            "stage": "training",
            "dataset": dataset,
            "selected_model": selection.best,
            "selection_close_call": str(selection.close_call).lower(),
            "raw_data_sha256": metadata["input"]["sha256"],
            "train_sha256": outputs["train"]["sha256"],
            "test_sha256": outputs["test"]["sha256"],
            "preprocessor_sha256": outputs["preprocessor"]["sha256"],
            "model_sha256": results["model"]["sha256"],
            **{f"version.{name}": value for name, value in results["versions"].items()},
        },
        description=f"Selected **{selection.best}**. {selection.rationale}",
        candidates=candidates,
        selection=selection,
        model=model,
        input_example=_input_example(data),
        datasets=[
            DatasetInput(pd.concat([data.X_train, data.y_train], axis=1), f"{dataset}-train", outputs["train"]["file"], "training"),
            DatasetInput(pd.concat([data.X_test, data.y_test], axis=1), f"{dataset}-test", outputs["test"]["file"], "evaluation"),
        ],
        target_column=target,
        artifacts=artifacts,
    )


def _add_training_arguments(parser) -> None:
    parser.add_argument("--no-mlflow", action="store_true", help="train without logging to MLflow")


def main(argv: list[str] | None = None) -> int:
    args = parse_stage_args("Train, compare and select classification models.", argv, _add_training_arguments)
    config = load_stage_config(args.config, "training.log")
    if config is None:
        return EXIT_ERROR
    if args.no_mlflow:
        config = config.model_copy(update={"mlflow": config.mlflow.model_copy(update={"enabled": False})})

    try:
        run_training(config)
    except (FileNotFoundError, DataValidationError, DataLeakageError) as exc:
        logger.error("Training stopped: %s", exc)
        return EXIT_DATA_ERROR
    except TrainingError as exc:
        logger.error("Training failed: %s", exc)
        return EXIT_ERROR
    except TrackingError as exc:
        logger.error("Experiment tracking failed: %s", exc)
        return EXIT_TRACKING_ERROR
    except Exception:
        logger.exception("Unexpected error during training")
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
