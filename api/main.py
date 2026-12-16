"""FastAPI application serving the MLflow registry's champion model.

Run from the project root (the MLflow tracking server must be running):
    python -m api.main
or, with auto-reload while developing:
    uvicorn api.main:create_app --factory --reload --host 127.0.0.1 --port 8080

Interactive documentation: http://127.0.0.1:8080/docs (Swagger UI) and /redoc.

The app is built by ``create_app()`` (uvicorn's factory mode) rather than at import time, so importing
this module reads no config and touches no tracking server: tests build their own app with a test
config and model service.
"""

from __future__ import annotations

import math
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from api.model_service import ModelService, ModelUnavailableError, RetryPolicy, champion_loader
from api.routes import health, model, predict
from mlops_core import __version__
from mlops_core.config import AppConfig, get_config
from mlops_core.monitoring.prediction_log import PredictionLogWriter
from mlops_core.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)

API_LOG_FILE = "api.log"

DESCRIPTION = """
Serves the **champion** version of the wine classifier from the MLflow Model Registry.

* `GET /health`: is the API up and is a model loaded?
* `GET /model-info`: which registered version is served, with its metrics and lineage.
* `POST /predict`: classify 1 to 1000 wine samples (13 chemical measurements each).

Every prediction is appended to the prediction log (inputs, predicted class, probabilities, model
version), the input of monitoring: `python scripts/run_monitoring.py` compares it with the
training data using Evidently (data quality, data drift, prediction drift).

The champion is loaded once, at startup (temporary tracking-server failures are retried with
backoff) and kept in a verified local cache, so a restart does not download it again. After
promoting a new champion (`python scripts/model_registry.py promote`), restart the API to serve it.

Errors return JSON: **422** for invalid input (with the location of each problem),
**503** when no model is loaded, **500** for unexpected failures.
"""

OPENAPI_TAGS = [
    {"name": "health", "description": "Service and model availability."},
    {"name": "model", "description": "The registered model version being served."},
    {"name": "prediction", "description": "Wine class predictions."},
]


_NON_FINITE = {"nan": "NaN", "inf": "Infinity", "-inf": "-Infinity"}


def validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """FastAPI's list of validation errors, made safe to return as JSON.

    Each error keeps its location, type and message. The rejected value is echoed only when it is a single
    value (NaN and infinities as text, since JSON cannot encode them), never a whole sample or batch.
    """
    errors: list[dict[str, Any]] = []
    for error in exc.errors():
        error = dict(error)
        value = error.pop("input", None)
        if isinstance(value, float) and not math.isfinite(value):
            error["input"] = _NON_FINITE[str(value)]
        elif value is None or isinstance(value, str | int | float | bool):
            error["input"] = value
        errors.append(error)
    return jsonable_encoder(errors)


def create_app(
    config: AppConfig | None = None,
    model_service: ModelService | None = None,
    log_file: Path | None = None,
) -> FastAPI:
    """Build the API.

    With no arguments (how ``python -m api.main`` and uvicorn start it) it reads ``.env`` and
    configs/config.yaml, logs to ``logs/api.log`` and serves the champion from the configured tracking
    server. Tests pass their own config and model service.
    """
    if config is None:
        config = get_config()
        log_file = log_file or config.paths.logs_dir / API_LOG_FILE
    loading = config.api.model_loading
    service = model_service or ModelService(
        champion_loader(config.mlflow, loading, config.paths.model_cache_dir),
        retry_interval=loading.retry_interval_seconds,
        policy=RetryPolicy.from_config(loading),
    )
    prediction_log = PredictionLogWriter(config.paths.prediction_log_dir) if config.monitoring.log_predictions else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        configure_logging(config.logging.level, log_file)
        if log_file is not None:
            logger.info("Logging to %s", log_file)
        if prediction_log is not None:
            logger.info("Logging predictions to %s", prediction_log.directory)
        else:
            logger.info("Prediction logging is off (monitoring.log_predictions)")
        if service.model is None:
            await run_in_threadpool(service.load)  # failures are logged; /health reports them
        yield

    app = FastAPI(
        title=f"{config.project.name} API",
        version=__version__,
        description=DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.model_service = service
    app.state.prediction_log = prediction_log

    app.include_router(health.router)
    app.include_router(model.router)
    app.include_router(predict.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content={"detail": validation_errors(exc)}
        )

    @app.exception_handler(ModelUnavailableError)
    async def model_unavailable(request: Request, exc: ModelUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": f"No model is loaded: {exc}"}
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error; see the API log for details"},
        )

    return app


if __name__ == "__main__":
    import uvicorn

    settings = get_config().api
    uvicorn.run("api.main:create_app", factory=True, host=settings.host, port=settings.port)
