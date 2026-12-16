"""POST /predict: classify wine samples with the served model."""

import time
import uuid
from typing import Annotated

from fastapi import APIRouter, Body, Depends

from api.dependencies import get_model_service, get_prediction_log
from api.model_service import ModelService, ServedModel
from api.schemas import (
    EXAMPLE_CLASS_0,
    EXAMPLE_CLASS_1,
    EXAMPLE_CLASS_2,
    MAX_BATCH_SIZE,
    ErrorResponse,
    ModelReference,
    Prediction,
    PredictionRequest,
    PredictionResponse,
)
from mlops_core.monitoring.prediction_log import PredictionLogWriter, prediction_records
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["prediction"])

REQUEST_EXAMPLES = {
    "single": {
        "summary": "One sample",
        "description": "A class 0 wine from the training data.",
        "value": {"instances": [EXAMPLE_CLASS_0]},
    },
    "batch": {
        "summary": "Batch of three samples",
        "description": "One wine of each class; predictions come back in the same order.",
        "value": {"instances": [EXAMPLE_CLASS_0, EXAMPLE_CLASS_1, EXAMPLE_CLASS_2]},
    },
    "invalid": {
        "summary": "Invalid input (returns 422)",
        "description": "A negative value and a missing field: the response lists every problem.",
        "value": {"instances": [{**{k: v for k, v in EXAMPLE_CLASS_0.items() if k != "proline"}, "alcohol": -1}]},
    },
}


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict wine classes",
    description=(
        f"Classifies 1 to {MAX_BATCH_SIZE} wine samples given as raw chemical measurements. Each prediction "
        "has the predicted class and the probability of every class. The response names the registered model "
        "version that produced it and a `request_id`; inputs and predictions are logged under that ID for "
        "monitoring (data and prediction drift).\n\n"
        "Every field is required, must be a finite number no lower than 0, and unknown fields are rejected; "
        "invalid input returns **422** with the location and reason of each error."
    ),
    responses={503: {"model": ErrorResponse, "description": "No model is loaded"}},
)
def predict(
    request: Annotated[PredictionRequest, Body(openapi_examples=REQUEST_EXAMPLES)],
    service: Annotated[ModelService, Depends(get_model_service)],
    prediction_log: Annotated[PredictionLogWriter | None, Depends(get_prediction_log)],
) -> PredictionResponse:
    served = service.get()
    started = time.perf_counter()
    rows = [instance.model_dump() for instance in request.instances]
    labels, probabilities = served.predict(rows)
    request_id = uuid.uuid4().hex
    logger.info(
        "Predicted %d sample(s) with %s version %s in %.1f ms (request %s)",
        len(labels), served.name, served.version, (time.perf_counter() - started) * 1000, request_id,
    )
    if prediction_log is not None:
        log_predictions(prediction_log, served, request_id, rows, labels, probabilities)
    return PredictionResponse(
        request_id=request_id,
        model=ModelReference(name=served.name, version=served.version, alias=served.alias),
        predictions=[
            Prediction(predicted_class=label, probabilities=probs)
            for label, probs in zip(labels, probabilities, strict=True)
        ],
    )


def log_predictions(
    prediction_log: PredictionLogWriter,
    served: ServedModel,
    request_id: str,
    rows: list[dict[str, float]],
    labels: list[int],
    probabilities: list[dict[str, float]],
) -> None:
    """Append the request to the prediction log; a logging failure never fails the prediction."""
    records = prediction_records(
        rows=rows, labels=labels, probabilities=probabilities, model_name=served.name,
        model_version=served.version, model_alias=served.alias, request_id=request_id,
    )
    try:
        prediction_log.write(records)
    except (OSError, ValueError) as exc:
        logger.warning("Prediction log not written for request %s: %s", request_id, exc)
