"""GET /model-info: which registered model version is being served, and how good it is."""

from typing import Annotated

from fastapi import APIRouter, Depends

from api.dependencies import get_model_service
from api.model_service import ModelService
from api.schemas import ErrorResponse, ModelInfoResponse

router = APIRouter(tags=["model"])

PROMOTION_TAG_PREFIXES = ("promotion_", "promoted_")


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Served model details",
    description=(
        "Name, version and alias of the model being served, with its metrics, training lineage (SHA-256 of "
        "the data, preprocessor and model) and the registry's latest promotion decision. The API loads the "
        "champion at startup; restart it to serve a newly promoted version."
    ),
    responses={503: {"model": ErrorResponse, "description": "No model is loaded"}},
)
def model_info(service: Annotated[ModelService, Depends(get_model_service)]) -> ModelInfoResponse:
    served = service.get()
    info = served.info
    return ModelInfoResponse(
        name=served.name,
        version=served.version,
        alias=served.alias,
        uri=served.uri,
        model_type=info.model_type,
        description=info.description,
        created_at=info.created,
        loaded_at=served.loaded_at,
        training_run_id=info.run_id,
        features=served.features,
        classes=served.classes,
        metrics=info.metrics,
        lineage=info.lineage,
        promotion={key: value for key, value in sorted(info.tags.items()) if key.startswith(PROMOTION_TAG_PREFIXES)},
    )
