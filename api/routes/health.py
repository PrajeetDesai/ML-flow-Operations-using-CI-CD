"""GET /health: is the API up, and can it serve predictions?"""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from api.dependencies import get_app_config, get_model_service
from api.model_service import ModelService, ModelUnavailableError
from api.schemas import HealthResponse
from mlops_core import __version__
from mlops_core.config import AppConfig

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health",
    description=(
        "Returns **200** with `status: ok` when the champion model is loaded and predictions work, and "
        "**503** with `status: unavailable` and the reason (for example, the tracking server is down or "
        "no model has been promoted yet) when it is not. While no model is loaded, a call retries the load "
        "at most once per `api.model_loading.retry_interval_seconds` (30 seconds by default)."
    ),
    responses={503: {"model": HealthResponse, "description": "The API is up but no model is loaded"}},
)
def health(
    response: Response,
    config: Annotated[AppConfig, Depends(get_app_config)],
    service: Annotated[ModelService, Depends(get_model_service)],
) -> HealthResponse:
    try:
        served = service.get()
    except ModelUnavailableError as exc:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="unavailable", project=config.project.name, version=__version__, model_loaded=False, detail=str(exc)
        )
    return HealthResponse(
        status="ok", project=config.project.name, version=__version__, model_loaded=True, model_version=served.version
    )
