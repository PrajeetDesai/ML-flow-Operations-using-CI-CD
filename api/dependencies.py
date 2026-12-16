"""Request dependencies shared by the routes."""

from __future__ import annotations

from fastapi import Request

from api.model_service import ModelService
from mlops_core.config import AppConfig
from mlops_core.monitoring.prediction_log import PredictionLogWriter


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_app_config(request: Request) -> AppConfig:
    return request.app.state.config


def get_prediction_log(request: Request) -> PredictionLogWriter | None:
    """Where predictions are logged for monitoring; None when monitoring.log_predictions is off."""
    return request.app.state.prediction_log
