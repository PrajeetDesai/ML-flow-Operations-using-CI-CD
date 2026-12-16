"""Talking to the MLflow tracking server: a reachability check (shared by experiment logging and the
registry) and limits on how long MLflow's own HTTP requests may take."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import httpx

from mlops_core.tracking.errors import TrackingError

# Read by MLflow on every HTTP request it makes. MLflow's defaults: 120 s and 7 retries.
HTTP_TIMEOUT_VARIABLE = "MLFLOW_HTTP_REQUEST_TIMEOUT"
HTTP_MAX_RETRIES_VARIABLE = "MLFLOW_HTTP_REQUEST_MAX_RETRIES"


def check_tracking_server(tracking_uri: str, timeout: float = 5.0) -> None:
    """Fail fast when an HTTP tracking server is down (local sqlite:/file: URIs need no server)."""
    if not tracking_uri.startswith(("http://", "https://")):
        return
    url = f"{tracking_uri.rstrip('/')}/health"
    try:
        httpx.get(url, timeout=timeout).raise_for_status()
    except httpx.HTTPError as exc:
        raise TrackingError(
            f"MLflow tracking server is not reachable at {tracking_uri} ({exc}). "
            "Start it with: python scripts/start_mlflow_server.py"
        ) from exc


@contextmanager
def mlflow_http_limits(timeout: int, max_retries: int) -> Iterator[None]:
    """Bound MLflow's HTTP requests made inside the block: each one may wait at most ``timeout`` seconds
    for data, and is retried by MLflow at most ``max_retries`` times.

    MLflow's defaults (120 s, 7 retries with exponential backoff) let one stalled artifact download hold
    up a caller for minutes; callers with their own retry policy want a stall to fail fast instead.
    A value the user set in the environment wins. MLflow reads these variables from the process
    environment, so the limits apply to every thread while the block runs.
    """
    wanted = {HTTP_TIMEOUT_VARIABLE: str(timeout), HTTP_MAX_RETRIES_VARIABLE: str(max_retries)}
    applied = {name: value for name, value in wanted.items() if name not in os.environ}
    os.environ.update(applied)
    try:
        yield
    finally:
        for name in applied:
            os.environ.pop(name, None)
