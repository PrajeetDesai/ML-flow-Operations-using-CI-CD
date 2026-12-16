"""Print, as JSON, the settings the native service scripts need (scripts/start_mlops.ps1).

The values are resolved exactly as the Python code resolves them: environment variables, then .env,
then configs/config.yaml. Secrets are never printed: the password is only checked for being set.

Exit codes: 0 settings valid, 2 configuration error (the reasons go to stderr).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any
from urllib.parse import urlparse

from mlops_core.config import PROJECT_ROOT, get_config
from mlops_core.tracking.server import build_backend_store_uri, workers_from_env

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALL_INTERFACES = {"0.0.0.0", "::"}


def _port(name: str, default: str, problems: list[str]) -> int:
    value = os.getenv(name, default).strip()
    if not value.isdigit() or not 1 <= int(value) <= 65535:
        problems.append(f"{name} must be a port number (1-65535), not {value!r}")
        return int(default)
    return int(value)


def collect() -> tuple[dict[str, Any], list[str]]:
    """The settings, plus every configuration problem found (empty when valid)."""
    problems: list[str] = []
    config = get_config()  # loads .env without overriding real environment variables

    try:
        build_backend_store_uri(os.environ)
    except ValueError as exc:
        problems.append(str(exc))
    try:
        workers = workers_from_env(os.environ)
    except ValueError as exc:
        problems.append(str(exc))
        workers = None

    mlflow_port = _port("MLFLOW_PORT", "5000", problems)
    postgres_port = _port("POSTGRES_PORT", "5432", problems)
    postgres_host = os.getenv("POSTGRES_HOST", "localhost").strip() or "localhost"

    tracking = urlparse(config.mlflow.tracking_uri)
    tracking_server = tracking.scheme in ("http", "https")
    mlflow_local = tracking_server and tracking.hostname in LOCAL_HOSTS
    if mlflow_local and (tracking.port or 80) != mlflow_port:
        problems.append(
            f"MLFLOW_TRACKING_URI ({config.mlflow.tracking_uri}) uses port {tracking.port}, "
            f"but the local server is started on MLFLOW_PORT {mlflow_port}"
        )

    api_host = config.api.host
    probe_host = "127.0.0.1" if api_host in ALL_INTERFACES or api_host == "localhost" else api_host
    settings: dict[str, Any] = {
        "project_root": str(PROJECT_ROOT),
        "logs_dir": str(config.paths.logs_dir),
        "postgres_host": postgres_host,
        "postgres_port": postgres_port,
        "postgres_local": postgres_host in LOCAL_HOSTS,
        "tracking_uri": config.mlflow.tracking_uri,
        "tracking_server": tracking_server,
        "mlflow_local": mlflow_local,
        "mlflow_port": mlflow_port,
        "mlflow_workers": workers,
        "mlflow_health_url": f"{config.mlflow.tracking_uri.rstrip('/')}/health" if tracking_server else None,
        "api_host": api_host,
        "api_port": config.api.port,
        "api_url": f"http://{probe_host}:{config.api.port}",
    }
    return settings, problems


def main() -> int:
    try:
        settings, problems = collect()
    except Exception as exc:  # an invalid config.yaml or .env value
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(settings))
    for problem in problems:
        print(f"Configuration error: {problem}", file=sys.stderr)
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
