"""Check that the services are up and work together: PostgreSQL, MLflow and the API.

    PostgreSQL  connects with the .env credentials and reads the model registry tables MLflow keeps
                there (number of versions, which one is the champion).
    MLflow      the tracking server's /health.
    API         /health, then predicts the API's documented example batch (one wine of each class)
                and checks the version that answered is the champion recorded in PostgreSQL.

Works for the Docker Compose stack and for the services run directly on this machine. Reads
connection settings from .env / environment variables.

Usage (from the project root):
    python scripts/check_services.py
    python scripts/check_services.py --api-url http://<docker-host>:8080
    python scripts/check_services.py --skip-api        # before the API is started

Exit codes: 0 = everything works, 1 = at least one check failed.
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx
import psycopg

from mlops_core.config import AppConfig, get_config

EXPECTED_EXAMPLE_CLASSES = [0, 1, 2]  # the API's "batch" example holds one wine of each class


def report(ok: bool, service: str, message: str) -> bool:
    print(f"{'OK  ' if ok else 'FAIL'}  {service:<11} {message}", flush=True)
    return ok


def check_postgres(model_name: str) -> tuple[bool, str | None]:
    """Connect and read the registry; returns (ok, champion version)."""
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    dbname = os.getenv("POSTGRES_DB", "mlflow")
    target = f"{host}:{port}/{dbname}"
    try:
        with psycopg.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=os.getenv("POSTGRES_USER", "mlflow"),
            password=os.getenv("POSTGRES_PASSWORD", ""),
            connect_timeout=5,
        ) as connection:
            server_version = connection.execute("SHOW server_version").fetchone()[0]
            versions = connection.execute(
                "SELECT count(*) FROM model_versions WHERE name = %s", (model_name,)
            ).fetchone()[0]
            champion = connection.execute(
                "SELECT version FROM registered_model_aliases WHERE name = %s AND alias = 'champion'", (model_name,)
            ).fetchone()
    except psycopg.errors.UndefinedTable:
        return report(False, "PostgreSQL", f"{target}: connected, but MLflow has not created its tables yet"), None
    except psycopg.Error as exc:
        return report(False, "PostgreSQL", f"{target}: {str(exc).strip().splitlines()[0]}"), None
    champion_version = str(champion[0]) if champion else None
    report(
        True, "PostgreSQL",
        f"{target} (server {server_version}): {model_name} has {versions} version(s), "
        f"champion {champion_version or 'not set'}",
    )
    return True, champion_version


def check_mlflow(tracking_uri: str) -> bool:
    url = f"{tracking_uri.rstrip('/')}/health"
    try:
        httpx.get(url, timeout=10).raise_for_status()
    except httpx.HTTPError as exc:
        return report(False, "MLflow", f"{url}: {exc}")
    return report(True, "MLflow", url)


def check_api(api_url: str, champion: str | None) -> bool:
    base = api_url.rstrip("/")
    try:
        health = httpx.get(f"{base}/health", timeout=30)
        body = health.json()
        if health.status_code != 200:
            return report(False, "API", f"{base}/health: {health.status_code} {body.get('status')}: {body.get('detail')}")
        report(True, "API", f"{base}/health: serving version {body['model_version']}")

        spec = httpx.get(f"{base}/openapi.json", timeout=30).json()
        example = spec["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]["examples"]["batch"]
        response = httpx.post(f"{base}/predict", json=example["value"], timeout=60)
        response.raise_for_status()
        result = response.json()
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return report(False, "API", f"{base}: {exc}")

    predicted = [p["predicted_class"] for p in result["predictions"]]
    served = result["model"]["version"]
    ok = predicted == EXPECTED_EXAMPLE_CLASSES and (champion is None or served == champion)
    message = f"{base}/predict: classes {predicted} (expected {EXPECTED_EXAMPLE_CLASSES}) from version {served}"
    if champion is not None:
        message += f", champion in PostgreSQL: {champion}"
    return report(ok, "API", message)


def default_api_url(config: AppConfig) -> str:
    host = "127.0.0.1" if config.api.host in ("0.0.0.0", "::") else config.api.host
    return f"http://{host}:{config.api.port}"


def main(argv: list[str] | None = None) -> int:
    config = get_config()  # also loads .env into the environment
    parser = argparse.ArgumentParser(description="Check PostgreSQL, MLflow and the API.")
    parser.add_argument("--api-url", default=default_api_url(config), help="API base URL (default: %(default)s)")
    parser.add_argument("--skip-api", action="store_true", help="check only PostgreSQL and MLflow")
    args = parser.parse_args(argv)

    postgres_ok, champion = check_postgres(config.mlflow.registered_model_name)
    results = [postgres_ok, check_mlflow(config.mlflow.tracking_uri)]
    if not args.skip_api:
        results.append(check_api(args.api_url, champion))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
