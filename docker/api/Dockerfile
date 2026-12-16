# syntax=docker/dockerfile:1
#
# FastAPI service that serves the MLflow registry's champion model. The same image runs the training
# job (docker compose --profile train run --rm trainer), so training and serving share code and
# dependency versions.
#
# Build from the project root (the build context must be the project root; see .dockerignore):
#   docker build -f docker/api/Dockerfile -t mlops-api:0.1.0 .
#
# No model is baked into the image: at startup the API loads the champion from the MLflow server
# named by MLFLOW_TRACKING_URI.

ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------- build: dependencies in a virtualenv
FROM python:${PYTHON_VERSION}-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
COPY docker/api/requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install --only-binary=:all: -r /tmp/requirements.txt

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="mlops-api" \
      org.opencontainers.image.description="FastAPI service serving the MLflow registry's champion wine classifier"

# The project is run from source (PYTHONPATH), not installed, so configs/ is found relative to it.
# GIT_PYTHON_REFRESH: the image has no git, so MLflow records no commit (instead of warning about it).
# UVICORN_* variables configure the server; the container always listens on port 8080.
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src:/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet \
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=8080 \
    UVICORN_WORKERS=2

RUN useradd --create-home --uid 10001 --user-group app

WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY configs/ configs/
COPY src/ src/
COPY api/ api/
COPY scripts/run_ingestion.py scripts/run_preprocessing.py scripts/run_training.py \
     scripts/model_registry.py scripts/predict.py scripts/train_and_promote.py scripts/

# The code stays owned by root (read-only to the app user); only these output folders are writable.
# They exist in the image so the named volumes mounted on them start out owned by the app user
# (Docker creates a missing mount point as root). data/monitoring holds the API's prediction log.
RUN mkdir -p data/monitoring artifacts logs && chown -R app:app data artifacts logs
USER app

EXPOSE 8080

# Healthy = a model is loaded and predictions work (/health returns 503 otherwise).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"

CMD ["uvicorn", "api.main:create_app", "--factory", "--proxy-headers", "--no-server-header"]
