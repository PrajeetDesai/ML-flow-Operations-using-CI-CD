# syntax=docker/dockerfile:1
#
# MLflow tracking server and model registry, with the PostgreSQL driver.
# The official MLflow image has no PostgreSQL driver, so this image adds psycopg 3.
#
# Build (context: this folder):  docker build -t mlops-mlflow:3.18.1 docker/mlflow
# The backend store comes from MLFLOW_BACKEND_STORE_URI (see docker-compose.yml), never the command line.

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

LABEL org.opencontainers.image.title="mlops-mlflow" \
      org.opencontainers.image.description="MLflow tracking server and model registry with a PostgreSQL backend store"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_TELEMETRY=true

COPY requirements.txt /tmp/requirements.txt
RUN pip install --only-binary=:all: -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Run as a non-root user; /mlartifacts holds the artifacts the server stores and serves.
RUN useradd --create-home --uid 10001 --user-group mlflow \
    && mkdir -p /mlartifacts \
    && chown mlflow:mlflow /mlartifacts
USER mlflow
WORKDIR /home/mlflow

EXPOSE 5000

HEALTHCHECK --interval=15s --timeout=10s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=5)"

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--artifacts-destination", "/mlartifacts"]
