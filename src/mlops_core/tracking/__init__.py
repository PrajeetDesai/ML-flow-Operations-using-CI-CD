"""Experiment tracking and model registry (MLflow), and tracking-server helpers.

    mlflow_tracking  log training runs (parent + nested candidate runs) and register the model
    model_registry   version metadata, 'candidate'/'champion' aliases, promotion, loading for inference
    registry_cli     command line behind scripts/model_registry.py
    server           start the MLflow server on the PostgreSQL backend store
    connection       tracking-server reachability check
    errors           TrackingError, RegistryLookupError (no MLflow import)

MLflow is slow to import, so none of these modules are loaded with this package.
"""
