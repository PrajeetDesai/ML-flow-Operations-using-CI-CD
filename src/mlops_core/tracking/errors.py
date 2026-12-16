"""Tracking exceptions (kept free of MLflow imports so callers can catch them cheaply)."""


class TrackingError(RuntimeError):
    """Raised when the MLflow tracking server cannot be reached or a run cannot be logged."""


class RegistryLookupError(TrackingError):
    """The registry has no such registered model, version or alias (the server itself is fine)."""
