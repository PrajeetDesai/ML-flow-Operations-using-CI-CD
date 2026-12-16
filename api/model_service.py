"""The model the API serves: the registry's champion, loaded once and kept in memory.

Loading at startup:

* Temporary failures (tracking server unreachable, an artifact download failing or stalling) are
  retried a few times with exponential backoff (``api.model_loading``: 3 attempts, waiting 2 s then 4 s).
  Each MLflow HTTP request gives up after ``request_timeout_seconds`` without data, so a stalled
  download fails within seconds and is retried, instead of blocking for MLflow's default 120 s.
* Permanent failures (no champion yet, a model that does not fit the API) are not retried at once:
  retrying within seconds cannot fix them.
* Downloaded versions are kept in a verified local cache (``paths.model_cache_dir``), so restarting
  the API downloads nothing; only the registry lookup needs the tracking server.
* Before it is served, the model must take exactly the API's features and pass a self-check on known
  samples. A model that fails is never served.

If no model could be loaded, the API still starts, answers /health and /predict with 503 and the
reason (it never predicts without a verified model), and retries on a later request, at most once
per ``retry_interval_seconds``. A newly promoted champion is picked up when the API restarts.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from api.schemas import EXAMPLE_CLASS_0, EXAMPLE_CLASS_1, EXAMPLE_CLASS_2, FEATURE_NAMES
from mlops_core.config import MLflowConfig, ModelLoadingConfig
from mlops_core.tracking.connection import mlflow_http_limits
from mlops_core.tracking.errors import RegistryLookupError, TrackingError
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)

RETRY_INTERVAL_SECONDS = 30.0
SELF_CHECK_SAMPLES = (EXAMPLE_CLASS_0, EXAMPLE_CLASS_1, EXAMPLE_CLASS_2)


class ModelUnavailableError(RuntimeError):
    """No model is loaded, so predictions cannot be served."""


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to try loading at startup, and how long to wait between attempts."""

    attempts: int = 1
    initial_backoff: float = 2.0
    max_backoff: float = 30.0

    def delays(self) -> list[float]:
        """Wait before each attempt after the first: doubling from ``initial_backoff``, capped at ``max_backoff``."""
        return [min(self.initial_backoff * 2**index, self.max_backoff) for index in range(self.attempts - 1)]

    @classmethod
    def from_config(cls, loading: ModelLoadingConfig) -> RetryPolicy:
        return cls(loading.attempts, loading.initial_backoff_seconds, loading.max_backoff_seconds)


def is_transient(error: BaseException) -> bool:
    """Whether retrying within seconds could succeed: the tracking server is unreachable or busy, or a
    download failed or timed out. Not for a missing champion or registered model, an incompatible
    model, or an unexpected error such as a model file that cannot be read."""
    if isinstance(error, RegistryLookupError | ModelUnavailableError):
        return False
    return isinstance(error, TrackingError | OSError)  # OSError covers connection errors and timeouts


@dataclass(frozen=True)
class ServedModel:
    """A loaded registry version plus the metadata /model-info reports."""

    model: Any  # scikit-learn Pipeline (preprocessor + classifier) taking the raw feature columns
    name: str
    version: str
    alias: str | None
    uri: str
    info: Any  # mlops_core.tracking.model_registry.VersionInfo
    loaded_at: datetime

    @property
    def features(self) -> list[str]:
        return list(self.model.feature_names_in_)

    @property
    def classes(self) -> list[int]:
        return [int(label) for label in self.model.classes_]

    def predict(self, rows: list[dict[str, float]]) -> tuple[list[int], list[dict[str, float]]]:
        frame = pd.DataFrame(rows, columns=self.features)
        labels = self.model.predict(frame)
        probabilities = self.model.predict_proba(frame)
        names = [str(label) for label in self.classes]
        return (
            [int(label) for label in labels],
            [{name: round(float(p), 6) for name, p in zip(names, row, strict=True)} for row in probabilities],
        )


def check_compatible(model: Any) -> None:
    """The model must take exactly the API's input fields and offer class probabilities."""
    features = tuple(getattr(model, "feature_names_in_", ()))
    if set(features) != set(FEATURE_NAMES):
        raise ModelUnavailableError(
            f"Model expects features {list(features)}, but the API accepts {list(FEATURE_NAMES)}"
        )
    if not hasattr(model, "predict_proba"):
        raise ModelUnavailableError("Model does not provide class probabilities (predict_proba)")


def check_predictions(model: Any) -> None:
    """Self-check before serving: on known samples the model must return one of its classes for every
    row and finite class probabilities that sum to 1. Catches a model that loads but cannot predict."""
    frame = pd.DataFrame(list(SELF_CHECK_SAMPLES), columns=list(model.feature_names_in_))
    try:
        labels = list(model.predict(frame))
        probabilities = [[float(p) for p in row] for row in model.predict_proba(frame)]
    except Exception as exc:
        raise ModelUnavailableError(f"Model failed its self-check: prediction raised {type(exc).__name__}: {exc}") from exc
    classes = set(model.classes_.tolist())
    problems: list[str] = []
    if len(labels) != len(frame) or len(probabilities) != len(frame):
        problems.append(f"{len(labels)} labels and {len(probabilities)} probability rows for {len(frame)} samples")
    if any(label not in classes for label in labels):
        problems.append(f"predicted labels {labels} are not all among its classes {sorted(classes)}")
    for row in probabilities:
        if len(row) != len(classes) or not all(math.isfinite(p) and 0 <= p <= 1 for p in row) or not math.isclose(
            sum(row), 1.0, abs_tol=1e-6
        ):
            problems.append(f"invalid class probabilities {row}")
            break
    if problems:
        raise ModelUnavailableError(f"Model failed its self-check: {'; '.join(problems)}")


def champion_loader(
    settings: MLflowConfig,
    loading: ModelLoadingConfig | None = None,
    cache_dir: Path | None = None,
) -> Callable[[], ServedModel]:
    """Loader for the registry's champion on the configured tracking server.

    Each MLflow HTTP request is bounded by ``loading.request_timeout_seconds``; with ``cache_dir`` (and
    ``loading.cache``) a version is downloaded once and then loaded from the verified local copy.
    """
    loading = loading or ModelLoadingConfig()

    def load() -> ServedModel:
        from mlops_core.tracking.model_registry import CHAMPION, ModelRegistry  # MLflow is slow to import

        with mlflow_http_limits(loading.request_timeout_seconds, loading.http_max_retries):
            registry = ModelRegistry.connect(settings)
            loaded = registry.load(CHAMPION, cache_dir=cache_dir if loading.cache else None)
            check_compatible(loaded.model)
            check_predictions(loaded.model)
            info = registry.get(loaded.version)
        return ServedModel(
            model=loaded.model, name=loaded.name, version=loaded.version, alias=loaded.alias, uri=loaded.uri,
            info=info, loaded_at=datetime.now(timezone.utc),
        )

    return load


class ModelService:
    """Holds the served model; loads it on demand and remembers why loading failed.

    The loaded model is kept in memory and shared by all requests; it is replaced only by a restart.
    A lock makes sure only one thread loads at a time.
    """

    def __init__(
        self,
        loader: Callable[[], ServedModel],
        retry_interval: float = RETRY_INTERVAL_SECONDS,
        *,
        policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._loader = loader
        self._retry_interval = retry_interval
        self._policy = policy or RetryPolicy()
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._model: ServedModel | None = None
        self._error: str | None = "model not loaded yet"
        self._last_attempt: float | None = None

    @property
    def model(self) -> ServedModel | None:
        return self._model

    @property
    def error(self) -> str | None:
        return self._error

    def load(self) -> bool:
        """Load the model now, retrying temporary failures as the retry policy allows.

        Returns whether a model is available afterwards.
        """
        with self._lock:
            delays = self._policy.delays()
            for attempt in range(1, self._policy.attempts + 1):
                error = self._attempt()
                if error is None:
                    break
                if not is_transient(error):
                    logger.error("Model not loaded (permanent failure, not retried now): %s", self._error)
                    break
                if attempt == self._policy.attempts:
                    logger.error("Model not loaded after %d attempt(s): %s", attempt, self._error)
                    break
                delay = delays[attempt - 1]
                logger.warning(
                    "Model load attempt %d of %d failed: %s. Retrying in %.1f s",
                    attempt, self._policy.attempts, self._error, delay,
                )
                self._sleep(delay)
            self._last_attempt = self._clock()  # the retry interval counts from the end of the attempts
        return self._model is not None

    def get(self) -> ServedModel:
        """The served model; if none is loaded, retries once the retry interval has passed.

        Raises:
            ModelUnavailableError: No model is loaded (the message says why).
        """
        if self._model is None and self._retry_due():
            with self._lock:
                if self._model is None and self._retry_due():  # another request may have just retried
                    if self._attempt() is not None:
                        logger.error("Model not loaded: %s", self._error)
                    self._last_attempt = self._clock()
        if self._model is None:
            raise ModelUnavailableError(self._error or "model not loaded")
        return self._model

    def _retry_due(self) -> bool:
        return self._last_attempt is None or self._clock() - self._last_attempt >= self._retry_interval

    def _attempt(self) -> Exception | None:
        """One load attempt; returns the failure, if any (the API stays up and reports it)."""
        self._last_attempt = self._clock()  # concurrent requests do not start a second attempt
        try:
            model = self._loader()
        except Exception as exc:
            self._error = str(exc) or type(exc).__name__
            return exc
        self._model, self._error = model, None
        logger.info("Serving %s%s", model.uri, f" (alias '{model.alias}')" if model.alias else "")
        return None
