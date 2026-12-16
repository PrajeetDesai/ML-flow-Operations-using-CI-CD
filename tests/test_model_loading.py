"""Loading the served model: retries with backoff, timeouts, the verified local cache and the self-check.

Temporary failures are simulated with stub loaders (and, for the timeout, a local HTTP server that stalls
mid-download); the cache is exercised with real versions from the throwaway SQLite registry in
conftest.py, never the real tracking server.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mlflow.artifacts
import numpy as np
import pandas as pd
import pytest
from conftest import MODEL_NAME, copy_tracking_store
from fastapi.testclient import TestClient
from mlflow.environment_variables import MLFLOW_HTTP_REQUEST_MAX_RETRIES, MLFLOW_HTTP_REQUEST_TIMEOUT
from mlflow.exceptions import MlflowException
from mlflow.store.artifact.http_artifact_repo import HttpArtifactRepository
from mlflow.tracking import MlflowClient

from api.main import create_app
from api.model_service import (
    ModelService,
    ModelUnavailableError,
    RetryPolicy,
    ServedModel,
    champion_loader,
    check_predictions,
    is_transient,
)
from api.schemas import EXAMPLE_CLASS_0, FEATURE_NAMES
from mlops_core.config import AppConfig, ModelLoadingConfig
from mlops_core.data import load_dataset
from mlops_core.tracking.connection import HTTP_MAX_RETRIES_VARIABLE, HTTP_TIMEOUT_VARIABLE, mlflow_http_limits
from mlops_core.tracking.errors import RegistryLookupError, TrackingError
from mlops_core.tracking.model_cache import MANIFEST, PARTIAL_PREFIX, CacheKey, ModelCache
from mlops_core.tracking.model_registry import CHAMPION, ModelRegistry, VersionInfo

DOWNLOAD_TIMED_OUT = (
    "Could not load models:/wine-classifier/5: The following failures occurred while downloading one or more "
    "artifacts: HTTPConnectionPool(host='127.0.0.1', port=5000): Read timed out."
)


class FakeClock:
    """Monotonic clock the test moves forward; ``sleep`` advances it instead of waiting."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class GoodModel:
    """Takes the API's features and returns valid labels and probabilities."""

    feature_names_in_ = np.array(FEATURE_NAMES, dtype=object)
    classes_ = np.array([0, 1, 2])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.array([index % 3 for index in range(len(frame))])

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.tile([0.2, 0.3, 0.5], (len(frame), 1))


def served(model: Any = None, version: str = "9") -> ServedModel:
    info = VersionInfo(
        name=MODEL_NAME, version=version, created=datetime.now(timezone.utc), run_id=None, aliases=(CHAMPION,),
        description="", tags={}, model_type=None, metrics={}, lineage={},
    )
    return ServedModel(
        model=model or GoodModel(), name=MODEL_NAME, version=version, alias=CHAMPION,
        uri=f"models:/{MODEL_NAME}/{version}", info=info, loaded_at=datetime.now(timezone.utc),
    )


def scripted_loader(*outcomes: Exception | ServedModel) -> tuple[Callable[[], ServedModel], list[int]]:
    """Loader that raises or returns the given outcomes in order (the last one repeats)."""
    calls: list[int] = []

    def load() -> ServedModel:
        outcome = outcomes[min(len(calls), len(outcomes) - 1)]
        calls.append(1)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return load, calls


def service_with(loader: Callable[[], ServedModel], clock: FakeClock, attempts: int = 3) -> ModelService:
    return ModelService(
        loader, retry_interval=30, policy=RetryPolicy(attempts, 2.0, 30.0), sleep=clock.sleep, clock=clock
    )


# ---------------------------------------------------------------- retries and backoff


def test_backoff_doubles_up_to_the_cap():
    assert RetryPolicy(attempts=6, initial_backoff=2, max_backoff=10).delays() == [2, 4, 8, 10, 10]
    assert RetryPolicy(attempts=1).delays() == []
    assert RetryPolicy.from_config(ModelLoadingConfig()).delays() == [2.0, 4.0]  # the shipped defaults


def test_temporary_failures_are_retried_with_backoff():
    clock = FakeClock()
    loader, calls = scripted_loader(TrackingError(DOWNLOAD_TIMED_OUT), TrackingError(DOWNLOAD_TIMED_OUT), served())
    service = service_with(loader, clock)

    assert service.load() is True
    assert len(calls) == 3
    assert clock.sleeps == [2.0, 4.0]
    assert service.error is None
    assert service.get().version == "9"


@pytest.mark.parametrize(
    "error",
    [
        RegistryLookupError("wine-classifier has no 'champion' version yet"),
        ModelUnavailableError("Model expects features ['a'], but the API accepts [...]"),
        ValueError("model file cannot be read"),
    ],
    ids=["no-champion", "incompatible-model", "unreadable-model"],
)
def test_a_permanent_failure_is_not_retried(error: Exception):
    clock = FakeClock()
    loader, calls = scripted_loader(error)
    service = service_with(loader, clock)

    assert service.load() is False
    assert len(calls) == 1
    assert clock.sleeps == []
    with pytest.raises(ModelUnavailableError, match=str(error)[:20]):
        service.get()


def test_which_failures_count_as_temporary():
    assert is_transient(TrackingError("MLflow tracking server is not reachable"))
    assert is_transient(ConnectionError("Read timed out"))
    assert is_transient(TimeoutError())
    assert not is_transient(RegistryLookupError("no champion"))
    assert not is_transient(ModelUnavailableError("incompatible"))
    assert not is_transient(ValueError("bad pickle"))


def test_after_startup_retries_run_at_most_once_per_interval_and_recover():
    clock = FakeClock()
    down = TrackingError("MLflow tracking server is not reachable")
    loader, calls = scripted_loader(down, down, down, served())
    service = service_with(loader, clock)

    assert service.load() is False  # the server stays down during all 3 startup attempts
    assert (len(calls), clock.sleeps) == (3, [2.0, 4.0])

    clock.now += 29  # the interval counts from the end of the attempts
    with pytest.raises(ModelUnavailableError, match="not reachable"):
        service.get()
    assert len(calls) == 3  # not retried yet

    clock.now += 1  # the server is back
    assert service.get().version == "9"
    assert len(calls) == 4
    service.get()
    assert len(calls) == 4  # the loaded model is kept: no further loading


def test_when_every_attempt_fails_the_api_serves_no_predictions(tmp_config: AppConfig):
    clock = FakeClock()
    loader, calls = scripted_loader(TrackingError(DOWNLOAD_TIMED_OUT))
    app = create_app(tmp_config, service_with(loader, clock))

    with TestClient(app) as client:
        assert (len(calls), clock.sleeps) == (3, [2.0, 4.0])
        health = client.get("/health")
        prediction = client.post("/predict", json={"instances": [EXAMPLE_CLASS_0]})

    assert health.status_code == 503
    assert "Read timed out" in health.json()["detail"]
    assert prediction.status_code == 503
    assert prediction.json()["detail"].startswith("No model is loaded")
    log_dir = tmp_config.paths.prediction_log_dir
    assert not log_dir.exists() or not any(log_dir.iterdir())  # nothing was predicted, nothing logged


def test_the_api_takes_its_loading_policy_from_the_config(tmp_config: AppConfig):
    loading = tmp_config.api.model_loading.model_copy(update={"attempts": 5, "retry_interval_seconds": 7.5})
    config = tmp_config.model_copy(update={"api": tmp_config.api.model_copy(update={"model_loading": loading})})
    service = create_app(config).state.model_service

    assert service._policy == RetryPolicy(5, loading.initial_backoff_seconds, loading.max_backoff_seconds)
    assert service._retry_interval == 7.5


# ---------------------------------------------------------------- timeouts


def test_http_limits_apply_only_inside_the_block(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(HTTP_TIMEOUT_VARIABLE, raising=False)
    monkeypatch.delenv(HTTP_MAX_RETRIES_VARIABLE, raising=False)

    with mlflow_http_limits(timeout=30, max_retries=2):
        assert (MLFLOW_HTTP_REQUEST_TIMEOUT.get(), MLFLOW_HTTP_REQUEST_MAX_RETRIES.get()) == (30, 2)
    assert HTTP_TIMEOUT_VARIABLE not in os.environ and HTTP_MAX_RETRIES_VARIABLE not in os.environ
    assert MLFLOW_HTTP_REQUEST_TIMEOUT.get() == 120  # MLflow's default again


def test_http_limits_set_by_the_user_win(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(HTTP_TIMEOUT_VARIABLE, "300")
    monkeypatch.delenv(HTTP_MAX_RETRIES_VARIABLE, raising=False)

    with mlflow_http_limits(timeout=30, max_retries=2):
        assert (os.environ[HTTP_TIMEOUT_VARIABLE], os.environ[HTTP_MAX_RETRIES_VARIABLE]) == ("300", "2")
    assert os.environ[HTTP_TIMEOUT_VARIABLE] == "300"
    assert HTTP_MAX_RETRIES_VARIABLE not in os.environ


@pytest.fixture
def stalling_server() -> Iterator[str]:
    """HTTP server that sends the headers and the first bytes of a file, then stops sending (what the
    overloaded tracking server did). Yields its base URL."""
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 10)
            self.wfile.flush()
            release.wait(30)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/files"
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_a_stalled_download_fails_within_the_request_timeout(
    stalling_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """MLflow's artifact download (the code path that timed out) gives up after the configured timeout,
    not MLflow's default 120 s, and the failure counts as temporary, so it is retried."""
    monkeypatch.delenv(HTTP_TIMEOUT_VARIABLE, raising=False)
    monkeypatch.delenv(HTTP_MAX_RETRIES_VARIABLE, raising=False)
    repository = HttpArtifactRepository(stalling_server)

    started = time.monotonic()
    with mlflow_http_limits(timeout=1, max_retries=0), pytest.raises(Exception) as raised:
        repository._download_file("model.skops", str(tmp_path / "model.skops"))
    elapsed = time.monotonic() - started

    assert 0.9 <= elapsed < 10, f"download gave up after {elapsed:.1f} s; the timeout was 1 s"
    assert "Read timed out" in str(raised.value)  # the error the API logged in production
    assert is_transient(raised.value)


# ---------------------------------------------------------------- the verified local cache


@pytest.fixture
def registry(mlflow_store: tuple[AppConfig, Any, Any]) -> ModelRegistry:
    config = mlflow_store[0]
    return ModelRegistry(config.mlflow, MlflowClient(config.mlflow.tracking_uri))


@pytest.fixture
def download_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records every model download from the registry (the cache's only way to fetch files)."""
    calls: list[str] = []
    real = mlflow.artifacts.download_artifacts

    def spy(*args: Any, **kwargs: Any) -> str:
        calls.append(kwargs.get("artifact_uri") or args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", spy)
    return calls


def raw_features(config: AppConfig) -> pd.DataFrame:
    return load_dataset(config.raw_data_path).drop(columns=[config.data.target_column])


def cache_entries(cache_dir: Path) -> list[Path]:
    model_dir = cache_dir / MODEL_NAME
    return sorted(model_dir.iterdir()) if model_dir.exists() else []


def test_a_version_is_downloaded_once_then_loaded_from_the_cache(
    registry: ModelRegistry, mlflow_store: tuple[AppConfig, Any, Any], download_spy: list[str], tmp_path: Path
):
    config = mlflow_store[0]
    cache_dir = tmp_path / "cache"

    first = registry.load(version="1", cache_dir=cache_dir)
    restarted = ModelRegistry(config.mlflow, MlflowClient(config.mlflow.tracking_uri))  # like a new process
    second = restarted.load(version="1", cache_dir=cache_dir)

    assert download_spy == [f"models:/{MODEL_NAME}/1"]  # downloaded once
    assert (second.version, second.uri) == ("1", f"models:/{MODEL_NAME}/1")
    features = raw_features(config)
    direct = registry.load(version="1")  # no cache: straight from the registry
    np.testing.assert_array_equal(first.model.predict(features), direct.model.predict(features))
    np.testing.assert_array_equal(second.model.predict_proba(features), direct.model.predict_proba(features))

    [entry] = cache_entries(cache_dir)
    manifest = json.loads((entry / MANIFEST).read_text(encoding="utf-8"))
    assert (manifest["name"], manifest["version"], manifest["tracking_uri"]) == (
        MODEL_NAME, "1", config.mlflow.tracking_uri
    )
    assert any(name.endswith("MLmodel") for name in manifest["files"])


def test_a_damaged_cache_entry_is_downloaded_again(
    registry: ModelRegistry, mlflow_store: tuple[AppConfig, Any, Any], download_spy: list[str], tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    cache_dir = tmp_path / "cache"
    registry.load(version="1", cache_dir=cache_dir)
    [entry] = cache_entries(cache_dir)
    model_file = max((path for path in entry.rglob("*") if path.is_file() and path.name != MANIFEST), key=os.path.getsize)
    model_file.write_bytes(model_file.read_bytes()[:-50])  # truncated, as by an interrupted copy

    reloaded = registry.load(version="1", cache_dir=cache_dir)

    assert len(download_spy) == 2
    assert "Discarding cached" in caplog.text and model_file.name in caplog.text
    features = raw_features(mlflow_store[0])
    assert len(reloaded.model.predict(features)) == len(features)


def test_an_interrupted_download_leaves_nothing_in_the_cache(
    registry: ModelRegistry, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    def interrupted(*, artifact_uri: str, dst_path: str, tracking_uri: str) -> str:
        Path(dst_path).mkdir(parents=True)
        (Path(dst_path) / "MLmodel").write_text("partial")
        raise MlflowException("HTTPConnectionPool(host='127.0.0.1', port=5000): Read timed out.")

    monkeypatch.setattr(mlflow.artifacts, "download_artifacts", interrupted)
    cache_dir = tmp_path / "cache"

    with pytest.raises(TrackingError, match="Read timed out") as raised:
        registry.load(version="1", cache_dir=cache_dir)

    assert is_transient(raised.value)  # the API retries this
    assert cache_entries(cache_dir) == []  # no entry and no leftover .partial-* folder


def test_an_unwritable_cache_falls_back_to_a_direct_load(
    registry: ModelRegistry, download_spy: list[str], tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    blocker = tmp_path / "cache"
    blocker.write_text("a file where the cache folder should be")

    loaded = registry.load(version="1", cache_dir=blocker)

    assert loaded.version == "1"
    assert download_spy == []  # loaded straight from the registry
    assert "not writable" in caplog.text


def test_the_api_downloads_the_champion_only_once_across_restarts(
    mlflow_store: tuple[AppConfig, Any, Any], download_spy: list[str], tmp_path: Path
):
    config = copy_tracking_store(mlflow_store[0], tmp_path)
    ModelRegistry(config.mlflow, MlflowClient(config.mlflow.tracking_uri)).promote()  # version 2 -> champion
    paths = config.paths.model_copy(update={"model_cache_dir": tmp_path / "cache"})
    config = config.model_copy(update={"paths": paths})

    for _ in range(2):  # start, stop, start again
        with TestClient(create_app(config)) as client:
            assert client.get("/health").json()["model_version"] == "2"
            assert client.post("/predict", json={"instances": [EXAMPLE_CLASS_0]}).status_code == 200

    assert download_spy == [f"models:/{MODEL_NAME}/2"]


def test_entries_from_another_registry_never_match():
    key = CacheKey(MODEL_NAME, "5", "models:/m-1|run-a", "http://127.0.0.1:5000")
    assert key.folder.startswith("v5-")
    assert key.folder != CacheKey(MODEL_NAME, "5", "models:/m-2|run-b", "http://127.0.0.1:5000").folder
    assert key.folder != CacheKey(MODEL_NAME, "5", "models:/m-1|run-a", "http://other:5000").folder


def test_only_the_most_recently_used_versions_are_kept(tmp_path: Path):
    def fake_download(destination: Path) -> Path:
        destination.mkdir(parents=True)
        (destination / "MLmodel").write_text("flavors: {}")
        return destination

    cache = ModelCache(tmp_path, keep=2)
    keys = [CacheKey(MODEL_NAME, str(version), f"src-{version}", "sqlite:///x.db") for version in (1, 2, 3)]
    for key in keys:
        assert cache.fetch(key, fake_download)[1] is True
        time.sleep(0.05)  # distinct modification times

    assert [path.name for path in cache_entries(tmp_path)] == sorted([keys[1].folder, keys[2].folder])
    assert cache.fetch(keys[2], fake_download)[1] is False  # still cached
    assert not any(path.name.startswith(PARTIAL_PREFIX) for path in (tmp_path / MODEL_NAME).iterdir())


# ---------------------------------------------------------------- the self-check before serving


class NaNProbabilities(GoodModel):
    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full((len(frame), 3), np.nan)


class UnknownLabels(GoodModel):
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), 7)


class Crashes(GoodModel):
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raise ValueError("feature mismatch inside the pipeline")


@pytest.mark.parametrize(
    "model, reason",
    [(NaNProbabilities(), "invalid class probabilities"), (UnknownLabels(), "not all among its classes"),
     (Crashes(), "prediction raised ValueError")],
    ids=["nan-probabilities", "unknown-labels", "crashes"],
)
def test_a_model_that_fails_its_self_check_is_never_served(model: Any, reason: str, mlflow_store: Any):
    with pytest.raises(ModelUnavailableError, match=reason):
        check_predictions(model)
    assert not is_transient(ModelUnavailableError(reason))


def test_real_models_pass_the_self_check(registry: ModelRegistry):
    check_predictions(GoodModel())
    check_predictions(registry.load(version="2").model)


def test_the_champion_loader_bounds_mlflow_requests(
    mlflow_store: tuple[AppConfig, Any, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """While the champion loads, MLflow's requests use the configured timeout and retries."""
    config = copy_tracking_store(mlflow_store[0], tmp_path)
    ModelRegistry(config.mlflow, MlflowClient(config.mlflow.tracking_uri)).promote()
    monkeypatch.delenv(HTTP_TIMEOUT_VARIABLE, raising=False)
    monkeypatch.delenv(HTTP_MAX_RETRIES_VARIABLE, raising=False)
    seen: list[tuple[int, int]] = []
    real = ModelRegistry.load

    def observing_load(self: ModelRegistry, *args: Any, **kwargs: Any) -> Any:
        seen.append((MLFLOW_HTTP_REQUEST_TIMEOUT.get(), MLFLOW_HTTP_REQUEST_MAX_RETRIES.get()))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(ModelRegistry, "load", observing_load)
    loading = ModelLoadingConfig(request_timeout_seconds=11, http_max_retries=1)
    model = champion_loader(config.mlflow, loading, tmp_path / "cache")()

    assert model.version == "2"
    assert seen == [(11, 1)]
    assert HTTP_TIMEOUT_VARIABLE not in os.environ  # restored afterwards
