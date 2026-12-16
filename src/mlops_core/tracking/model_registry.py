"""MLflow Model Registry: version metadata, 'candidate' and 'champion' aliases, promotion and loading.

The registry lives on the tracking server, which stores it in PostgreSQL. Every training run
registers a new version of ``mlflow.registered_model_name`` and calls
:meth:`ModelRegistry.record_new_version`:

* description  the selection rationale
* tags         model type, the selected model's test and CV metrics (``metric.<name>``) and the
               SHA-256 lineage of data, preprocessor and model, copied from the training run
* alias        ``candidate`` -> the new version

:meth:`ModelRegistry.promote` moves ``champion`` to the candidate only if it beats the current
champion on ``mlflow.promotion.metric`` by more than ``min_improvement``, and only when both were
scored on the same data. Each decision is written to the version's tags, so the registry keeps the
promotion history. Inference loads the version behind ``champion`` (:meth:`ModelRegistry.load`).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # startup hint aimed at coding assistants

import mlflow
import mlflow.artifacts
import mlflow.sklearn
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlops_core.config import MLflowConfig
from mlops_core.models.evaluation import METRIC_NAMES
from mlops_core.tracking.connection import check_tracking_server
from mlops_core.tracking.errors import RegistryLookupError, TrackingError
from mlops_core.tracking.model_cache import CacheKey, ModelCache
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)

CANDIDATE = "candidate"  # newest registered version, awaiting a promotion decision
CHAMPION = "champion"  # the version used for inference; moved only by promote()

# Metrics of the selected model, copied from the training run onto each version as metric.<name> tags.
VERSION_METRICS = (*(f"test_{name}" for name in METRIC_NAMES), *(f"cv_{name}_mean" for name in METRIC_NAMES))
# Training-run tags copied unchanged: the exact data, preprocessor and model file behind a version.
LINEAGE_TAGS = ("raw_data_sha256", "train_sha256", "test_sha256", "preprocessor_sha256", "model_sha256")
# A metric compares two versions fairly only if both were computed on the same data.
_SCORED_ON = {"test": ("test_sha256", "test"), "cv": ("train_sha256", "training")}
# Model-type tag written before aliases existed; renamed model_type so it is not mistaken for the alias.
_LEGACY_TAGS = ("candidate",)
# Tags describing a past promotion decision (cleared when a version becomes champion again).
_RETIREMENT_TAGS = ("retired_at", "replaced_by")

MODEL_DESCRIPTION = (
    "Deployable model: fitted preprocessor + selected classifier; takes raw feature values. "
    f"Every training run registers a new version and points the '{CANDIDATE}' alias at it. "
    f"'{CHAMPION}' marks the version used for inference and moves only through promotion "
    "(python scripts/model_registry.py promote)."
)


@dataclass(frozen=True)
class VersionInfo:
    """One registered version with the training metrics and lineage of the run that produced it."""

    name: str
    version: str
    created: datetime
    run_id: str | None
    aliases: tuple[str, ...]
    description: str
    tags: dict[str, str]
    model_type: str | None
    metrics: dict[str, float]
    lineage: dict[str, str]

    @property
    def uri(self) -> str:
        return f"models:/{self.name}/{self.version}"


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    challenger: str
    champion: str | None
    metric: str
    challenger_score: float | None
    champion_score: float | None
    reason: str
    forced: bool = False


@dataclass(frozen=True)
class LoadedModel:
    model: Any  # scikit-learn Pipeline: preprocessor + classifier, takes raw feature columns
    name: str
    version: str
    alias: str | None
    uri: str


def decide_promotion(
    challenger: VersionInfo,
    champion: VersionInfo | None,
    *,
    metric: str,
    min_improvement: float,
) -> PromotionDecision:
    """Whether ``challenger`` should replace ``champion`` (pure function: no registry access)."""
    score = challenger.metrics.get(metric)
    best = champion.metrics.get(metric) if champion else None

    def decision(promote: bool, reason: str) -> PromotionDecision:
        return PromotionDecision(
            promote, challenger.version, champion.version if champion else None, metric, score, best, reason
        )

    if score is None:
        return decision(False, f"version {challenger.version} has no {metric} metric")
    if champion is None:
        return decision(True, f"no champion yet; version {challenger.version} becomes the first ({metric} {score:.6f})")
    if champion.version == challenger.version:
        return decision(False, f"version {challenger.version} is already the champion")
    if best is None:
        return decision(False, f"champion version {champion.version} has no {metric} metric to compare with")

    data_tag, data_name = _SCORED_ON[metric.split("_", 1)[0]]
    if not challenger.lineage.get(data_tag) or challenger.lineage.get(data_tag) != champion.lineage.get(data_tag):
        return decision(
            False,
            f"not comparable: version {challenger.version} and champion version {champion.version} were scored "
            f"on different {data_name} data ({data_tag} differs); to promote anyway, run "
            f"promote --version {challenger.version} --force",
        )

    gain = round(score - best, 6)
    if gain > min_improvement:
        return decision(
            True, f"{metric} {score:.6f} beats champion version {champion.version} ({best:.6f}) by {gain:.6f}"
        )
    return decision(
        False,
        f"{metric} {score:.6f} does not beat champion version {champion.version} ({best:.6f}) "
        f"by more than {min_improvement}",
    )


@contextmanager
def _registry_errors(action: str) -> Iterator[None]:
    try:
        yield
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise RegistryLookupError(f"Could not {action}: {exc.message}") from exc
        raise TrackingError(f"Could not {action}: {exc.message}") from exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ModelRegistry:
    """The registered model named in ``mlflow.registered_model_name``."""

    def __init__(self, settings: MLflowConfig, client: MlflowClient) -> None:
        if not settings.registered_model_name:
            raise RegistryLookupError("mlflow.registered_model_name is not set in the config")
        self.settings = settings
        self.client = client
        self.name = settings.registered_model_name

    @classmethod
    def connect(cls, settings: MLflowConfig) -> ModelRegistry:
        """Check that the tracking server is up, then open its registry."""
        check_tracking_server(settings.tracking_uri)
        return cls(settings, MlflowClient(settings.tracking_uri))

    # ---------------------------------------------------------------- registration and metadata

    def record_new_version(self, version: str, *, description: str) -> VersionInfo:
        """Describe a freshly registered version, tag its metrics and lineage, make it the candidate."""
        with _registry_errors(f"record version {version} of {self.name}"):
            self.client.update_model_version(self.name, version, description=description)
            self.sync_metadata(version)
            self.client.set_registered_model_alias(self.name, CANDIDATE, version)
            self.describe_model()
        logger.info("Registered %s version %s as '%s'", self.name, version, CANDIDATE)
        return self.get(version)

    def describe_model(self) -> None:
        """Set the registered model's description (explains the aliases), if it differs."""
        with _registry_errors(f"describe registered model {self.name}"):
            if self.client.get_registered_model(self.name).description != MODEL_DESCRIPTION:
                self.client.update_registered_model(self.name, description=MODEL_DESCRIPTION)

    def sync_metadata(self, version: str) -> dict[str, str]:
        """Copy model type, metrics and lineage from the version's training run onto its tags."""
        with _registry_errors(f"update the tags of {self.name} version {version}"):
            model_version = self.client.get_model_version(self.name, version)
            run = self._run(model_version.run_id)
            if run is None:
                return {}
            tags = {"run_name": run.info.run_name}
            if run.data.tags.get("selected_model"):
                tags["model_type"] = run.data.tags["selected_model"]
            tags |= {f"metric.{key}": f"{run.data.metrics[key]:.6f}" for key in VERSION_METRICS if key in run.data.metrics}
            tags |= {key: run.data.tags[key] for key in LINEAGE_TAGS if key in run.data.tags}

            for key, value in tags.items():
                if model_version.tags.get(key) != value:
                    self.client.set_model_version_tag(self.name, version, key, value)
            for key in _LEGACY_TAGS:
                if key in model_version.tags:
                    self.client.delete_model_version_tag(self.name, version, key)
        return tags

    # ---------------------------------------------------------------- lookup and history

    def aliases(self) -> dict[str, str]:
        """Alias -> version, e.g. {"champion": "5", "candidate": "6"}."""
        with _registry_errors(f"read registered model {self.name}"):
            return {alias: str(version) for alias, version in self.client.get_registered_model(self.name).aliases.items()}

    def get(self, version: str) -> VersionInfo:
        with _registry_errors(f"read {self.name} version {version}"):
            return self._info(self.client.get_model_version(self.name, str(version)), self.aliases())

    def get_by_alias(self, alias: str) -> VersionInfo | None:
        version = self.aliases().get(alias)
        return self.get(version) if version is not None else None

    def history(self) -> list[VersionInfo]:
        """Every version, oldest first."""
        aliases = self.aliases()
        with _registry_errors(f"list the versions of {self.name}"):
            versions = self.client.search_model_versions(f"name = '{self.name}'")
            return sorted((self._info(version, aliases) for version in versions), key=lambda info: int(info.version))

    def _run(self, run_id: str | None):
        if not run_id:
            return None
        try:
            return self.client.get_run(run_id)
        except MlflowException:
            return None  # run removed: the version keeps its tags, metrics are unavailable

    def _info(self, version: ModelVersion, aliases: dict[str, str]) -> VersionInfo:
        run = self._run(version.run_id)
        run_metrics = run.data.metrics if run else {}
        run_tags = run.data.tags if run else {}
        number = str(version.version)
        return VersionInfo(
            name=self.name,
            version=number,
            created=datetime.fromtimestamp(version.creation_timestamp / 1000, tz=timezone.utc),
            run_id=version.run_id,
            aliases=tuple(sorted(alias for alias, target in aliases.items() if target == number)),
            description=version.description or "",
            tags=dict(version.tags),
            model_type=run_tags.get("selected_model") or version.tags.get("model_type"),
            metrics={key: run_metrics[key] for key in VERSION_METRICS if key in run_metrics},
            lineage={key: run_tags[key] for key in LINEAGE_TAGS if key in run_tags},
        )

    # ---------------------------------------------------------------- promotion

    def promote(self, version: str | None = None, *, force: bool = False, dry_run: bool = False) -> PromotionDecision:
        """Decide whether the candidate (or ``version``) becomes champion, and apply it unless ``dry_run``.

        ``force`` promotes even when the challenger is not better or not comparable (e.g. a rollback).

        Raises:
            RegistryLookupError: No candidate (and no ``version``), or the version does not exist.
            TrackingError: The registry rejected a request.
        """
        aliases = self.aliases()
        challenger_version = str(version) if version is not None else aliases.get(CANDIDATE)
        if challenger_version is None:
            raise RegistryLookupError(
                f"{self.name} has no '{CANDIDATE}' version: train a model first or pass --version"
            )
        challenger = self.get(challenger_version)
        champion = self.get(aliases[CHAMPION]) if CHAMPION in aliases else None

        promotion = self.settings.promotion
        decision = decide_promotion(
            challenger, champion, metric=promotion.metric, min_improvement=promotion.min_improvement
        )
        already_champion = champion is not None and champion.version == challenger.version
        if force and not decision.promote and not already_champion:
            decision = replace(decision, promote=True, forced=True, reason=f"forced ({decision.reason})")

        if not dry_run and not already_champion:
            self._apply(decision, aliases)
        outcome = "promoted to champion" if decision.promote else "not promoted"
        logger.info(
            "%s version %s %s%s: %s",
            self.name, decision.challenger, outcome, " (dry run: nothing changed)" if dry_run else "", decision.reason,
        )
        return decision

    def _apply(self, decision: PromotionDecision, aliases: dict[str, str]) -> None:
        version, now = decision.challenger, _now()
        with _registry_errors(f"apply the promotion decision for {self.name} version {version}"):
            if not decision.promote:
                self._set_tags(version, promotion_decision="rejected", evaluated_at=now, promotion_reason=decision.reason)
                return

            self.client.set_registered_model_alias(self.name, CHAMPION, version)
            self._set_tags(
                version,
                promotion_decision="forced" if decision.forced else "promoted",
                promoted_at=now,
                promoted_over=decision.champion or "none",
                promotion_reason=decision.reason,
            )
            current = self.client.get_model_version(self.name, version).tags
            for key in _RETIREMENT_TAGS:
                if key in current:
                    self.client.delete_model_version_tag(self.name, version, key)
            if decision.champion is not None:
                self._set_tags(decision.champion, retired_at=now, replaced_by=version)
            if aliases.get(CANDIDATE) == version:
                self.client.delete_registered_model_alias(self.name, CANDIDATE)

    def _set_tags(self, version: str, **tags: str) -> None:
        for key, value in tags.items():
            self.client.set_model_version_tag(self.name, version, key, value)

    # ---------------------------------------------------------------- loading for inference

    def load(self, alias: str = CHAMPION, version: str | None = None, *, cache_dir: Path | None = None) -> LoadedModel:
        """Load the version behind ``alias`` (or ``version``) as a scikit-learn pipeline.

        The alias is resolved to a version number first and that exact version is loaded, so the
        result says which model it is even if the alias moves meanwhile.

        With ``cache_dir`` the version's files are downloaded once and kept there (see
        :mod:`mlops_core.tracking.model_cache`); later loads read the verified local copy. If the cache
        cannot be written, the model is loaded directly from the server as without a cache.
        """
        if version is None:
            version = self.aliases().get(alias)
            if version is None:
                hint = " (promote one: python scripts/model_registry.py promote)" if alias == CHAMPION else ""
                raise RegistryLookupError(f"{self.name} has no '{alias}' version yet{hint}")
        else:
            alias = None
        version = str(version)
        uri = f"models:/{self.name}/{version}"
        mlflow.set_tracking_uri(self.settings.tracking_uri)
        with _registry_errors(f"load {uri}"):
            cache = ModelCache(cache_dir) if cache_dir is not None else None
            if cache is not None and cache.is_writable():
                model_dir = self._cached_model_dir(cache, version, uri)
                model = mlflow.sklearn.load_model(str(model_dir))
            else:
                model = mlflow.sklearn.load_model(uri)
        logger.info("Loaded %s%s", uri, f" ('{alias}')" if alias else "")
        return LoadedModel(model=model, name=self.name, version=version, alias=alias, uri=uri)

    def _cached_model_dir(self, cache: ModelCache, version: str, uri: str) -> Path:
        model_version = self.client.get_model_version(self.name, version)
        key = CacheKey(
            name=self.name,
            version=version,
            source=f"{model_version.source}|{model_version.run_id or ''}",
            tracking_uri=self.settings.tracking_uri,
        )

        def download(destination: Path) -> Path:
            local = mlflow.artifacts.download_artifacts(
                artifact_uri=uri, dst_path=str(destination), tracking_uri=self.settings.tracking_uri
            )
            return Path(local)

        model_dir, downloaded = cache.fetch(key, download)
        if downloaded:
            logger.info("Downloaded %s from the tracking server", uri)
        return model_dir


def load_champion(settings: MLflowConfig) -> LoadedModel:
    """The model to use for inference: the registered model's ``champion`` version."""
    return ModelRegistry.connect(settings).load(CHAMPION)
