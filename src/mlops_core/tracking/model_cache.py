"""Local cache of registry model versions, so each version is downloaded from the tracking server once.

The files of a registered version never change, so after the first download the API (and batch
prediction) load that version from disk: restarting no longer downloads it again, and a slow or busy
tracking server is asked only for the registry lookup. Layout::

    <cache_dir>/<model name>/v<version>-<key>/
        manifest.json   name, version, source, tracking URI and the SHA-256 of every file
        <model files>   the MLflow model directory as downloaded (MLmodel, model.skops, ...)

``key`` hashes the tracking URI and the version's artifact source, so a registry that was recreated
(the same version number now naming a different model) never matches an old entry.

Safety:

* An entry is written to a temporary ``.partial-*`` folder and renamed into place only when complete,
  so an interrupted download leaves nothing that could be mistaken for a model.
* Every file is checked against its hash before use; an entry that fails the check is deleted and
  downloaded again.
* Only the most recently used versions of each model are kept (``keep``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mlops_core.data.io import TEXT_NEWLINE, file_sha256
from mlops_core.utils.logger import get_logger
from mlops_core.utils.paths import display_path

logger = get_logger(__name__)

MANIFEST = "manifest.json"
PARTIAL_PREFIX = ".partial-"
KEEP_VERSIONS = 3
# A .partial-* folder this old was left by a process that died mid-download
STALE_PARTIAL_SECONDS = 3600

Downloader = Callable[[Path], Path]
"""Downloads the model into the given (empty) folder and returns the model directory inside it."""


@dataclass(frozen=True)
class CacheKey:
    """Identifies one registered version on one tracking server."""

    name: str
    version: str
    source: str  # the version's artifact location, as the registry reports it
    tracking_uri: str

    @property
    def folder(self) -> str:
        digest = hashlib.sha256(f"{self.tracking_uri}\n{self.source}".encode()).hexdigest()[:12]
        return f"v{self.version}-{digest}"


def _file_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): file_sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


class ModelCache:
    """Verified on-disk copies of registered model versions under ``root``."""

    def __init__(self, root: Path, keep: int = KEEP_VERSIONS) -> None:
        self.root = root
        self.keep = max(1, keep)

    def entry(self, key: CacheKey) -> Path:
        """The folder holding ``key``'s copy (whether or not it exists yet)."""
        return self.root / re.sub(r"[^A-Za-z0-9._-]", "_", key.name) / key.folder

    def is_writable(self) -> bool:
        """Whether entries can be stored (creates ``root`` if needed)."""
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=self.root):
                pass
        except OSError as exc:
            logger.warning("Model cache %s is not writable (%s)", display_path(self.root), exc)
            return False
        return True

    def lookup(self, key: CacheKey) -> Path | None:
        """The cached model directory for ``key`` if it is present and intact; a damaged entry is deleted."""
        entry = self.entry(key)
        manifest_path = entry / MANIFEST
        if not manifest_path.is_file():
            return None
        problem = self._check(entry, key)
        if problem is not None:
            logger.warning("Discarding cached %s version %s: %s", key.name, key.version, problem)
            shutil.rmtree(entry, ignore_errors=True)
            return None
        os.utime(manifest_path)  # most recently used: kept longest by pruning
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return entry / manifest["model_dir"]

    def fetch(self, key: CacheKey, download: Downloader) -> tuple[Path, bool]:
        """The model directory for ``key``, downloading it only if it is not cached.

        Returns:
            The local model directory and whether it was downloaded now.

        Raises:
            Whatever ``download`` raises; nothing is cached then.
        """
        cached = self.lookup(key)
        if cached is not None:
            logger.info("Using cached %s version %s (%s)", key.name, key.version, display_path(cached.parent))
            return cached, False

        entry = self.entry(key)
        entry.parent.mkdir(parents=True, exist_ok=True)
        partial = Path(tempfile.mkdtemp(prefix=PARTIAL_PREFIX, dir=entry.parent))
        try:
            model_dir = download(partial / "download")
            files = _file_hashes(partial)
            if "MLmodel" not in {Path(name).name for name in files}:
                raise FileNotFoundError(f"downloaded {key.name} version {key.version} has no MLmodel file")
            manifest: dict[str, Any] = {
                **asdict(key),
                "model_dir": model_dir.relative_to(partial).as_posix(),
                "files": files,
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            (partial / MANIFEST).write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline=TEXT_NEWLINE
            )
            try:
                os.replace(partial, entry)
            except OSError:
                # Another process stored the same version first: use its copy if it is intact
                cached = self.lookup(key)
                if cached is None:
                    raise
                return cached, False
        finally:
            shutil.rmtree(partial, ignore_errors=True)  # nothing left after a successful rename
        logger.info("Cached %s version %s in %s", key.name, key.version, display_path(entry))
        self._prune(entry)
        return entry / manifest["model_dir"], True

    def _check(self, entry: Path, key: CacheKey) -> str | None:
        """Why the entry cannot be used, or None if every file matches the manifest."""
        try:
            manifest = json.loads((entry / MANIFEST).read_text(encoding="utf-8"))
            expected: dict[str, str] = manifest["files"]
            identity = {field: manifest[field] for field in ("name", "version", "source", "tracking_uri")}
            model_dir = entry / manifest["model_dir"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return f"unreadable manifest ({exc})"
        if identity != asdict(key):
            return "manifest belongs to a different model"
        if not (model_dir / "MLmodel").is_file():
            return "MLmodel file is missing"
        actual = {name: digest for name, digest in _file_hashes(entry).items() if name != MANIFEST}
        if actual != expected:
            changed = sorted(set(actual) ^ set(expected) | {n for n in actual if expected.get(n) != actual[n]})
            return f"files differ from the manifest: {', '.join(changed)}"
        return None

    def _prune(self, current: Path) -> None:
        """Keep the ``keep`` most recently used versions of this model; drop stale partial downloads."""
        entries: list[tuple[float, Path]] = []
        for path in current.parent.iterdir():
            if not path.is_dir():
                continue
            if path.name.startswith(PARTIAL_PREFIX):
                if time.time() - path.stat().st_mtime > STALE_PARTIAL_SECONDS:
                    shutil.rmtree(path, ignore_errors=True)
                continue
            manifest = path / MANIFEST
            entries.append((manifest.stat().st_mtime if manifest.is_file() else 0.0, path))
        entries.sort(key=lambda item: item[0], reverse=True)
        for _, path in entries[self.keep:]:
            if path != current:
                logger.info("Removing cached model %s (keeping the %d most recent)", path.name, self.keep)
                shutil.rmtree(path, ignore_errors=True)
