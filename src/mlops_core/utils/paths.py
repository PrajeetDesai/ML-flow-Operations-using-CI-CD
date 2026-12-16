"""Path helpers."""

from __future__ import annotations

from pathlib import Path

from mlops_core.config import PROJECT_ROOT


def display_path(path: str | Path) -> str:
    """Project-relative POSIX path for logs and reports; absolute path if outside the project."""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
