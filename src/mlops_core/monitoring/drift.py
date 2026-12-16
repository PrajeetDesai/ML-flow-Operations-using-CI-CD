"""Data drift reporting with Evidently (0.7 API)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset

from mlops_core.data.validation import validate_dataframe
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DriftSummary:
    drifted_columns: int
    drifted_share: float
    drift_share_threshold: float

    @property
    def dataset_drift(self) -> bool:
        """True when the share of drifted columns reaches the threshold (Evidently's definition)."""
        return self.drifted_share >= self.drift_share_threshold


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    drift_share_threshold: float = 0.5,
) -> Snapshot:
    """Compare ``current`` data against ``reference`` data and return the Evidently snapshot."""
    required = list(columns) if columns else []
    validate_dataframe(reference, required)
    validate_dataframe(current, required)

    preset = DataDriftPreset(columns=required or None, drift_share=drift_share_threshold)
    return Report([preset]).run(current_data=current, reference_data=reference)


def summarize_drift(snapshot: Snapshot, drift_share_threshold: float = 0.5) -> DriftSummary:
    """Extract the dataset-level drift result from a snapshot built by ``build_drift_report``."""
    for metric in snapshot.dict()["metrics"]:
        if str(metric.get("metric_name", "")).startswith("DriftedColumnsCount"):
            value = metric["value"]
            return DriftSummary(
                drifted_columns=int(value["count"]),
                drifted_share=float(value["share"]),
                drift_share_threshold=drift_share_threshold,
            )
    raise ValueError("Snapshot has no DriftedColumnsCount metric; was it built with DataDriftPreset?")


def save_report_html(snapshot: Snapshot, path: str | Path) -> Path:
    """Write the interactive HTML report, creating parent folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    logger.info("Saved drift report to %s", path)
    return path
