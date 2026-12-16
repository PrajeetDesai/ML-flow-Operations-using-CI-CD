"""Command-line plumbing shared by the pipeline stages."""

from __future__ import annotations

import argparse
import platform
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml

from mlops_core.config import AppConfig, get_config, load_config, load_env_file
from mlops_core.utils.logger import configure_logging, get_logger
from mlops_core.utils.paths import display_path

logger = get_logger(__name__)


def library_versions() -> dict[str, str]:
    """Versions that determine numerical results; recorded with every stage output."""
    import numpy
    import pandas
    import sklearn

    from mlops_core import __version__

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "mlops_core": __version__,
    }


def parse_stage_args(
    description: str,
    argv: Sequence[str] | None = None,
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, help="YAML config file (default: configs/config.yaml)")
    if add_arguments is not None:
        add_arguments(parser)
    return parser.parse_args(argv)


def load_stage_config(config_path: Path | None, log_file_name: str) -> AppConfig | None:
    """Set up console logging, load the config, then add the stage's log file.

    Returns None (after logging the reason) when the configuration cannot be loaded.
    """
    configure_logging()
    # .env applies with --config too (the DVC pipeline passes it), e.g. MLFLOW_DISABLE_TELEMETRY.
    load_env_file()
    try:
        config = load_config(config_path) if config_path else get_config()
    except (OSError, ValueError, yaml.YAMLError) as exc:
        logger.error("Configuration error: %s", exc)
        return None

    log_file = config.paths.logs_dir / log_file_name
    configure_logging(config.logging.level, log_file)
    logger.info("Logging to %s", display_path(log_file))
    return config
