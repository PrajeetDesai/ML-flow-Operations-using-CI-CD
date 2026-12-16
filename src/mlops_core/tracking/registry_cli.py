"""Command line for the model registry.

    python scripts/model_registry.py list                    version history with metrics and aliases
    python scripts/model_registry.py show [VERSION]          one version (default: the champion)
    python scripts/model_registry.py show --alias candidate
    python scripts/model_registry.py promote [--dry-run]     candidate -> champion if it is better
    python scripts/model_registry.py promote --version N [--force]   e.g. roll back to version N
    python scripts/model_registry.py sync                    refresh every version's metric/lineage tags

Exit codes: 0 = success (promote: the challenger is now the champion), 1 = promote: the champion was
kept, 2 = configuration error or no such model/version/alias, 3 = tracking server unreachable or
MLflow error.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mlops_core.pipelines.common import load_stage_config
from mlops_core.tracking.errors import RegistryLookupError, TrackingError
from mlops_core.utils.logger import get_logger

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_NOT_PROMOTED = 1
EXIT_ERROR = 2
EXIT_TRACKING_ERROR = 3


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the MLflow model registry and promote models.")
    parser.add_argument("--config", type=Path, help="YAML config file (default: configs/config.yaml)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="version history: metrics, data, aliases and promotion decisions")

    show = commands.add_parser("show", help="details of one version (default: the champion)")
    show.add_argument("version", nargs="?", help="version number")
    show.add_argument("--alias", default="champion", help="alias to show when no version is given")

    promote = commands.add_parser("promote", help="make the candidate (or --version) the champion if it is better")
    promote.add_argument("--version", help="version to promote instead of the candidate")
    promote.add_argument("--force", action="store_true", help="promote even if it is not better (e.g. a rollback)")
    promote.add_argument("--dry-run", action="store_true", help="show the decision without changing anything")

    commands.add_parser("sync", help="copy metrics and lineage from each version's training run onto its tags")
    return parser.parse_args(argv)


def _short(value: str | None, length: int = 8) -> str:
    return value[:length] if value else "-"


def _promotion_summary(info) -> str:
    tags = info.tags
    if "retired_at" in tags:
        return f"champion until {tags['retired_at'][:10]}, replaced by v{tags.get('replaced_by', '?')}"
    decision = tags.get("promotion_decision")
    if decision in ("promoted", "forced"):
        over = tags.get("promoted_over", "none")
        return f"{decision} {tags.get('promoted_at', '')[:10]}" + (f" over v{over}" if over != "none" else "")
    if decision == "rejected":
        return "kept as candidate: " + tags.get("promotion_reason", "")
    return ""


def _print_history(registry) -> None:
    metric = registry.settings.promotion.metric
    versions = registry.history()
    print(f"{registry.name} on {registry.settings.tracking_uri}  (promotion metric: {metric})")
    header = f"{'Version':>7}  {'Created (UTC)':<19}  {'Model':<20}  {metric:>17}  {'Test data':<9}  {'Aliases':<19}  Promotion"
    print(header)
    print("-" * len(header))
    for info in versions:
        score = info.metrics.get(metric)
        print(
            f"{info.version:>7}  {info.created:%Y-%m-%d %H:%M:%S}  {info.model_type or '-':<20}  "
            f"{f'{score:.6f}' if score is not None else '-':>17}  {_short(info.lineage.get('test_sha256')):<9}  "
            f"{', '.join(info.aliases) or '-':<19}  {_promotion_summary(info)}"
        )
    aliases = registry.aliases()
    print(f"\n{len(versions)} version(s); champion: {aliases.get('champion', 'none')}, candidate: {aliases.get('candidate', 'none')}")


def _print_version(info) -> None:
    print(f"{info.name} version {info.version}  ({info.uri})")
    rows = [
        ("aliases", ", ".join(info.aliases) or "-"),
        ("created (UTC)", f"{info.created:%Y-%m-%d %H:%M:%S}"),
        ("training run", info.run_id or "-"),
        ("model type", info.model_type or "-"),
        ("description", info.description or "-"),
    ]
    rows += [(f"metric {key}", f"{value:.6f}") for key, value in info.metrics.items()]
    rows += [(key, value) for key, value in info.lineage.items()]
    shown = {"run_name", "model_type", *(f"metric.{key}" for key in info.metrics), *info.lineage}
    rows += [(f"tag {key}", value) for key, value in sorted(info.tags.items()) if key not in shown]
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"  {label:<{width}}  {value}")


def _run(args: argparse.Namespace, registry) -> int:
    if args.command == "list":
        _print_history(registry)
    elif args.command == "show":
        info = registry.get(args.version) if args.version else registry.get_by_alias(args.alias)
        if info is None:
            raise RegistryLookupError(f"{registry.name} has no '{args.alias}' version")
        _print_version(info)
    elif args.command == "promote":
        decision = registry.promote(args.version, force=args.force, dry_run=args.dry_run)
        verb = "would become" if args.dry_run else "is now"
        if decision.promote:
            print(f"Version {decision.challenger} {verb} the champion: {decision.reason}")
        else:
            print(f"Champion unchanged ({decision.champion or 'none'}); version {decision.challenger}: {decision.reason}")
        return EXIT_OK if decision.promote or decision.champion == decision.challenger else EXIT_NOT_PROMOTED
    elif args.command == "sync":
        versions = registry.history()
        for info in versions:
            registry.sync_metadata(info.version)
        registry.describe_model()
        print(f"Updated the metric and lineage tags of {len(versions)} version(s) of {registry.name}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_stage_config(args.config, "model_registry.log")
    if config is None:
        return EXIT_ERROR

    from mlops_core.tracking.model_registry import ModelRegistry  # MLflow is slow to import

    try:
        return _run(args, ModelRegistry.connect(config.mlflow))
    except RegistryLookupError as exc:
        logger.error("%s", exc)
        return EXIT_ERROR
    except TrackingError as exc:
        logger.error("%s", exc)
        return EXIT_TRACKING_ERROR


if __name__ == "__main__":
    sys.exit(main())
