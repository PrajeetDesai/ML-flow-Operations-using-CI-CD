"""Human-readable model comparison report (Markdown) built from the training results dictionary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mlops_core.models.evaluation import METRIC_NAMES

_METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1"}


def _confusion_matrix_table(labels: list[str], matrix: list[list[int]]) -> list[str]:
    lines = [
        "| Actual \\ Predicted | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
    ]
    for label, row in zip(labels, matrix, strict=True):
        lines.append(f"| **{label}** | " + " | ".join(str(count) for count in row) + " |")
    return lines


def _classification_report_table(report: Mapping[str, Any], labels: list[str]) -> list[str]:
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for key in [*labels, "macro avg", "weighted avg"]:
        row = report[key]
        lines.append(
            f"| {key} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |"
        )
    return lines


def render_training_report(results: Mapping[str, Any]) -> str:
    selection = results["selection"]
    models = results["models"]
    data = results["data"]
    folds = results["training"]["cv_folds"]
    header = " | ".join(_METRIC_LABELS[metric] for metric in METRIC_NAMES)

    lines = [
        f"# Model Training Report: {results['dataset']}",
        "",
        f"**Selected model:** `{selection['selected_model']}`  ",
        f"**Selection rule:** highest mean {folds}-fold stratified cross-validation "
        f"{_METRIC_LABELS[selection['metric']]} (macro) on the training set.  ",
        f"**Why:** {selection['rationale']}",
        "",
        "Precision, recall and F1 are macro-averaged (each class weighted equally).",
        "",
        f"## Cross-validation on the training set ({data['train_rows']} rows, {folds} folds, mean ± std)",
        "",
        f"| Model | {header} |",
        "|---|" + "---|" * len(METRIC_NAMES),
    ]
    for name in selection["ranking"]:
        cv = models[name]["cross_validation"]
        cells = " | ".join(f"{cv[m]['mean']:.4f} ± {cv[m]['std']:.4f}" for m in METRIC_NAMES)
        lines.append(f"| {name} | {cells} |")

    lines += [
        "",
        f"## Held-out test set ({data['test_rows']} rows, final evaluation only)",
        "",
        f"| Model | {header} |",
        "|---|" + "---|" * len(METRIC_NAMES),
    ]
    for name in selection["ranking"]:
        test = models[name]["test"]["metrics"]
        lines.append(f"| {name} | " + " | ".join(f"{test[m]:.4f}" for m in METRIC_NAMES) + " |")

    for name in selection["ranking"]:
        test = models[name]["test"]
        marker = " (selected)" if name == selection["selected_model"] else ""
        lines += [
            "",
            f"## {name}{marker}",
            "",
            "### Confusion matrix (test set)",
            "",
            *_confusion_matrix_table(test["labels"], test["confusion_matrix"]),
            "",
            "### Classification report (test set)",
            "",
            *_classification_report_table(test["classification_report"], test["labels"]),
        ]

    lines += [
        "",
        "## Data and reproducibility",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Train file | {data['train_file']} (`{data['train_sha256'][:12]}…`) |",
        f"| Test file | {data['test_file']} (`{data['test_sha256'][:12]}…`) |",
        f"| Preprocessor | {data['preprocessor_file']} (`{data['preprocessor_sha256'][:12]}…`) |",
        f"| Saved model | {results['model']['file']} (`{results['model']['sha256'][:12]}…`) |",
        f"| Random state | {results['training']['random_state']} |",
        "| Versions | " + ", ".join(f"{k} {v}" for k, v in results["versions"].items()) + " |",
    ]
    return "\n".join(lines) + "\n"
