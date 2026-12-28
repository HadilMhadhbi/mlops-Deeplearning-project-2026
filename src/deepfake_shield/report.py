"""Rapport Markdown des résultats du modèle, publié par CML en commentaire de Pull Request.

Usage :
    python -m deepfake_shield.report --reports-dir reports --output report.md
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

METRIC_LABELS = {
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "recall": "Taux de détection des fakes (rappel)",
    "false_positive_rate": "Taux de faux positifs",
    "precision": "Précision",
    "accuracy": "Exactitude",
    "latency_ms": "Latence d'inférence (ms / image)",
}
TARGET_TEXT = {
    "f1": "≥ 0.90",
    "roc_auc": "≥ 0.95",
    "recall": "≥ 0.90",
    "false_positive_rate": "< 0.05",
    "latency_ms": "< 200 ms",
}


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _format(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def build_report(reports_dir: str | Path) -> str:
    """Construit le rapport Markdown à partir des fichiers de ``reports_dir``.

    Args:
        reports_dir: Dossier contenant ``metrics.json``, ``train_metrics.json``
            et ``plots/`` (chemin relatif à la racine du dépôt, pour les images).

    Returns:
        Le rapport au format Markdown.
    """
    reports_dir = Path(reports_dir)
    lines = ["# 🛡️ DeepFake Shield AI — Rapport du modèle", ""]

    test = _load(reports_dir / "metrics.json")
    if test is None:
        lines += ["⚠️ Aucun résultat d'évaluation (`reports/metrics.json` absent).", ""]
    else:
        targets = test.get("targets_met", {})
        promoted = test.get("promoted_to_production", False)
        title = f"## Champion : `{test.get('model', '?')}`"
        lines += [
            f"{title} — jeu de test ({test.get('test_size')} images)",
            "",
            "| Métrique | Valeur | Objectif | Atteint |",
            "|---|---|---|---|",
        ]
        for key, label in METRIC_LABELS.items():
            if key in test:
                met = targets.get(key)
                badge = "" if met is None else ("✅" if met else "❌")
                lines.append(
                    f"| {label} | {_format(test[key])} | {TARGET_TEXT.get(key, '—')} | {badge} |"
                )
        verdict = (
            "✅ Promu en **production** dans le MLflow Model Registry."
            if promoted
            else "❌ Non promu : au moins un objectif n'est pas atteint."
        )
        lines += ["", verdict, ""]

    comparison = _load(reports_dir / "train_metrics.json")
    if comparison:
        lines += [
            "## Comparaison des modèles (validation)",
            "",
            "| Modèle | F1 | ROC-AUC | Rappel | Faux positifs | Meilleure époque |",
            "|---|---|---|---|---|---|",
        ]
        for name, values in comparison.items():
            lines.append(
                f"| `{name}` | {_format(values.get('f1'))} | {_format(values.get('roc_auc'))} "
                f"| {_format(values.get('recall'))} "
                f"| {_format(values.get('false_positive_rate'))} "
                f"| {values.get('best_epoch', '—')} |"
            )
        lines.append("")

    plots = [
        ("Matrice de confusion", reports_dir / "plots" / "confusion_matrix.png"),
        ("Courbe ROC", reports_dir / "plots" / "roc_curve.png"),
    ]
    existing = [(title, path) for title, path in plots if path.exists()]
    if existing:
        lines += ["## Graphiques (jeu de test)", ""]
        for title, path in existing:
            lines += [f"### {title}", "", f"![{title}]({path.as_posix()})", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output", default="report.md")
    args = parser.parse_args(argv)
    Path(args.output).write_text(build_report(args.reports_dir), encoding="utf-8")


if __name__ == "__main__":
    main()
