"""Tests du rapport Markdown publié par CML."""

from __future__ import annotations

import json
from pathlib import Path

from deepfake_shield.report import build_report, main


def test_report_without_results(tmp_path: Path) -> None:
    report = build_report(tmp_path)
    assert "Aucun résultat" in report


def test_report_with_results(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "model": "efficientnet_b0",
                "test_size": 1500,
                "f1": 0.93,
                "roc_auc": 0.97,
                "recall": 0.95,
                "false_positive_rate": 0.08,
                "latency_ms": 15.2,
                "targets_met": {
                    "f1": True,
                    "roc_auc": True,
                    "recall": True,
                    "false_positive_rate": False,
                    "latency_ms": True,
                },
                "promoted_to_production": False,
            }
        )
    )
    (tmp_path / "train_metrics.json").write_text(
        json.dumps({"cnn": {"f1": 0.66, "roc_auc": 0.66, "best_epoch": 2}})
    )
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "roc_curve.png").write_bytes(b"png")

    output = tmp_path / "report.md"
    main(["--reports-dir", str(tmp_path), "--output", str(output)])
    report = output.read_text(encoding="utf-8")

    assert "`efficientnet_b0`" in report
    assert "| Taux de faux positifs | 0.0800 | < 0.05 | ❌ |" in report
    assert "| F1-score | 0.9300 | ≥ 0.90 | ✅ |" in report
    assert "Non promu" in report
    assert "| `cnn` | 0.6600 | 0.6600 |" in report
    assert "roc_curve.png" in report
    assert "confusion_matrix.png" not in report
