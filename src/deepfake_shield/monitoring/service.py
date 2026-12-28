"""Analyse de dérive de bout en bout : lot de production → tests → rapports.

Fichiers écrits dans ``monitoring.reports_dir`` (``reports/drift`` par défaut) :

- ``latest.json`` : dernier rapport, lu par l'API pour l'exposer à Prometheus ;
- ``drift_report.html`` : rapport HTML interactif ;
- ``history.csv`` : historique des analyses (une ligne par exécution).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from deepfake_shield.monitoring.drift import DriftReport, detect_drift
from deepfake_shield.monitoring.html_report import write_html
from deepfake_shield.monitoring.simulator import DriftSimulator

LATEST_REPORT = "latest.json"
HTML_REPORT = "drift_report.html"
HISTORY = "history.csv"
HISTORY_COLUMNS = ["timestamp", "drift_ratio", "batch_size", "drift_share", "max_psi", "critical"]


@dataclass
class MonitoringResult:
    """Résultat d'une analyse de dérive."""

    report: DriftReport
    drift_ratio: float
    json_path: Path
    html_path: Path

    def summary(self) -> dict[str, Any]:
        """Résumé sérialisable (sorties des flows Prefect, journaux)."""
        return {
            "drift_ratio": self.drift_ratio,
            "drift_share": self.report.drift_share,
            "max_psi": self.report.max_psi,
            "critical": self.report.critical,
            "reasons": self.report.reasons,
            "drifted_features": [f.feature for f in self.report.features if f.drifted],
            "html_report": str(self.html_path),
        }


def load_feature_tables(features_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge la référence (images d'entraînement) et le réservoir de production."""
    features_dir = Path(features_dir)
    reference = pd.read_csv(features_dir / "reference.csv")
    production = pd.read_csv(features_dir / "production.csv")
    return reference[reference["split"] == "train"].reset_index(drop=True), production


def save_reports(
    report: DriftReport,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    reports_dir: str | Path,
    drift_ratio: float,
) -> MonitoringResult:
    """Écrit ``latest.json``, le rapport HTML et une ligne d'historique."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    json_path = reports_dir / LATEST_REPORT
    payload = {"timestamp": timestamp, "drift_ratio": drift_ratio, **report.to_dict()}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = write_html(report, reference, current, reports_dir / HTML_REPORT)

    history_path = reports_dir / HISTORY
    new_file = not history_path.exists()
    with open(history_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": timestamp,
                "drift_ratio": drift_ratio,
                "batch_size": report.current_size,
                "drift_share": round(report.drift_share, 4),
                "max_psi": round(report.max_psi, 4),
                "critical": report.critical,
            }
        )
    return MonitoringResult(report, drift_ratio, json_path, html_path)


def run_monitoring(
    params: dict[str, Any],
    drift_ratio: float | None = None,
    batch_size: int | None = None,
    seed: int | None = None,
) -> MonitoringResult:
    """Simule un lot de production, mesure la dérive et écrit les rapports.

    Args:
        params: Paramètres du projet (sections ``features`` et ``monitoring``).
        drift_ratio: Part du lot venant du dataset de dérive (défaut : params).
        batch_size: Taille du lot (défaut : params).
        seed: Graine du simulateur (défaut : params).

    Returns:
        Le résultat de l'analyse.
    """
    cfg = params["monitoring"]
    drift_ratio = cfg["drift_ratio"] if drift_ratio is None else drift_ratio
    batch_size = cfg["batch_size"] if batch_size is None else batch_size
    seed = cfg["seed"] if seed is None else seed

    reference, production = load_feature_tables(params["features"]["output_dir"])
    batch = DriftSimulator(reference, production, seed=seed).batch(batch_size, drift_ratio)
    report = detect_drift(
        reference,
        batch,
        alpha=cfg["alpha"],
        psi_drift=cfg["psi_drift"],
        psi_critical=cfg["psi_critical"],
        drift_share_threshold=cfg["drift_share_threshold"],
        key_features=cfg["key_features"],
    )
    return save_reports(report, reference, batch, cfg["reports_dir"], drift_ratio)
