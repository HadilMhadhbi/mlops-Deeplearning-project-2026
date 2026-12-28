"""Configuration de MLflow (Tracking et Model Registry)."""

from __future__ import annotations

import os
from typing import Any

import mlflow


def configure_mlflow(cfg: dict[str, Any]) -> None:
    """Pointe MLflow vers le bon serveur et la bonne expérience.

    La variable d'environnement ``MLFLOW_TRACKING_URI`` est prioritaire sur
    ``params.yaml`` : elle permet de viser le serveur ``http://127.0.0.1:5000``
    sans modifier les paramètres versionnés.

    Args:
        cfg: Section ``mlflow`` de ``params.yaml``.
    """
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["tracking_uri"]))
    mlflow.set_experiment(cfg["experiment"])
