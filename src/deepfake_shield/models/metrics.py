"""Métriques de classification, objectifs du projet et graphiques d'évaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Transforme des logits en probabilités d'être « fake »."""
    return 1.0 / (1.0 + np.exp(-logits))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """Calcule les métriques ML et métier.

    Args:
        y_true: Labels réels (0 = réelle, 1 = fake).
        y_prob: Probabilités prédites d'être fake.
        threshold: Seuil au-dessus duquel une image est classée fake.

    Returns:
        ``accuracy``, ``precision``, ``recall`` (taux de détection des fakes),
        ``f1``, ``roc_auc`` et ``false_positive_rate`` (vraies images signalées à tort).
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both_classes else float("nan"),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def check_targets(metrics: dict[str, float], targets: dict[str, float]) -> dict[str, bool]:
    """Compare les métriques aux objectifs du synopsis.

    Args:
        metrics: Métriques calculées (dont ``latency_ms`` si disponible).
        targets: Seuils ``min_f1``, ``min_roc_auc``, ``min_recall``,
            ``max_false_positive_rate`` et ``max_latency_ms``.

    Returns:
        Pour chaque objectif, ``True`` s'il est atteint.
    """
    checks = {
        "f1": metrics["f1"] >= targets["min_f1"],
        "roc_auc": metrics["roc_auc"] >= targets["min_roc_auc"],
        "recall": metrics["recall"] >= targets["min_recall"],
        "false_positive_rate": metrics["false_positive_rate"] < targets["max_false_positive_rate"],
    }
    if "latency_ms" in metrics:
        checks["latency_ms"] = metrics["latency_ms"] < targets["max_latency_ms"]
    return checks


def save_evaluation_plots(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, output_dir: Path, title: str
) -> list[Path]:
    """Enregistre la matrice de confusion et la courbe ROC en PNG.

    Returns:
        Les chemins des images créées.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)

    confusion_path = output_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1], display_labels=["Réelle", "Fake"], ax=ax, colorbar=False
    )
    ax.set_title(f"Matrice de confusion — {title}")
    fig.tight_layout()
    fig.savefig(confusion_path, dpi=120)
    plt.close(fig)

    paths = [confusion_path]
    if len(np.unique(y_true)) == 2:
        roc_path = output_dir / "roc_curve.png"
        fig, ax = plt.subplots(figsize=(4.5, 4))
        RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, name=title)
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
        ax.set_title(f"Courbe ROC — {title}")
        fig.tight_layout()
        fig.savefig(roc_path, dpi=120)
        plt.close(fig)
        paths.append(roc_path)
    return paths
