"""Flow Prefect de réentraînement.

Relance le pipeline DVC (``prepare → features → train → evaluate``) avec
``dvc exp run``. Si ``include_production_data`` est vrai, des images du
dataset de production sont ajoutées à l'entraînement
(``prepare.drift_train_per_class``) pour que le modèle s'adapte à la dérive.
L'étape « evaluate » promeut le nouveau champion en ``production`` dans le
MLflow Model Registry s'il atteint les objectifs.

Lancement manuel :
    python -m pipelines.retraining_flow
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task

METRICS_PATH = Path("reports/metrics.json")


@task(retries=2, retry_delay_seconds=30)
def run_command(command: list[str]) -> str:
    """Exécute une commande ; échoue (et réessaie) si son code de retour n'est pas 0."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if completed.stdout:
        logger.info(completed.stdout[-4000:])
    if completed.returncode != 0:
        raise RuntimeError(
            f"Échec de « {' '.join(command)} » (code {completed.returncode}) :\n"
            f"{completed.stderr[-4000:]}"
        )
    return completed.stdout


@task
def read_evaluation(path: Path = METRICS_PATH) -> dict[str, Any]:
    """Lit les métriques de test du nouveau champion."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@flow(name="reentrainement-deepfake-shield", log_prints=True)
def retraining_flow(
    include_production_data: bool = True,
    production_per_class: int = 500,
    push_to_remote: bool = True,
) -> dict[str, Any]:
    """Réentraîne les modèles et met à jour le Model Registry.

    Args:
        include_production_data: Ajoute des images de production à l'entraînement.
        production_per_class: Nombre d'images de production ajoutées par classe.
        push_to_remote: Envoie les nouvelles données et le modèle vers le stockage DVC.

    Returns:
        Les métriques de test du nouveau champion.
    """
    per_class = production_per_class if include_production_data else 0
    run_command(["dvc", "exp", "run", "--set-param", f"prepare.drift_train_per_class={per_class}"])
    if push_to_remote:
        run_command(["dvc", "push"])
    metrics = read_evaluation()
    status = "promu en production" if metrics.get("promoted_to_production") else "non promu"
    print(f"Nouveau champion {metrics.get('model')} : F1 test = {metrics.get('f1'):.4f} ({status})")
    return metrics


if __name__ == "__main__":
    retraining_flow()
