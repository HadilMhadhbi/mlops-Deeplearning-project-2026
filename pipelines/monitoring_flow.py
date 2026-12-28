"""Flow Prefect de surveillance de la dérive, avec boucle de rétroaction.

1. Simule un lot de production (part ``drift_ratio`` issue du dataset de dérive) ;
2. mesure la dérive (KS, Chi², PSI) et écrit les rapports JSON et HTML ;
3. journalise les résultats dans MLflow (expérience de monitoring) ;
4. si la dérive est critique et ``auto_retrain`` est vrai, appelle le flow
   de réentraînement (sous-flow).

Lancement manuel :
    python -m pipelines.monitoring_flow
"""

from __future__ import annotations

from typing import Any

import mlflow
from prefect import flow, get_run_logger, task

from deepfake_shield.config import load_params
from deepfake_shield.monitoring.service import run_monitoring
from deepfake_shield.models.tracking import configure_mlflow

try:
    from pipelines.retraining_flow import retraining_flow
except ModuleNotFoundError:  # chargé par un worker Prefect depuis le dossier pipelines/
    from retraining_flow import retraining_flow  # type: ignore[no-redef]


@task(retries=1, retry_delay_seconds=10)
def measure_drift(
    params: dict[str, Any], drift_ratio: float, batch_size: int, seed: int | None
) -> dict[str, Any]:
    """Simule un lot de production et calcule sa dérive."""
    result = run_monitoring(params, drift_ratio=drift_ratio, batch_size=batch_size, seed=seed)
    summary = result.summary()
    summary["features"] = {f.feature: f.psi for f in result.report.features}
    get_run_logger().info(
        "Dérive : %.0f %% des variables, PSI max %.3f, critique : %s",
        100 * summary["drift_share"],
        summary["max_psi"],
        summary["critical"],
    )
    return summary


@task
def log_to_mlflow(params: dict[str, Any], summary: dict[str, Any]) -> str:
    """Enregistre l'analyse dans l'expérience MLflow de monitoring."""
    configure_mlflow({**params["mlflow"], "experiment": params["monitoring"]["mlflow_experiment"]})
    with mlflow.start_run(run_name=f"derive-{summary['drift_ratio']:.2f}") as run:
        mlflow.log_params({"drift_ratio": summary["drift_ratio"]})
        mlflow.log_metrics(
            {
                "drift_share": summary["drift_share"],
                "max_psi": summary["max_psi"],
                "critical": float(summary["critical"]),
                **{f"psi_{name}": value for name, value in summary["features"].items()},
            }
        )
        mlflow.log_artifact(summary["html_report"], artifact_path="drift")
    return run.info.run_id


@flow(name="surveillance-derive-deepfake-shield", log_prints=True)
def drift_monitoring_flow(
    drift_ratio: float = 1.0,
    batch_size: int = 1000,
    seed: int | None = None,
    auto_retrain: bool = True,
    params_path: str = "params.yaml",
) -> dict[str, Any]:
    """Surveille la dérive et déclenche le réentraînement si elle est critique.

    Args:
        drift_ratio: Part du lot issue du dataset de dérive (0 = aucune dérive).
        batch_size: Nombre d'images du lot de production simulé.
        seed: Graine du simulateur (``None`` : celle de ``params.yaml``).
        auto_retrain: Déclenche le réentraînement en cas de dérive critique.
        params_path: Fichier de paramètres du projet.

    Returns:
        Le résumé de l'analyse, et les métriques du nouveau modèle si réentraînement.
    """
    params = load_params(params_path)
    summary = measure_drift(params, drift_ratio, batch_size, seed)
    log_to_mlflow(params, summary)

    if summary["critical"] and auto_retrain:
        print(f"Dérive critique ({'; '.join(summary['reasons'])}) : réentraînement.")
        retraining_cfg = params["monitoring"]["retraining"]
        summary["retraining"] = retraining_flow(
            include_production_data=retraining_cfg["include_production_data"],
            production_per_class=retraining_cfg["production_per_class"],
        )
    elif summary["critical"]:
        print("Dérive critique, mais réentraînement automatique désactivé.")
    else:
        print("Pas de dérive critique : le modèle en production est conservé.")
    return summary


if __name__ == "__main__":
    drift_monitoring_flow()
