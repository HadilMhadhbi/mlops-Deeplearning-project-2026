"""Déploiement Blue/Green sans interruption de l'API DeepFake Shield.

Deux conteneurs d'API tournent en parallèle (``api-blue`` et ``api-green``)
derrière un proxy Nginx. Un déploiement :

1. copie le modèle champion (``models/``) dans le dossier de la couleur inactive ;
2. (re)démarre ce conteneur ;
3. attend que son ``/health`` réponde avec le modèle chargé ;
4. bascule Nginx vers cette couleur (``nginx -s reload``, sans coupure).

L'ancienne couleur reste en marche : ``rollback`` y revient instantanément.
Si le contrôle de santé échoue, le trafic n'est jamais basculé.

Usage :
    python deploy/blue_green.py status
    python deploy/blue_green.py deploy [--models-dir models]
    python deploy/blue_green.py rollback
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_CONF = ROOT / "deploy" / "nginx" / "conf.d" / "upstream.conf"
RELEASES_DIR = ROOT / "deploy" / "releases"
COLORS = ("blue", "green")
HOST_PORTS = {"blue": 8001, "green": 8002}
MODEL_FILES = ("champion.onnx", "champion.json")

Runner = Callable[[Sequence[str]], None]
HealthCheck = Callable[[str], dict[str, Any]]


def run_command(command: Sequence[str]) -> None:
    """Exécute une commande dans le dossier du projet (erreur si elle échoue)."""
    print("$", " ".join(command))
    subprocess.run(list(command), check=True, cwd=ROOT)


def other(color: str) -> str:
    """Renvoie l'autre couleur."""
    return COLORS[1 - COLORS.index(color)]


def render_upstream(color: str) -> str:
    """Contenu de ``upstream.conf`` qui envoie le trafic vers ``color``."""
    return (
        f"# Couleur active : {color} (fichier réécrit par deploy/blue_green.py)\n"
        f"upstream api_active {{\n    server api-{color}:8000;\n}}\n"
    )


def active_color(conf_path: Path = UPSTREAM_CONF, releases_dir: Path = RELEASES_DIR) -> str | None:
    """Couleur qui reçoit le trafic, ou ``None`` si aucun modèle n'est encore déployé."""
    if not conf_path.exists():
        return None
    match = re.search(r"server\s+api-(blue|green):8000", conf_path.read_text(encoding="utf-8"))
    if match is None:
        return None
    color = match.group(1)
    return color if (releases_dir / color / MODEL_FILES[0]).exists() else None


def stage_release(color: str, models_dir: Path, releases_dir: Path = RELEASES_DIR) -> Path:
    """Copie le modèle champion dans le dossier monté par le conteneur ``color``."""
    target = releases_dir / color
    target.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        source = models_dir / name
        if not source.exists():
            raise FileNotFoundError(f"{source} introuvable : lancez d'abord `dvc repro`.")
        shutil.copy2(source, target / name)
    return target


def wait_until_healthy(url: str, timeout: float = 120.0, interval: float = 2.0) -> dict[str, Any]:
    """Interroge ``/health`` jusqu'à ce que le modèle soit chargé.

    Raises:
        TimeoutError: Si le service n'est pas prêt avant ``timeout`` secondes.
    """
    deadline = time.monotonic() + timeout
    last_error = "aucune réponse"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                health = json.loads(response.read())
            if health.get("status") == "ok" and health.get("model_loaded"):
                return health
            last_error = f"réponse {health}"
        except OSError as error:
            last_error = str(error)
        time.sleep(interval)
    raise TimeoutError(f"{url} n'est pas prêt après {timeout:.0f} s ({last_error})")


def switch_traffic(color: str, runner: Runner, conf_path: Path = UPSTREAM_CONF) -> None:
    """Réécrit ``upstream.conf`` et recharge Nginx sans coupure."""
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    conf_path.write_text(render_upstream(color), encoding="utf-8")
    runner(["docker", "compose", "up", "-d", "proxy"])
    runner(["docker", "compose", "exec", "-T", "proxy", "nginx", "-s", "reload"])


def deploy(
    models_dir: Path = ROOT / "models",
    runner: Runner = run_command,
    health_check: HealthCheck = wait_until_healthy,
    conf_path: Path = UPSTREAM_CONF,
    releases_dir: Path = RELEASES_DIR,
) -> str:
    """Déploie le modèle de ``models_dir`` sur la couleur inactive puis bascule le trafic.

    Returns:
        La nouvelle couleur active.
    """
    current = active_color(conf_path, releases_dir)
    target = "blue" if current is None else other(current)
    stage_release(target, models_dir, releases_dir)
    runner(["docker", "compose", "up", "-d", "--build", "--force-recreate", f"api-{target}"])
    health = health_check(f"http://127.0.0.1:{HOST_PORTS[target]}/health")
    print(f"api-{target} prêt : modèle {health.get('model_name')} v{health.get('model_version')}")
    switch_traffic(target, runner, conf_path)
    print(f"Trafic basculé : {current or 'aucun'} -> {target}")
    return target


def rollback(
    runner: Runner = run_command,
    health_check: HealthCheck = wait_until_healthy,
    conf_path: Path = UPSTREAM_CONF,
    releases_dir: Path = RELEASES_DIR,
) -> str:
    """Revient à la couleur précédente (toujours en marche) après vérification de sa santé.

    Raises:
        RuntimeError: S'il n'y a pas de version précédente.
    """
    current = active_color(conf_path, releases_dir)
    if current is None or not (releases_dir / other(current) / MODEL_FILES[0]).exists():
        raise RuntimeError("Aucune version précédente vers laquelle revenir.")
    target = other(current)
    runner(["docker", "compose", "up", "-d", f"api-{target}"])
    health_check(f"http://127.0.0.1:{HOST_PORTS[target]}/health")
    switch_traffic(target, runner, conf_path)
    print(f"Retour arrière : {current} -> {target}")
    return target


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description="Déploiement Blue/Green de l'API")
    parser.add_argument("action", choices=["status", "deploy", "rollback"])
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args(argv)
    if args.action == "status":
        print(f"Couleur active : {active_color() or 'aucune'}")
    elif args.action == "deploy":
        deploy(args.models_dir)
    else:
        rollback()


if __name__ == "__main__":
    main()
