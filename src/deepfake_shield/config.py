"""Chargement des paramètres du projet (params.yaml)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml


def protect_console() -> None:
    """Évite les plantages d'affichage sur une console Windows (encodage cp1252).

    Les bibliothèques (PyTorch, MLflow) affichent parfois des emojis : un
    caractère impossible à afficher est alors remplacé au lieu de lever une erreur.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Lit le fichier YAML des paramètres et le renvoie sous forme de dictionnaire.

    Args:
        path: Chemin du fichier de paramètres.

    Returns:
        Les paramètres du projet.

    Raises:
        ValueError: Si le fichier ne contient pas un dictionnaire YAML.
    """
    with open(path, encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    if not isinstance(params, dict):
        raise ValueError(f"Fichier de paramètres invalide : {path}")
    return params
