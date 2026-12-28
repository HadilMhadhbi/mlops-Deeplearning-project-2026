"""Étape DVC « features ».

Lit les images produites par l'étape « prepare » et écrit une table de
variables par jeu de données :

- ``reference.csv`` : images d'entraînement, de validation et de test ;
- ``production.csv`` : lot de production simulée, pour la dérive.

Usage :
    python -m deepfake_shield.features.build --params params.yaml
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from deepfake_shield.config import load_params
from deepfake_shield.data.prepare import MANIFEST_NAME
from deepfake_shield.features.image_features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    compression_level,
    content_features,
    resolution_class,
)

FEATURE_COLUMNS = ["path", "split", "label", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]


def build_features(images_dir: Path) -> list[dict[str, Any]]:
    """Calcule les 12 variables de chaque image listée dans le manifeste.

    Args:
        images_dir: Dossier produit par l'étape « prepare ».

    Returns:
        Une ligne par image, avec les colonnes de ``FEATURE_COLUMNS``.
    """
    with open(images_dir / MANIFEST_NAME, newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))

    rows: list[dict[str, Any]] = []
    for item in manifest:
        with Image.open(images_dir / item["path"]) as image:
            features = content_features(image)
        quality = int(item["qualite_jpeg"]) if item["qualite_jpeg"] else None
        width, height = int(item["largeur"]), int(item["hauteur"])
        rows.append(
            {
                "path": item["path"],
                "split": item["split"],
                "label": int(item["label"]),
                **features,
                "largeur": width,
                "taille_fichier": int(item["taille_fichier"]),
                "format": item["format"],
                "niveau_compression": compression_level(quality),
                "resolution": resolution_class(width, height),
                "source": item["source"],
            }
        )
    return rows


def write_csv(rows: Sequence[dict[str, Any]], destination: Path) -> None:
    """Écrit les lignes de variables dans un fichier CSV."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def run(params: dict[str, Any]) -> None:
    """Exécute l'étape d'extraction des variables."""
    prepare_cfg = params["prepare"]
    output_dir = Path(params["features"]["output_dir"])
    reference = build_features(Path(prepare_cfg["output_dir"]))
    production = build_features(Path(prepare_cfg["drift_output_dir"]))
    write_csv(reference, output_dir / "reference.csv")
    write_csv(production, output_dir / "production.csv")
    print(
        f"Variables extraites : {len(reference)} lignes de référence, "
        f"{len(production)} de production."
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml", help="Fichier de paramètres")
    args = parser.parse_args(argv)
    run(load_params(args.params))


if __name__ == "__main__":
    main()
