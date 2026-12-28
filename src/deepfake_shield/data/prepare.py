"""Étape DVC « prepare ».

Tire un sous-ensemble équilibré du dataset principal (train / valid / test) et
un lot de production simulée dans le dataset de dérive. Chaque image est
redimensionnée en ``image_size × image_size`` et enregistrée en JPEG.

Un fichier ``manifest.csv`` décrit chaque image produite, avec les
métadonnées de l'image d'origine (taille du fichier, format, dimensions,
qualité JPEG estimée) qui serviront au suivi de la dérive.

Usage :
    python -m deepfake_shield.data.prepare --params params.yaml
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from deepfake_shield.config import load_params
from deepfake_shield.data.sources import LABEL_NAMES, ImageReader, ImageRef, list_images

MANIFEST_NAME = "manifest.csv"
MANIFEST_COLUMNS = [
    "path",
    "split",
    "label",
    "source",
    "original",
    "taille_fichier",
    "format",
    "largeur",
    "hauteur",
    "qualite_jpeg",
]
PRODUCTION_SPLIT = "production"

# Table de quantification de luminance standard (JPEG, annexe K) :
# sert de référence pour estimer la qualité JPEG d'une image.
_STD_LUMINANCE_TABLE = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)  # fmt: skip
_STD_LUMINANCE_SUM = sum(_STD_LUMINANCE_TABLE)


def estimate_jpeg_quality(image: Image.Image) -> int | None:
    """Estime la qualité JPEG (1 à 100) d'une image à partir de ses tables.

    Args:
        image: Image ouverte avec Pillow, avant toute conversion.

    Returns:
        La qualité estimée, ou ``None`` si l'image n'est pas un JPEG.
    """
    tables = getattr(image, "quantization", None)
    if not tables or 0 not in tables:
        return None
    scale = 100.0 * sum(tables[0]) / _STD_LUMINANCE_SUM
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return int(round(min(100.0, max(1.0, quality))))


def _group(refs: Sequence[ImageRef]) -> dict[tuple[str, int], list[ImageRef]]:
    groups: dict[tuple[str, int], list[ImageRef]] = defaultdict(list)
    for ref in refs:
        groups[(ref.split, ref.label)].append(ref)
    return groups


def sample_balanced(
    refs: Sequence[ImageRef], per_class: dict[str, int], rng: random.Random
) -> list[ImageRef]:
    """Tire, pour chaque split, le même nombre d'images réelles et fake.

    Args:
        refs: Images disponibles.
        per_class: Nombre d'images par classe pour chaque split.
        rng: Générateur aléatoire (graine fixée pour la reproductibilité).

    Returns:
        Les images tirées, split par split.

    Raises:
        ValueError: S'il n'y a pas assez d'images dans un split ou une classe.
    """
    groups = _group(refs)
    selected: list[ImageRef] = []
    for split, count in per_class.items():
        for label in sorted(LABEL_NAMES):
            pool = groups.get((split, label), [])
            if len(pool) < count:
                raise ValueError(
                    f"Pas assez d'images pour {split}/{LABEL_NAMES[label]} : "
                    f"{len(pool)} disponibles, {count} demandées."
                )
            selected.extend(rng.sample(pool, count))
    return selected


def sample_production(
    refs: Sequence[ImageRef], per_class: int, rng: random.Random
) -> list[ImageRef]:
    """Tire le lot de production simulée, tous splits confondus.

    Args:
        refs: Images du dataset de dérive.
        per_class: Nombre d'images réelles et d'images fake à tirer.
        rng: Générateur aléatoire.

    Returns:
        Les images tirées, avec le split ``production``.
    """
    pooled = [replace(ref, split=PRODUCTION_SPLIT) for ref in refs]
    return sample_balanced(pooled, {PRODUCTION_SPLIT: per_class}, rng)


def sample_extra(
    refs: Sequence[ImageRef], per_class: dict[str, int], rng: random.Random
) -> list[ImageRef]:
    """Tire un échantillon équilibré dans une source d'entraînement supplémentaire.

    Si la source n'a pas de split ``valid``, il est prélevé dans ``train``,
    sans image commune entre les deux. Si une classe est absente de ``train``,
    les trois splits sont tirés de toutes les images de la source, toujours
    sans image commune.

    Args:
        refs: Images de la source.
        per_class: Nombre d'images par classe pour chaque split.
        rng: Générateur aléatoire.

    Returns:
        Les images tirées.
    """
    present = _group(refs)
    if any(not present.get(("train", label)) for label in LABEL_NAMES):
        refs = list(refs)
        rng.shuffle(refs)
        pooled: list[ImageRef] = []
        for label in sorted(LABEL_NAMES):
            pool = [ref for ref in refs if ref.label == label]
            start = 0
            for split, count in per_class.items():
                pooled += [replace(ref, split=split) for ref in pool[start : start + count]]
                start += count
        refs = pooled
    elif not any(ref.split == "valid" for ref in refs):
        groups = _group(refs)
        refs = [ref for ref in refs if ref.split != "train"]
        for label in sorted(LABEL_NAMES):
            pool = list(groups.get(("train", label), []))
            rng.shuffle(pool)
            count = per_class.get("valid", 0)
            refs += [replace(ref, split="valid") for ref in pool[:count]]
            refs += pool[count:]
    return sample_balanced(refs, per_class, rng)


def export_images(
    refs: Sequence[ImageRef],
    output_dir: Path,
    image_size: int,
    jpeg_quality: int,
    reader: ImageReader,
) -> list[dict[str, Any]]:
    """Redimensionne les images, les enregistre et écrit ``manifest.csv``.

    Args:
        refs: Images à exporter.
        output_dir: Dossier de sortie (vidé au préalable).
        image_size: Côté des images carrées produites, en pixels.
        jpeg_quality: Qualité JPEG des images produites.
        reader: Lecteur des images brutes.

    Returns:
        Les lignes du manifeste.
    """
    if output_dir.exists():
        shutil.rmtree(output_dir)
    rows: list[dict[str, Any]] = []
    for index, ref in enumerate(refs):
        data = reader.read(ref)
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format or "INCONNU"
            width, height = image.size
            quality = estimate_jpeg_quality(image)
            resized = image.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.LANCZOS
            )
        relative = Path(ref.split) / LABEL_NAMES[ref.label] / f"{index:06d}.jpg"
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        resized.save(destination, "JPEG", quality=jpeg_quality)
        rows.append(
            {
                "path": relative.as_posix(),
                "split": ref.split,
                "label": ref.label,
                "source": ref.source,
                "original": ref.member,
                "taille_fichier": len(data),
                "format": image_format,
                "largeur": width,
                "hauteur": height,
                "qualite_jpeg": "" if quality is None else quality,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / MANIFEST_NAME, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run(params: dict[str, Any]) -> None:
    """Exécute l'étape de préparation à partir des paramètres du projet."""
    data_cfg = params["data"]
    cfg = params["prepare"]
    rng = random.Random(cfg["seed"])

    main_source = data_cfg["main_source"]
    drift_source = data_cfg["drift_source"]
    main_refs = list_images(main_source["name"], main_source["path"])
    drift_refs = list_images(drift_source["name"], drift_source["path"])

    selected = sample_balanced(main_refs, cfg["per_class"], rng)
    production = sample_production(drift_refs, cfg["drift_per_class"], rng)

    # Tirées après le dataset principal : son échantillon reste identique.
    for source in data_cfg.get("extra_sources") or []:
        extra_refs = list_images(source["name"], source["path"])
        # La source peut aussi servir à la production simulée : pas d'image commune.
        reserved = {(ref.container, ref.member) for ref in production}
        extra_refs = [ref for ref in extra_refs if (ref.container, ref.member) not in reserved]
        selected += sample_extra(extra_refs, source["per_class"], rng)

    with ImageReader() as reader:
        rows = export_images(
            selected, Path(cfg["output_dir"]), cfg["image_size"], cfg["jpeg_quality"], reader
        )
        drift_rows = export_images(
            production,
            Path(cfg["drift_output_dir"]),
            cfg["image_size"],
            cfg["jpeg_quality"],
            reader,
        )
    print(
        f"{len(rows)} images de référence et {len(drift_rows)} images de production "
        f"préparées en {cfg['image_size']}x{cfg['image_size']}."
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml", help="Fichier de paramètres")
    args = parser.parse_args(argv)
    run(load_params(args.params))


if __name__ == "__main__":
    main()
