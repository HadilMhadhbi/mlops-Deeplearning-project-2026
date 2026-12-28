"""Données synthétiques pour les tests : de petits datasets réel / fake."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter


def make_image(seed: int, size: int = 64, blur: float = 0.0) -> Image.Image:
    """Crée une image RGB de bruit aléatoire, éventuellement floutée."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, "RGB")
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    return image


def _jpeg_bytes(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def dataset_members(splits: dict[str, str], per_folder: int) -> dict[str, bytes]:
    """Construit les fichiers d'un dataset : ``{chemin relatif: octets}``.

    Args:
        splits: Nom de split -> casse des dossiers de classe (``lower`` ou ``title``).
        per_folder: Nombre d'images par dossier split/classe.
    """
    members: dict[str, bytes] = {}
    seed = 0
    for split, case in splits.items():
        for label in ("real", "fake"):
            folder = label if case == "lower" else label.title()
            for index in range(per_folder):
                seed += 1
                image = make_image(seed, blur=1.5 if label == "fake" else 0.0)
                members[f"{split}/{folder}/{index:03d}.jpg"] = _jpeg_bytes(image)
    members["README.txt"] = b"fichier ignore"
    return members


@pytest.fixture
def folder_dataset(tmp_path: Path) -> Path:
    """Dataset au format 140k Real and Fake Faces (dossier décompressé)."""
    root = tmp_path / "real_vs_fake" / "real-vs-fake"
    members = dataset_members({"train": "lower", "valid": "lower", "test": "lower"}, 6)
    for member, data in members.items():
        destination = root / member
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    return root


@pytest.fixture
def zip_dataset(tmp_path: Path) -> Path:
    """Dataset au format Deepfake and Real Images (archive zip)."""
    archive_path = tmp_path / "drift.zip"
    members = dataset_members({"Train": "title", "Validation": "title", "Test": "title"}, 4)
    with zipfile.ZipFile(archive_path, "w") as archive:
        for member, data in members.items():
            archive.writestr(f"Dataset/{member}", data)
    return archive_path


@pytest.fixture
def params_factory(tmp_path: Path, folder_dataset: Path, zip_dataset: Path) -> Callable[..., dict]:
    """Construit des paramètres de pipeline pointant vers les datasets de test."""

    def factory(**prepare_overrides: object) -> dict:
        prepare = {
            "seed": 42,
            "image_size": 32,
            "jpeg_quality": 95,
            "per_class": {"train": 4, "valid": 1, "test": 1},
            "drift_per_class": 3,
            "output_dir": str(tmp_path / "out" / "processed"),
            "drift_output_dir": str(tmp_path / "out" / "drift"),
        }
        prepare.update(prepare_overrides)
        return {
            "data": {
                "main_source": {"name": "principal", "path": str(folder_dataset)},
                "drift_source": {"name": "derive", "path": str(zip_dataset)},
            },
            "prepare": prepare,
            "features": {"output_dir": str(tmp_path / "out" / "features")},
        }

    return factory
