"""Simulateur de dérive : construit des lots de production plus ou moins dérivés.

Deux façons de produire de la dérive, combinables :

1. **Changement de source** : une part ``drift_ratio`` du lot vient du dataset
   « Deepfake and Real Images » (autres techniques de génération), le reste
   des images de référence.
2. **Dégradation des images** : compression JPEG plus forte et flou gaussien,
   appliqués à de vraies images ; leurs 12 variables sont recalculées avec
   exactement la même chaîne que le pipeline DVC.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from deepfake_shield.data.prepare import estimate_jpeg_quality
from deepfake_shield.features.image_features import (
    compression_level,
    content_features,
    resolution_class,
)


def image_feature_row(
    data: bytes, source: str, image_size: int = 128, jpeg_quality: int = 95
) -> dict[str, Any]:
    """Calcule les 12 variables d'une image brute, comme le pipeline DVC.

    Les métadonnées viennent du fichier d'origine ; les variables de contenu
    sont calculées après redimensionnement et réencodage, comme dans les
    étapes « prepare » puis « features ».

    Args:
        data: Octets du fichier image.
        source: Valeur de la variable ``source``.
        image_size: Côté après redimensionnement.
        jpeg_quality: Qualité JPEG du réencodage.

    Returns:
        Les 12 variables.
    """
    with Image.open(io.BytesIO(data)) as image:
        image_format = image.format or "INCONNU"
        width, height = image.size
        quality = estimate_jpeg_quality(image)
        resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, "JPEG", quality=jpeg_quality)
    with Image.open(buffer) as processed:
        features = content_features(processed)
    return {
        **features,
        "largeur": width,
        "taille_fichier": len(data),
        "format": image_format,
        "niveau_compression": compression_level(quality),
        "resolution": resolution_class(width, height),
        "source": source,
    }


def degrade(image: Image.Image, jpeg_quality: int, blur_radius: float) -> bytes:
    """Floute puis compresse fortement une image. Renvoie les octets JPEG obtenus."""
    degraded = image.convert("RGB")
    if blur_radius > 0:
        degraded = degraded.filter(ImageFilter.GaussianBlur(blur_radius))
    buffer = io.BytesIO()
    degraded.save(buffer, "JPEG", quality=jpeg_quality)
    return buffer.getvalue()


class DriftSimulator:
    """Génère des lots de production à partir des tables de variables.

    Args:
        reference: Variables des images de référence.
        drift_pool: Variables des images du dataset de dérive.
        seed: Graine aléatoire.
    """

    def __init__(self, reference: pd.DataFrame, drift_pool: pd.DataFrame, seed: int = 0) -> None:
        if reference.empty or drift_pool.empty:
            raise ValueError("Les deux réservoirs d'images doivent être non vides.")
        self.reference = reference.reset_index(drop=True)
        self.drift_pool = drift_pool.reset_index(drop=True)
        self.rng = np.random.default_rng(seed)

    def batch(self, size: int, drift_ratio: float) -> pd.DataFrame:
        """Tire un lot de ``size`` images dont une part ``drift_ratio`` vient du dataset de dérive.

        Raises:
            ValueError: Si ``drift_ratio`` n'est pas entre 0 et 1.
        """
        if not 0.0 <= drift_ratio <= 1.0:
            raise ValueError(f"drift_ratio doit être entre 0 et 1 : {drift_ratio}")
        n_drift = int(round(size * drift_ratio))
        parts = [
            self._sample(self.reference, size - n_drift),
            self._sample(self.drift_pool, n_drift),
        ]
        batch = pd.concat([part for part in parts if not part.empty], ignore_index=True)
        return batch.sample(frac=1.0, random_state=int(self.rng.integers(2**31))).reset_index(
            drop=True
        )

    def _sample(self, pool: pd.DataFrame, count: int) -> pd.DataFrame:
        if count == 0:
            return pool.iloc[0:0]
        replace = count > len(pool)
        indices = self.rng.choice(len(pool), size=count, replace=replace)
        return pool.iloc[indices]


def degraded_batch(
    image_paths: Sequence[str | Path],
    jpeg_quality: int,
    blur_radius: float,
    source: str = "production_degradee",
) -> pd.DataFrame:
    """Dégrade de vraies images et renvoie leurs 12 variables.

    Args:
        image_paths: Images à dégrader (par exemple des images de référence).
        jpeg_quality: Qualité JPEG appliquée (plus bas = plus compressé).
        blur_radius: Rayon du flou gaussien.
        source: Valeur de la variable ``source`` des images produites.
    """
    rows = []
    for path in image_paths:
        with Image.open(path) as image:
            data = degrade(image, jpeg_quality, blur_radius)
        rows.append(image_feature_row(data, source))
    return pd.DataFrame(rows)
