"""Calcul des 12 variables qui décrivent une image.

Ces variables ne servent pas d'entrée au CNN, qui lit directement les pixels.
Elles servent à valider les données et à mesurer la dérive (KS pour les
variables numériques, Chi² pour les catégorielles, PSI pour toutes).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

NUMERIC_FEATURES = [
    "luminosite",
    "contraste",
    "nettete",
    "saturation",
    "entropie",
    "energie_hf",
    "largeur",
    "taille_fichier",
]
CATEGORICAL_FEATURES = ["format", "niveau_compression", "resolution", "source"]

# « source » révèle le label : elle sert au suivi de la dérive, jamais au modèle.
LEAKY_FEATURES = ["source"]

# Rayon (en fraction de la demi-taille de l'image) au-delà duquel une
# fréquence est considérée comme « haute ».
HIGH_FREQUENCY_RADIUS = 0.25


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance du Laplacien : plus elle est élevée, plus l'image est nette."""
    laplacian = (
        4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    )
    return float(laplacian.var())


def _entropy(gray: np.ndarray) -> float:
    """Entropie de Shannon (en bits) de l'histogramme des niveaux de gris."""
    histogram = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    probabilities = histogram[histogram > 0] / histogram.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def _high_frequency_energy(gray: np.ndarray) -> float:
    """Part de l'énergie du spectre (FFT) située dans les hautes fréquences."""
    spectrum = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    power = np.abs(spectrum) ** 2
    total = power.sum()
    if total == 0:
        return 0.0
    height, width = gray.shape
    rows, cols = np.ogrid[:height, :width]
    distance = np.hypot(rows - height / 2, cols - width / 2)
    radius = HIGH_FREQUENCY_RADIUS * min(height, width) / 2
    return float(power[distance > radius].sum() / total)


def content_features(image: Image.Image) -> dict[str, float]:
    """Calcule les 6 variables numériques qui dépendent du contenu de l'image.

    Args:
        image: Image Pillow, dans n'importe quel mode.

    Returns:
        Luminosité et contraste (0 à 255), netteté, saturation (0 à 1),
        entropie (0 à 8 bits) et énergie haute fréquence (0 à 1).
    """
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.float64)
    saturation = np.asarray(rgb.convert("HSV"), dtype=np.float64)[..., 1]
    return {
        "luminosite": float(gray.mean()),
        "contraste": float(gray.std()),
        "nettete": _laplacian_variance(gray),
        "saturation": float(saturation.mean() / 255.0),
        "entropie": _entropy(gray),
        "energie_hf": _high_frequency_energy(gray),
    }


def compression_level(jpeg_quality: int | None) -> str:
    """Classe la qualité JPEG estimée en niveau de compression.

    Args:
        jpeg_quality: Qualité JPEG (1 à 100), ou ``None`` si l'image n'est pas un JPEG.

    Returns:
        ``aucune``, ``faible``, ``moyenne`` ou ``forte``.
    """
    if jpeg_quality is None:
        return "aucune"
    if jpeg_quality >= 90:
        return "faible"
    if jpeg_quality >= 70:
        return "moyenne"
    return "forte"


def resolution_class(width: int, height: int) -> str:
    """Classe la résolution d'origine d'après le plus petit côté de l'image.

    Returns:
        ``basse`` (moins de 200 px), ``moyenne`` (moins de 400 px) ou ``haute``.
    """
    side = min(width, height)
    if side < 200:
        return "basse"
    if side < 400:
        return "moyenne"
    return "haute"
