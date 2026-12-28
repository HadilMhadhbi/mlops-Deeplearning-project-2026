"""Inférence avec le modèle champion exporté en ONNX.

Ce module n'importe ni PyTorch ni scikit-learn : l'API (et son image Docker)
n'a besoin que de NumPy, Pillow et ONNX Runtime. Le prétraitement est
identique à celui de l'entraînement (``deepfake_shield.models.dataset``) ;
un test vérifie que les deux donnent exactement le même résultat.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LABEL_NAMES = {0: "real", 1: "fake"}
DEFAULT_MODEL_PATH = "models/champion.onnx"
DEFAULT_INFO_PATH = "models/champion.json"


def preprocess(image: Image.Image, image_size: int) -> np.ndarray:
    """Convertit une image en tableau normalisé ``(3, image_size, image_size)``."""
    rgb = image.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), Image.Resampling.LANCZOS)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Transforme des logits en probabilités d'être « fake »."""
    return 1.0 / (1.0 + np.exp(-logits))


@dataclass(frozen=True)
class Prediction:
    """Prédiction pour une image."""

    probability_fake: float
    label: str

    @property
    def is_fake(self) -> bool:
        """``True`` si l'image est classée fake."""
        return self.label == "fake"


class Predictor:
    """Charge le modèle ONNX et ses métadonnées, puis prédit des lots d'images.

    Args:
        model_path: Fichier ``.onnx`` du champion.
        info_path: Fichier ``champion.json`` (nom du modèle, version, seuil,
            taille d'image). Facultatif.
        threshold: Seuil de décision ; par défaut celui de ``champion.json`` ou 0,5.
        image_size: Côté des images ; par défaut celui de ``champion.json`` ou 128.

    Raises:
        FileNotFoundError: Si le modèle ONNX est introuvable.
    """

    def __init__(
        self,
        model_path: str | Path,
        info_path: str | Path | None = None,
        threshold: float | None = None,
        image_size: int | None = None,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {model_path}")
        info: dict[str, Any] = {}
        if info_path is not None and Path(info_path).exists():
            info = json.loads(Path(info_path).read_text(encoding="utf-8"))
        self.model_name: str = info.get("model", model_path.stem)
        self.model_version: str | None = info.get("registered_version")
        self.threshold: float = float(
            threshold if threshold is not None else info.get("threshold", 0.5)
        )
        self.image_size: int = int(image_size or info.get("image_size", 128))
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    @classmethod
    def from_env(cls) -> Predictor:
        """Construit le prédicteur à partir des variables ``MODEL_PATH`` et ``MODEL_INFO_PATH``."""
        threshold = os.environ.get("DECISION_THRESHOLD")
        return cls(
            os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH),
            os.environ.get("MODEL_INFO_PATH", DEFAULT_INFO_PATH),
            threshold=float(threshold) if threshold else None,
        )

    def predict_proba(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Renvoie la probabilité d'être fake de chaque image."""
        if not images:
            return np.empty(0, dtype=np.float32)
        batch = np.stack([preprocess(image, self.image_size) for image in images])
        logits = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        return sigmoid(np.asarray(logits, dtype=np.float64).reshape(-1))

    def predict(self, images: Sequence[Image.Image]) -> list[Prediction]:
        """Classe chaque image en ``real`` ou ``fake`` selon le seuil."""
        return [
            Prediction(float(probability), LABEL_NAMES[int(probability >= self.threshold)])
            for probability in self.predict_proba(images)
        ]
