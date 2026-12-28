"""Schémas Pydantic des réponses de l'API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """État du service."""

    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"] = Field(
        description="« ok » si le modèle est chargé, « degraded » sinon"
    )
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    threshold: float | None = None
    image_size: int | None = None
    deployment: str | None = Field(
        default=None, description="Couleur du déploiement Blue/Green (blue ou green)"
    )


class PredictionResponse(BaseModel):
    """Résultat de l'analyse d'une image."""

    model_config = ConfigDict(protected_namespaces=())

    filename: str | None = Field(description="Nom du fichier envoyé")
    label: Literal["real", "fake"] = Field(description="Classe prédite")
    is_fake: bool
    probability_fake: float = Field(ge=0.0, le=1.0, description="Probabilité d'être un deepfake")
    threshold: float = Field(description="Seuil de décision utilisé")
    action: Literal["autoriser", "bloquer"] = Field(
        description="Décision métier : bloquer ou signaler l'image si elle est jugée fake"
    )
    model_name: str


class BatchPredictionResponse(BaseModel):
    """Résultat de l'analyse d'un lot d'images."""

    count: int
    fake_count: int
    predictions: list[PredictionResponse]
    latency_ms: float = Field(description="Durée totale de l'inférence du lot, en millisecondes")


class ErrorResponse(BaseModel):
    """Message d'erreur."""

    detail: str
