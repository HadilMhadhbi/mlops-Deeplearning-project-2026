"""Microservice FastAPI de détection des deepfakes.

Endpoints :
    GET  /health         État du service et du modèle chargé
    POST /predict        Analyse d'une image (multipart, champ ``file``)
    POST /predict/batch  Analyse d'un lot d'images (multipart, champ ``files``)
    GET  /metrics        Métriques au format Prometheus (OpenMetrics)

La documentation Swagger est servie sur ``/docs``.

Lancement local :
    uvicorn deepfake_shield.api.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import io
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from deepfake_shield import __version__
from deepfake_shield.api.schemas import (
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
)
from deepfake_shield.inference import Prediction, Predictor

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MIN_IMAGE_SIDE = 32
ERROR_RESPONSES = {
    code: {"model": ErrorResponse} for code in (400, 413, 415, 422, 503)
}  # documentation Swagger


class ApiMetrics:
    """Métriques Prometheus de l'API, dans un registre propre à chaque application."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.predictions = Counter(
            "deepfake_predictions",
            "Nombre d'images analysées, par classe prédite",
            ["label"],
            registry=self.registry,
        )
        self.errors = Counter(
            "deepfake_request_errors",
            "Requêtes refusées, par motif",
            ["reason"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "deepfake_inference_latency_seconds",
            "Durée de l'inférence d'une requête",
            ["endpoint"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.probability = Histogram(
            "deepfake_probability_fake",
            "Distribution des probabilités d'être fake (suivi de la dérive des prédictions)",
            buckets=tuple(i / 10 for i in range(1, 10)),
            registry=self.registry,
        )
        self.drift_share = Gauge(
            "deepfake_drift_share",
            "Part des variables en dérive lors de la dernière analyse",
            registry=self.registry,
        )
        self.drift_max_psi = Gauge(
            "deepfake_drift_max_psi", "PSI maximal de la dernière analyse", registry=self.registry
        )
        self.drift_critical = Gauge(
            "deepfake_drift_critical",
            "1 si la dernière analyse a détecté une dérive critique",
            registry=self.registry,
        )
        self.feature_psi = Gauge(
            "deepfake_feature_psi",
            "PSI de chaque variable lors de la dernière analyse",
            ["feature"],
            registry=self.registry,
        )
        self.drift_timestamp = Gauge(
            "deepfake_drift_report_timestamp_seconds",
            "Date (epoch) du dernier rapport de dérive lu",
            registry=self.registry,
        )
        self._drift_mtime: float | None = None

    def refresh_drift(self, report_path: Path) -> None:
        """Met à jour les jauges de dérive si le rapport a changé depuis la dernière lecture."""
        try:
            mtime = report_path.stat().st_mtime
        except OSError:
            return
        if mtime == self._drift_mtime:
            return
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self._drift_mtime = mtime
        self.drift_share.set(report.get("drift_share", 0.0))
        self.drift_max_psi.set(report.get("max_psi", 0.0))
        self.drift_critical.set(1.0 if report.get("critical") else 0.0)
        self.drift_timestamp.set(mtime)
        for feature in report.get("features", []):
            self.feature_psi.labels(feature=feature["feature"]).set(feature["psi"])


def create_app(predictor_loader: Callable[[], Predictor] = Predictor.from_env) -> FastAPI:
    """Crée l'application FastAPI.

    Args:
        predictor_loader: Fonction qui charge le modèle au démarrage. Si elle
            échoue (modèle absent), l'API démarre en mode dégradé : ``/health``
            le signale et les prédictions renvoient 503.

    Returns:
        L'application prête à être servie par uvicorn.
    """
    max_upload_bytes = int(float(os.environ.get("MAX_UPLOAD_MB", "5")) * 1024 * 1024)
    max_batch_size = int(os.environ.get("MAX_BATCH_SIZE", "16"))
    drift_report_path = Path(os.environ.get("DRIFT_REPORT_PATH", "reports/drift/latest.json"))
    metrics = ApiMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.predictor = predictor_loader()
            app.state.load_error = None
        except Exception as error:  # noqa: BLE001 - le service doit démarrer quand même
            app.state.predictor = None
            app.state.load_error = str(error)
        yield

    app = FastAPI(
        title="DeepFake Shield AI",
        description="Détection des images de visages deepfake (réelle / fake).",
        version=__version__,
        lifespan=lifespan,
    )

    def get_predictor(request: Request) -> Predictor:
        predictor = request.app.state.predictor
        if predictor is None:
            metrics.errors.labels(reason="model_unavailable").inc()
            raise HTTPException(
                503,
                f"Modèle non chargé : {request.app.state.load_error}",
            )
        return predictor

    def reject(code: int, reason: str, detail: str) -> HTTPException:
        metrics.errors.labels(reason=reason).inc()
        return HTTPException(code, detail)

    async def read_image(upload: UploadFile) -> Image.Image:
        """Valide le fichier envoyé et le décode en image."""
        if upload.content_type not in ALLOWED_CONTENT_TYPES:
            raise reject(
                415,
                "unsupported_type",
                f"Type non supporté : {upload.content_type}. "
                f"Types acceptés : {', '.join(sorted(ALLOWED_CONTENT_TYPES))}.",
            )
        data = await upload.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise reject(
                413,
                "too_large",
                f"Fichier trop volumineux (maximum {max_upload_bytes // (1024 * 1024)} Mo).",
            )
        if not data:
            raise reject(400, "empty", "Fichier vide.")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError) as error:
            raise reject(400, "invalid_image", "Image illisible ou corrompue.") from error
        if min(image.size) < MIN_IMAGE_SIDE:
            raise reject(
                422,
                "too_small",
                f"Image trop petite : {image.size[0]}x{image.size[1]} "
                f"(minimum {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE}).",
            )
        return image

    def to_response(
        prediction: Prediction, filename: str | None, predictor: Predictor
    ) -> PredictionResponse:
        metrics.predictions.labels(label=prediction.label).inc()
        metrics.probability.observe(prediction.probability_fake)
        return PredictionResponse(
            filename=filename,
            label=prediction.label,
            is_fake=prediction.is_fake,
            probability_fake=round(prediction.probability_fake, 6),
            threshold=predictor.threshold,
            action="bloquer" if prediction.is_fake else "autoriser",
            model_name=predictor.model_name,
        )

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(request: Request) -> HealthResponse:
        """Indique si le service est prêt et quel modèle il utilise."""
        predictor: Predictor | None = request.app.state.predictor
        deployment = os.environ.get("DEPLOYMENT_COLOR")
        if predictor is None:
            return HealthResponse(status="degraded", model_loaded=False, deployment=deployment)
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=predictor.model_name,
            model_version=predictor.model_version,
            threshold=predictor.threshold,
            image_size=predictor.image_size,
            deployment=deployment,
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses=ERROR_RESPONSES,
        tags=["prédiction"],
    )
    async def predict(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
        """Analyse une image et indique s'il s'agit d'un deepfake."""
        predictor = get_predictor(request)
        image = await read_image(file)
        with metrics.latency.labels(endpoint="predict").time():
            prediction = predictor.predict([image])[0]
        return to_response(prediction, file.filename, predictor)

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        responses=ERROR_RESPONSES,
        tags=["prédiction"],
    )
    async def predict_batch(
        request: Request, files: list[UploadFile] = File(...)
    ) -> BatchPredictionResponse:
        """Analyse un lot d'images en une seule inférence."""
        predictor = get_predictor(request)
        if len(files) > max_batch_size:
            raise reject(
                413,
                "batch_too_large",
                f"Trop d'images : {len(files)} (maximum {max_batch_size}).",
            )
        images = [await read_image(upload) for upload in files]
        start = time.perf_counter()
        with metrics.latency.labels(endpoint="predict_batch").time():
            predictions = predictor.predict(images)
        latency_ms = (time.perf_counter() - start) * 1000
        responses = [
            to_response(prediction, upload.filename, predictor)
            for prediction, upload in zip(predictions, files)
        ]
        return BatchPredictionResponse(
            count=len(responses),
            fake_count=sum(response.is_fake for response in responses),
            predictions=responses,
            latency_ms=round(latency_ms, 3),
        )

    @app.get("/metrics", tags=["service"], include_in_schema=False)
    def prometheus_metrics() -> Response:
        """Expose les métriques au format Prometheus (dont la dernière analyse de dérive)."""
        metrics.refresh_drift(drift_report_path)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
