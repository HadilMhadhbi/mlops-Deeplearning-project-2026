"""Tests de l'inférence ONNX et de l'API FastAPI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deepfake_shield.api.app import create_app
from deepfake_shield.inference import Predictor, preprocess
from deepfake_shield.models import dataset
from deepfake_shield.models.architectures import build_model
from deepfake_shield.models.train import export_onnx
from tests.conftest import make_image

IMAGE_SIZE = 32


@pytest.fixture(scope="module")
def model_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Petit modèle ONNX (CNN non entraîné) et son fichier champion.json."""
    directory = tmp_path_factory.mktemp("model")
    onnx_path = directory / "champion.onnx"
    export_onnx(build_model("cnn", pretrained=False), IMAGE_SIZE, onnx_path)
    info_path = directory / "champion.json"
    info_path.write_text(
        json.dumps(
            {
                "model": "cnn",
                "registered_version": "3",
                "threshold": 0.5,
                "image_size": IMAGE_SIZE,
            }
        )
    )
    return onnx_path, info_path


@pytest.fixture(scope="module")
def predictor(model_files: tuple[Path, Path]) -> Predictor:
    return Predictor(*model_files)


@pytest.fixture
def client(predictor: Predictor) -> TestClient:
    with TestClient(create_app(lambda: predictor)) as test_client:
        yield test_client


def image_bytes(fmt: str = "JPEG", size: int = 64, seed: int = 1) -> bytes:
    buffer = io.BytesIO()
    make_image(seed, size=size).save(buffer, fmt)
    return buffer.getvalue()


def upload(name: str = "visage.jpg", data: bytes | None = None, content_type="image/jpeg"):
    return (name, data if data is not None else image_bytes(), content_type)


# --- Inférence -------------------------------------------------------------------------


def test_preprocess_matches_training_preprocess() -> None:
    image = make_image(4, size=70)
    np.testing.assert_array_equal(preprocess(image, 32), dataset.preprocess(image, 32))


def test_predictor_reads_champion_info(predictor: Predictor) -> None:
    assert predictor.model_name == "cnn"
    assert predictor.model_version == "3"
    assert predictor.image_size == IMAGE_SIZE


def test_predictor_predicts_batch(predictor: Predictor) -> None:
    images = [make_image(seed) for seed in range(3)]
    probabilities = predictor.predict_proba(images)
    assert probabilities.shape == (3,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    predictions = predictor.predict(images)
    for prediction, probability in zip(predictions, probabilities):
        assert prediction.is_fake == (probability >= predictor.threshold)
    assert predictor.predict_proba([]).shape == (0,)


def test_predictor_threshold_override(model_files: tuple[Path, Path]) -> None:
    always_fake = Predictor(*model_files, threshold=0.0)
    assert all(p.label == "fake" for p in always_fake.predict([make_image(9)]))


def test_predictor_missing_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "absent.onnx")


def test_predictor_from_env(
    model_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(model_files[0]))
    monkeypatch.setenv("MODEL_INFO_PATH", str(model_files[1]))
    monkeypatch.setenv("DECISION_THRESHOLD", "0.7")
    predictor = Predictor.from_env()
    assert predictor.threshold == 0.7
    assert predictor.model_name == "cnn"


# --- API -------------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": "cnn",
        "model_version": "3",
        "threshold": 0.5,
        "image_size": IMAGE_SIZE,
        "deployment": None,
    }


@pytest.mark.parametrize(("fmt", "content_type"), [("JPEG", "image/jpeg"), ("PNG", "image/png")])
def test_predict(client: TestClient, fmt: str, content_type: str) -> None:
    files = {"file": upload("visage.img", image_bytes(fmt), content_type)}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "visage.img"
    assert body["label"] in ("real", "fake")
    assert body["is_fake"] == (body["label"] == "fake")
    assert body["action"] == ("bloquer" if body["is_fake"] else "autoriser")
    assert 0 <= body["probability_fake"] <= 1
    assert body["model_name"] == "cnn"


def test_predict_batch(client: TestClient) -> None:
    files = [("files", upload(f"img{i}.jpg", image_bytes(seed=i))) for i in range(3)]
    response = client.post("/predict/batch", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3
    assert body["fake_count"] == sum(p["is_fake"] for p in body["predictions"])
    assert [p["filename"] for p in body["predictions"]] == ["img0.jpg", "img1.jpg", "img2.jpg"]
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize(
    ("file", "expected_status"),
    [
        (upload("notes.txt", b"bonjour", "text/plain"), 415),
        (upload("vide.jpg", b""), 400),
        (upload("casse.jpg", b"\xff\xd8 pas une vraie image"), 400),
        (upload("mini.png", image_bytes("PNG", size=16), "image/png"), 422),
    ],
)
def test_predict_rejects_invalid_files(
    client: TestClient, file: tuple, expected_status: int
) -> None:
    response = client.post("/predict", files={"file": file})
    assert response.status_code == expected_status
    assert response.json()["detail"]


def test_predict_requires_a_file(client: TestClient) -> None:
    assert client.post("/predict").status_code == 422


def test_upload_size_and_batch_limits(
    predictor: Predictor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.001")
    monkeypatch.setenv("MAX_BATCH_SIZE", "2")
    with TestClient(create_app(lambda: predictor)) as limited:
        big = upload("grande.png", image_bytes("PNG", size=128), "image/png")
        assert limited.post("/predict", files={"file": big}).status_code == 413
        small = [("files", upload(f"{i}.jpg", image_bytes(size=40))) for i in range(3)]
        assert limited.post("/predict/batch", files=small).status_code == 413


def test_degraded_mode_without_model() -> None:
    def missing_model() -> Predictor:
        raise FileNotFoundError("models/champion.onnx")

    with TestClient(create_app(missing_model)) as degraded:
        health = degraded.get("/health").json()
        assert health["status"] == "degraded"
        assert health["model_loaded"] is False
        response = degraded.post("/predict", files={"file": upload()})
        assert response.status_code == 503
        assert "champion.onnx" in response.json()["detail"]


def test_metrics_endpoint(client: TestClient) -> None:
    client.post("/predict", files={"file": upload()})
    client.post("/predict", files={"file": upload("x.txt", b"x", "text/plain")})
    body = client.get("/metrics").text
    assert "deepfake_predictions_total" in body
    assert 'deepfake_request_errors_total{reason="unsupported_type"} 1.0' in body
    assert "deepfake_inference_latency_seconds_bucket" in body
    assert "deepfake_probability_fake_bucket" in body


def test_swagger_documentation(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict", "/predict/batch"} <= set(schema["paths"])
    assert client.get("/docs").status_code == 200


def test_predict_accepts_transparent_png(client: TestClient) -> None:
    rgba = io.BytesIO()
    Image.new("RGBA", (40, 40), (10, 20, 30, 128)).save(rgba, "PNG")
    files = {"file": upload("transparent.png", rgba.getvalue(), "image/png")}
    assert client.post("/predict", files=files).status_code == 200


def test_metrics_expose_latest_drift_report(
    predictor: Predictor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "latest.json"
    monkeypatch.setenv("DRIFT_REPORT_PATH", str(report))
    monkeypatch.setenv("DEPLOYMENT_COLOR", "green")
    with TestClient(create_app(lambda: predictor)) as test_client:
        assert "deepfake_drift_share 0.0" in test_client.get("/metrics").text  # pas de rapport
        report.write_text(
            json.dumps(
                {
                    "drift_share": 0.5,
                    "max_psi": 1.2,
                    "critical": True,
                    "features": [{"feature": "nettete", "psi": 0.8}],
                }
            )
        )
        body = test_client.get("/metrics").text
        assert test_client.get("/health").json()["deployment"] == "green"
    assert "deepfake_drift_share 0.5" in body
    assert "deepfake_drift_critical 1.0" in body
    assert 'deepfake_feature_psi{feature="nettete"} 0.8' in body
