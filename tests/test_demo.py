"""Tests de l'interface Gradio (API simulée)."""

from __future__ import annotations

import httpx
import pytest

from demo.gradio_app import analyze, build_interface
from tests.conftest import make_image


def client_returning(status: int, payload: dict) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/predict"
        assert b"image/jpeg" in request.content
        return httpx.Response(status, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_analyze_fake() -> None:
    client = client_returning(
        200,
        {"probability_fake": 0.9, "is_fake": True, "threshold": 0.5, "model_name": "mobilenet_v2"},
    )
    probabilities, text = analyze(make_image(1), "http://api", client)
    assert probabilities == pytest.approx({"Fake": 0.9, "Réelle": 0.1})
    assert "bloquée" in text and "90.0%" in text


def test_analyze_real() -> None:
    client = client_returning(
        200, {"probability_fake": 0.2, "is_fake": False, "threshold": 0.5, "model_name": "cnn"}
    )
    _, text = analyze(make_image(2), "http://api", client)
    assert "autorisée" in text


def test_analyze_errors() -> None:
    assert analyze(None)[1] == "Choisissez une image de visage."
    _, text = analyze(
        make_image(3), "http://api", client_returning(503, {"detail": "pas de modèle"})
    )
    assert "503" in text and "pas de modèle" in text

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refusé")

    offline = httpx.Client(transport=httpx.MockTransport(unreachable))
    assert "injoignable" in analyze(make_image(4), "http://api", offline)[1]


def test_build_interface() -> None:
    assert build_interface("http://api") is not None
