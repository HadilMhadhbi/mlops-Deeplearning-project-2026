"""Tests du déploiement Blue/Green (Docker et Nginx simulés)."""

from __future__ import annotations

from pathlib import Path

import pytest

from deploy import blue_green


@pytest.fixture
def layout(tmp_path: Path) -> dict[str, Path]:
    models = tmp_path / "models"
    models.mkdir()
    (models / "champion.onnx").write_bytes(b"onnx-v1")
    (models / "champion.json").write_text('{"model": "mobilenet_v2"}')
    return {
        "models": models,
        "conf": tmp_path / "nginx" / "conf.d" / "upstream.conf",
        "releases": tmp_path / "releases",
    }


class Recorder:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, command) -> None:
        self.commands.append(list(command))


def healthy(url: str) -> dict:
    return {"status": "ok", "model_loaded": True, "model_name": "mobilenet_v2", "url": url}


def deploy(layout: dict[str, Path], runner: Recorder, health=healthy) -> str:
    return blue_green.deploy(
        layout["models"], runner, health, conf_path=layout["conf"], releases_dir=layout["releases"]
    )


def test_render_and_parse_upstream(tmp_path: Path) -> None:
    conf = tmp_path / "upstream.conf"
    conf.write_text(blue_green.render_upstream("green"), encoding="utf-8")
    (tmp_path / "green").mkdir()
    assert blue_green.active_color(conf, tmp_path) is None  # pas encore de modèle déployé
    (tmp_path / "green" / "champion.onnx").write_bytes(b"x")
    assert blue_green.active_color(conf, tmp_path) == "green"
    assert blue_green.other("green") == "blue"
    assert blue_green.active_color(tmp_path / "absent.conf", tmp_path) is None


def test_first_deploy_goes_blue_then_alternates(layout: dict[str, Path]) -> None:
    runner = Recorder()
    assert deploy(layout, runner) == "blue"
    assert (layout["releases"] / "blue" / "champion.onnx").read_bytes() == b"onnx-v1"
    assert "api-blue:8000" in layout["conf"].read_text()
    assert runner.commands[0][-1] == "api-blue"
    assert runner.commands[-1][-3:] == ["nginx", "-s", "reload"]

    (layout["models"] / "champion.onnx").write_bytes(b"onnx-v2")
    assert deploy(layout, runner) == "green"
    assert (layout["releases"] / "green" / "champion.onnx").read_bytes() == b"onnx-v2"
    assert (layout["releases"] / "blue" / "champion.onnx").read_bytes() == b"onnx-v1"
    assert "api-green:8000" in layout["conf"].read_text()


def test_failed_health_check_keeps_traffic(layout: dict[str, Path]) -> None:
    runner = Recorder()
    deploy(layout, runner)

    def unhealthy(url: str) -> dict:
        raise TimeoutError(f"{url} pas prêt")

    with pytest.raises(TimeoutError):
        deploy(layout, runner, unhealthy)
    assert "api-blue:8000" in layout["conf"].read_text()


def test_rollback(layout: dict[str, Path]) -> None:
    runner = Recorder()
    with pytest.raises(RuntimeError):
        blue_green.rollback(runner, healthy, layout["conf"], layout["releases"])
    deploy(layout, runner)
    deploy(layout, runner)
    target = blue_green.rollback(runner, healthy, layout["conf"], layout["releases"])
    assert target == "blue"
    assert "api-blue:8000" in layout["conf"].read_text()


def test_missing_model(layout: dict[str, Path]) -> None:
    (layout["models"] / "champion.json").unlink()
    with pytest.raises(FileNotFoundError, match="dvc repro"):
        deploy(layout, Recorder())


def test_wait_until_healthy_timeout() -> None:
    with pytest.raises(TimeoutError):
        blue_green.wait_until_healthy("http://127.0.0.1:9/health", timeout=0.5, interval=0.1)
