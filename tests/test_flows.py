"""Tests des flows Prefect (avec un serveur Prefect temporaire)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from mlflow import MlflowClient
from prefect.testing.utilities import prefect_test_harness

from pipelines import monitoring_flow, retraining_flow
from tests.test_monitoring import monitoring_params  # noqa: F401 (fixture réutilisée)


@pytest.fixture(scope="module", autouse=True)
def prefect_server() -> Iterator[None]:
    with prefect_test_harness():
        yield


@pytest.fixture
def flow_params(
    monitoring_params: dict,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monitoring_params["mlflow"] = {
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "experiment": "test",
        "registered_model": "test-detector",
    }
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(monitoring_params), encoding="utf-8")
    return path


class FakeDvc:
    """Remplace subprocess.run : simule `dvc exp run` et `dvc push`."""

    def __init__(self, returncode: int = 0) -> None:
        self.commands: list[list[str]] = []
        self.returncode = returncode

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        self.commands.append(command)
        if command[:3] == ["dvc", "exp", "run"] and self.returncode == 0:
            Path("reports").mkdir(exist_ok=True)
            Path("reports/metrics.json").write_text(
                json.dumps({"model": "mobilenet_v2", "f1": 0.93, "promoted_to_production": True})
            )
        return subprocess.CompletedProcess(command, self.returncode, "ok", "erreur dvc")


def test_monitoring_flow_without_drift(flow_params: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeDvc()
    monkeypatch.setattr(retraining_flow.subprocess, "run", fake)
    summary = monitoring_flow.drift_monitoring_flow(
        drift_ratio=0.0, batch_size=30, params_path=str(flow_params)
    )
    assert summary["critical"] is False
    assert "retraining" not in summary
    assert fake.commands == []
    runs = MlflowClient().search_runs(
        [MlflowClient().get_experiment_by_name("test-monitoring").experiment_id]
    )
    assert runs[0].data.metrics["drift_share"] == summary["drift_share"]


def test_monitoring_flow_triggers_retraining(
    flow_params: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeDvc()
    monkeypatch.setattr(retraining_flow.subprocess, "run", fake)
    summary = monitoring_flow.drift_monitoring_flow(
        drift_ratio=1.0, batch_size=40, params_path=str(flow_params)
    )
    assert summary["critical"] is True
    assert summary["retraining"]["promoted_to_production"] is True
    assert fake.commands == [
        ["dvc", "exp", "run", "--set-param", "prepare.drift_train_per_class=2"],
        ["dvc", "push"],
    ]


def test_monitoring_flow_respects_auto_retrain(
    flow_params: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeDvc()
    monkeypatch.setattr(retraining_flow.subprocess, "run", fake)
    summary = monitoring_flow.drift_monitoring_flow(
        drift_ratio=1.0, batch_size=40, auto_retrain=False, params_path=str(flow_params)
    )
    assert summary["critical"] is True
    assert fake.commands == []


def test_retraining_flow_retries_then_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = FakeDvc(returncode=1)
    monkeypatch.setattr(retraining_flow.subprocess, "run", fake)
    monkeypatch.setattr(retraining_flow.run_command, "retry_delay_seconds", 0)
    with pytest.raises(RuntimeError, match="erreur dvc"):
        retraining_flow.retraining_flow(include_production_data=False, push_to_remote=False)
    assert (
        fake.commands
        == [["dvc", "exp", "run", "--set-param", "prepare.drift_train_per_class=0"]] * 3
    )
