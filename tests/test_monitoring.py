"""Tests du calcul de dérive, du simulateur et des rapports."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from deepfake_shield.data.prepare import run as run_prepare
from deepfake_shield.features.build import run as run_features
from deepfake_shield.monitoring.drift import (
    chi2_test,
    detect_drift,
    ks_test,
    psi_categorical,
    psi_numeric,
)
from deepfake_shield.monitoring.html_report import render_html
from deepfake_shield.monitoring.service import HISTORY, run_monitoring
from deepfake_shield.monitoring.simulator import (
    DriftSimulator,
    degrade,
    degraded_batch,
    image_feature_row,
)
from tests.conftest import make_image

rng = np.random.default_rng(0)


def frame(n: int, shift: float = 0.0, compression: str = "faible", seed: int = 0) -> pd.DataFrame:
    """Table de variables synthétique ; ``shift`` décale toutes les variables numériques."""
    generator = np.random.default_rng(seed)
    data = {
        "luminosite": generator.normal(110 + 40 * shift, 20, n),
        "contraste": generator.normal(50, 10, n),
        "nettete": generator.normal(800 - 600 * shift, 100, n),
        "saturation": generator.normal(0.4, 0.1, n),
        "entropie": generator.normal(7.3, 0.2, n),
        "energie_hf": generator.normal(0.06 + 0.04 * shift, 0.01, n),
        "largeur": np.full(n, 256),
        "taille_fichier": generator.normal(20000, 3000, n),
        "format": ["JPEG"] * n,
        "niveau_compression": [compression] * n,
        "resolution": ["moyenne"] * n,
        "source": ["ffhq_stylegan"] * n,
    }
    return pd.DataFrame(data)


# --- Statistiques ----------------------------------------------------------------------


def test_psi_numeric_identical_and_shifted() -> None:
    reference = rng.normal(0, 1, 5000)
    assert psi_numeric(reference, rng.normal(0, 1, 5000)) < 0.02
    assert psi_numeric(reference, rng.normal(1.5, 1, 5000)) > 0.5


def test_psi_numeric_constant_reference() -> None:
    assert psi_numeric(np.full(100, 256.0), np.full(50, 256.0)) == pytest.approx(0.0)
    assert psi_numeric(np.full(100, 256.0), np.full(50, 512.0)) > 1


def test_psi_categorical() -> None:
    assert psi_categorical(["a", "b"] * 50, ["b", "a"] * 30) == pytest.approx(0.0)
    assert psi_categorical(["faible"] * 100, ["moyenne"] * 100) > 5


def test_ks_and_chi2_tests() -> None:
    _, p_same = ks_test(rng.normal(0, 1, 2000), rng.normal(0, 1, 2000))
    _, p_diff = ks_test(rng.normal(0, 1, 2000), rng.normal(0.5, 1, 2000))
    assert p_same > 0.01 and p_diff < 1e-6
    assert chi2_test(["a"] * 10, ["a"] * 10) == (0.0, 1.0)
    _, p_cat = chi2_test(["a"] * 80 + ["b"] * 20, ["a"] * 20 + ["b"] * 80)
    assert p_cat < 1e-6


def test_detect_drift_stable() -> None:
    report = detect_drift(frame(3000, seed=1), frame(1000, seed=2))
    assert report.n_drifted == 0
    assert report.critical is False
    assert report.reasons == []
    assert len(report.features) == 12


def test_detect_drift_critical() -> None:
    report = detect_drift(frame(3000, seed=1), frame(1000, shift=1.0, compression="moyenne"))
    assert report.critical is True
    assert report.feature("nettete").drifted and report.feature("nettete").critical
    assert report.feature("niveau_compression").critical
    assert not report.feature("contraste").drifted
    assert report.drift_share >= 0.3
    assert any("nettete" in reason for reason in report.reasons)
    assert json.dumps(report.to_dict())


def test_detect_drift_requires_data() -> None:
    with pytest.raises(ValueError):
        detect_drift(frame(10), frame(0))


# --- Simulateur ------------------------------------------------------------------------


def test_simulator_ratios() -> None:
    reference, drift = frame(200, seed=1), frame(200, seed=2).assign(source="openforensics")
    simulator = DriftSimulator(reference, drift, seed=0)
    assert set(simulator.batch(100, 0.0)["source"]) == {"ffhq_stylegan"}
    assert set(simulator.batch(100, 1.0)["source"]) == {"openforensics"}
    half = simulator.batch(100, 0.5)
    assert len(half) == 100 and (half["source"] == "openforensics").sum() == 50
    assert len(simulator.batch(500, 1.0)) == 500  # tirage avec remise si nécessaire


def test_simulator_validation() -> None:
    with pytest.raises(ValueError):
        DriftSimulator(frame(5), frame(0))
    with pytest.raises(ValueError):
        DriftSimulator(frame(5), frame(5)).batch(10, 1.5)


def test_image_feature_row_matches_pipeline(params_factory: Callable[..., dict]) -> None:
    params = params_factory(image_size=128)
    run_prepare(params)
    run_features(params)
    reference = pd.read_csv(Path(params["features"]["output_dir"]) / "reference.csv")
    row = reference.iloc[0]
    manifest_dir = Path(params["prepare"]["output_dir"])
    with open(manifest_dir / "manifest.csv", newline="", encoding="utf-8") as handle:
        original = next(r for r in csv.DictReader(handle) if r["path"] == row["path"])
    data = (Path(params["data"]["main_source"]["path"]) / original["original"]).read_bytes()

    computed = image_feature_row(data, source=row["source"])
    for name in ("luminosite", "contraste", "nettete", "saturation", "entropie", "energie_hf"):
        assert computed[name] == pytest.approx(row[name], rel=1e-9)
    for name in ("largeur", "taille_fichier", "format", "niveau_compression", "resolution"):
        assert computed[name] == row[name]


def test_degradation_creates_drift(tmp_path: Path) -> None:
    paths = []
    for seed in range(4):
        path = tmp_path / f"{seed}.png"
        make_image(seed, size=128).save(path)
        paths.append(path)
    clean = degraded_batch(paths, jpeg_quality=95, blur_radius=0)
    blurred = degraded_batch(paths, jpeg_quality=40, blur_radius=2.5)
    assert (blurred["nettete"] < clean["nettete"]).all()
    assert set(blurred["niveau_compression"]) == {"forte"}
    assert set(blurred["source"]) == {"production_degradee"}
    with Image.open(paths[0]) as image:
        assert degrade(image, 50, 0)[:2] == b"\xff\xd8"


# --- Rapports --------------------------------------------------------------------------


def test_render_html() -> None:
    reference, current = frame(500, seed=1), frame(300, shift=1.0, compression="moyenne")
    page = render_html(detect_drift(reference, current), reference, current)
    assert page.startswith("<!doctype html>")
    assert "Dérive critique" in page
    assert page.count("<details") == 12
    assert "data:image/png;base64," in page


@pytest.fixture
def monitoring_params(params_factory: Callable[..., dict], tmp_path: Path) -> dict:
    params = params_factory(per_class={"train": 5, "valid": 1, "test": 1}, drift_per_class=4)
    params["monitoring"] = {
        "drift_ratio": 1.0,
        "batch_size": 40,
        "seed": 0,
        "alpha": 0.05,
        "psi_drift": 0.1,
        "psi_critical": 0.2,
        "drift_share_threshold": 0.3,
        "key_features": ["nettete", "energie_hf", "niveau_compression"],
        "reports_dir": str(tmp_path / "reports" / "drift"),
        "mlflow_experiment": "test-monitoring",
        "retraining": {"include_production_data": True, "production_per_class": 2},
    }
    run_prepare(params)
    run_features(params)
    return params


def test_run_monitoring_writes_reports(monitoring_params: dict) -> None:
    drifted = run_monitoring(monitoring_params)
    stable = run_monitoring(monitoring_params, drift_ratio=0.0)
    reports_dir = Path(monitoring_params["monitoring"]["reports_dir"])

    latest = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["drift_ratio"] == 0.0
    assert len(latest["features"]) == 12
    assert drifted.html_path.exists()
    assert drifted.report.drift_share > stable.report.drift_share
    with open(reports_dir / HISTORY, newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    assert [row["drift_ratio"] for row in history] == ["1.0", "0.0"]
    summary = drifted.summary()
    assert summary["critical"] == drifted.report.critical
    assert "source" in summary["drifted_features"]
