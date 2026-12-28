"""Tests de l'extraction des variables."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from PIL import Image

from deepfake_shield.data.prepare import run as run_prepare
from deepfake_shield.features.build import FEATURE_COLUMNS, main
from deepfake_shield.features.image_features import (
    CATEGORICAL_FEATURES,
    LEAKY_FEATURES,
    NUMERIC_FEATURES,
    compression_level,
    content_features,
    resolution_class,
)
from tests.conftest import make_image


def test_feature_lists() -> None:
    assert len(NUMERIC_FEATURES) == 8
    assert len(CATEGORICAL_FEATURES) == 4
    assert set(LEAKY_FEATURES) <= set(CATEGORICAL_FEATURES)


def test_content_features_ranges() -> None:
    features = content_features(make_image(3))
    assert set(features) == {
        "luminosite",
        "contraste",
        "nettete",
        "saturation",
        "entropie",
        "energie_hf",
    }
    assert 0 <= features["luminosite"] <= 255
    assert 0 <= features["saturation"] <= 1
    assert 0 <= features["entropie"] <= 8
    assert 0 <= features["energie_hf"] <= 1


def test_blur_reduces_sharpness_and_high_frequencies() -> None:
    sharp = content_features(make_image(5))
    blurred = content_features(make_image(5, blur=2.0))
    assert blurred["nettete"] < sharp["nettete"]
    assert blurred["energie_hf"] < sharp["energie_hf"]


def test_uniform_image() -> None:
    features = content_features(Image.new("RGB", (16, 16), (120, 120, 120)))
    assert features["contraste"] == 0
    assert features["nettete"] == 0
    assert features["entropie"] == 0
    assert features["energie_hf"] == 0


@pytest.mark.parametrize(
    ("quality", "expected"),
    [(None, "aucune"), (95, "faible"), (90, "faible"), (75, "moyenne"), (40, "forte")],
)
def test_compression_level(quality: int | None, expected: str) -> None:
    assert compression_level(quality) == expected


@pytest.mark.parametrize(
    ("size", "expected"), [((128, 128), "basse"), ((256, 256), "moyenne"), ((1024, 768), "haute")]
)
def test_resolution_class(size: tuple[int, int], expected: str) -> None:
    assert resolution_class(*size) == expected


def test_build_writes_reference_and_production(
    params_factory: Callable[..., dict], tmp_path: Path
) -> None:
    params = params_factory()
    run_prepare(params)
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params))

    main(["--params", str(params_path)])

    output_dir = Path(params["features"]["output_dir"])
    with open(output_dir / "reference.csv", newline="", encoding="utf-8") as handle:
        reference = list(csv.DictReader(handle))
    with open(output_dir / "production.csv", newline="", encoding="utf-8") as handle:
        production = list(csv.DictReader(handle))

    assert len(reference) == 12
    assert len(production) == 6
    assert list(reference[0]) == FEATURE_COLUMNS
    assert {row["niveau_compression"] for row in reference} == {"faible"}
    assert {row["resolution"] for row in reference} == {"basse"}
    assert {row["source"] for row in production} == {"derive"}
