"""Tests de l'étape « prepare »."""

from __future__ import annotations

import csv
import io
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from PIL import Image

from deepfake_shield.data.prepare import (
    MANIFEST_COLUMNS,
    MANIFEST_NAME,
    estimate_jpeg_quality,
    main,
    run,
    sample_balanced,
    sample_production,
)
from deepfake_shield.data.sources import list_images
from tests.conftest import make_image


@pytest.mark.parametrize("quality", [50, 75, 95])
def test_estimate_jpeg_quality(quality: int) -> None:
    buffer = io.BytesIO()
    make_image(1).save(buffer, "JPEG", quality=quality)
    with Image.open(buffer) as image:
        assert abs(estimate_jpeg_quality(image) - quality) <= 2


def test_estimate_jpeg_quality_png_is_none() -> None:
    buffer = io.BytesIO()
    make_image(1).save(buffer, "PNG")
    with Image.open(buffer) as image:
        assert estimate_jpeg_quality(image) is None


def test_sample_balanced_counts_and_determinism(folder_dataset: Path) -> None:
    refs = list_images("principal", folder_dataset)
    per_class = {"train": 3, "test": 2}
    first = sample_balanced(refs, per_class, random.Random(7))
    second = sample_balanced(refs, per_class, random.Random(7))
    assert first == second
    counts = Counter((ref.split, ref.label) for ref in first)
    assert counts == {("train", 0): 3, ("train", 1): 3, ("test", 0): 2, ("test", 1): 2}


def test_sample_balanced_not_enough_images(folder_dataset: Path) -> None:
    refs = list_images("principal", folder_dataset)
    with pytest.raises(ValueError, match="Pas assez"):
        sample_balanced(refs, {"train": 100}, random.Random(0))


def test_sample_production_pools_all_splits(zip_dataset: Path) -> None:
    refs = list_images("derive", zip_dataset)
    selected = sample_production(refs, 10, random.Random(0))
    assert len(selected) == 20
    assert {ref.split for ref in selected} == {"production"}


def _read_manifest(directory: Path) -> list[dict[str, str]]:
    with open(directory / MANIFEST_NAME, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_run_exports_images_and_manifest(params_factory: Callable[..., dict]) -> None:
    params = params_factory()
    run(params)

    processed = Path(params["prepare"]["output_dir"])
    rows = _read_manifest(processed)
    assert len(rows) == 2 * (4 + 1 + 1)
    assert list(rows[0]) == MANIFEST_COLUMNS
    assert Counter(row["label"] for row in rows) == {"0": 6, "1": 6}
    for row in rows:
        with Image.open(processed / row["path"]) as image:
            assert image.size == (32, 32)
        assert row["format"] == "JPEG"
        assert row["qualite_jpeg"] == "90"
        assert row["largeur"] == "64"

    drift_rows = _read_manifest(Path(params["prepare"]["drift_output_dir"]))
    assert len(drift_rows) == 6
    assert {row["split"] for row in drift_rows} == {"production"}
    assert {row["source"] for row in drift_rows} == {"derive"}


def test_run_is_reproducible_and_overwrites(params_factory: Callable[..., dict]) -> None:
    params = params_factory()
    run(params)
    processed = Path(params["prepare"]["output_dir"])
    first = _read_manifest(processed)
    (processed / "obsolete.txt").write_text("à supprimer")
    run(params)
    assert _read_manifest(processed) == first
    assert not (processed / "obsolete.txt").exists()


def test_main_reads_params_file(params_factory: Callable[..., dict], tmp_path: Path) -> None:
    params = params_factory()
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params))
    main(["--params", str(params_path)])
    assert (Path(params["prepare"]["output_dir"]) / MANIFEST_NAME).exists()
