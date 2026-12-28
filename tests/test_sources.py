"""Tests de l'inventaire des images brutes."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from deepfake_shield.config import load_params
from deepfake_shield.data.sources import ImageReader, list_images, parse_member


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ("real_vs_fake/real-vs-fake/train/real/a.jpg", ("train", 0)),
        ("real_vs_fake/real-vs-fake/valid/fake/b.JPG", ("valid", 1)),
        ("Dataset/Validation/Fake/c.jpg", ("valid", 1)),
        ("Dataset/Test/Real/d.png", ("test", 0)),
        ("Dataset/Train/Real/notes.txt", None),
        ("Dataset/Train/e.jpg", None),
        ("real/f.jpg", None),
    ],
)
def test_parse_member(member: str, expected: tuple[str, int] | None) -> None:
    assert parse_member(member) == expected


def test_list_images_from_folder(folder_dataset: Path) -> None:
    refs = list_images("principal", folder_dataset)
    assert len(refs) == 3 * 2 * 6
    assert {ref.split for ref in refs} == {"train", "valid", "test"}
    assert {ref.label for ref in refs} == {0, 1}
    assert all(ref.source == "principal" for ref in refs)


def test_list_images_from_zip(zip_dataset: Path) -> None:
    refs = list_images("derive", zip_dataset)
    assert len(refs) == 3 * 2 * 4
    assert {ref.split for ref in refs} == {"train", "valid", "test"}


def test_reader_reads_folder_and_zip(folder_dataset: Path, zip_dataset: Path) -> None:
    refs = list_images("a", folder_dataset)[:1] + list_images("b", zip_dataset)[:1]
    with ImageReader() as reader:
        contents = [reader.read(ref) for ref in refs]
    assert all(content.startswith(b"\xff\xd8") for content in contents)


def test_list_images_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list_images("x", tmp_path / "absent")


def test_list_images_rejects_plain_file(tmp_path: Path) -> None:
    plain = tmp_path / "data.txt"
    plain.write_text("pas une archive")
    with pytest.raises(ValueError):
        list_images("x", plain)


def test_load_params(tmp_path: Path) -> None:
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump({"prepare": {"seed": 1}}))
    assert load_params(path) == {"prepare": {"seed": 1}}


def test_load_params_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "params.yaml"
    path.write_text("- une\n- liste\n")
    with pytest.raises(ValueError):
        load_params(path)


def test_protect_console_keeps_printing(capsys: pytest.CaptureFixture[str]) -> None:
    from deepfake_shield.config import protect_console

    protect_console()
    print("export terminé \u2705")
    assert "export" in capsys.readouterr().out
