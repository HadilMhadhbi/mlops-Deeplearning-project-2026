"""Inventaire des images brutes, rangées dans un dossier ou dans une archive zip.

Chaque image doit se trouver sous un dossier de split (``train``, ``valid``,
``validation``, ``val`` ou ``test``) et sous un dossier de classe (``real`` ou
``fake``), sans tenir compte de la casse. Les deux datasets du projet suivent
cette règle :

- 140k Real and Fake Faces : ``real-vs-fake/train/real/xxx.jpg``
- Deepfake and Real Images : ``Dataset/Validation/Fake/xxx.jpg``
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import TracebackType

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
LABELS = {"real": 0, "fake": 1}
LABEL_NAMES = {value: name for name, value in LABELS.items()}
SPLITS = {
    "train": "train",
    "valid": "valid",
    "validation": "valid",
    "val": "valid",
    "test": "test",
}


@dataclass(frozen=True)
class ImageRef:
    """Référence vers une image brute.

    Attributes:
        source: Nom du dataset d'origine.
        container: Dossier racine ou archive zip qui contient l'image.
        member: Chemin relatif de l'image dans le conteneur (séparateur ``/``).
        split: ``train``, ``valid``, ``test`` (ou ``production`` pour la dérive).
        label: ``0`` pour une image réelle, ``1`` pour une image fake.
    """

    source: str
    container: str
    member: str
    split: str
    label: int


def parse_member(member: str) -> tuple[str, int] | None:
    """Déduit le split et le label d'une image à partir de son chemin.

    Args:
        member: Chemin relatif de l'image, avec ``/`` comme séparateur.

    Returns:
        Le couple ``(split, label)``, ou ``None`` si le fichier n'est pas une
        image ou si son chemin ne contient pas de split ou de classe.
    """
    path = PurePosixPath(member)
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    folders = [part.lower() for part in reversed(path.parts[:-1])]
    label = next((LABELS[part] for part in folders if part in LABELS), None)
    split = next((SPLITS[part] for part in folders if part in SPLITS), None)
    if label is None or split is None:
        return None
    return split, label


def list_images(source: str, path: str | Path) -> list[ImageRef]:
    """Liste toutes les images d'un dataset, triées par chemin.

    Args:
        source: Nom donné au dataset (repris dans la variable ``source``).
        path: Dossier décompressé ou archive ``.zip`` du dataset.

    Returns:
        Les références des images reconnues.

    Raises:
        FileNotFoundError: Si ``path`` n'existe pas.
        ValueError: Si ``path`` n'est ni un dossier ni une archive zip.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Source introuvable : {root}")
    if root.is_file() and zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as archive:
            members = [name for name in archive.namelist() if not name.endswith("/")]
    elif root.is_dir():
        members = [item.relative_to(root).as_posix() for item in root.rglob("*") if item.is_file()]
    else:
        raise ValueError(f"Source non reconnue (dossier ou .zip attendu) : {root}")

    refs = []
    for member in sorted(members):
        parsed = parse_member(member)
        if parsed is not None:
            split, label = parsed
            refs.append(ImageRef(source, str(root), member, split, label))
    return refs


class ImageReader:
    """Lit le contenu brut des images, en gardant les archives zip ouvertes."""

    def __init__(self) -> None:
        self._archives: dict[str, zipfile.ZipFile] = {}

    def read(self, ref: ImageRef) -> bytes:
        """Renvoie les octets du fichier image désigné par ``ref``."""
        container = Path(ref.container)
        if container.is_dir():
            return (container / ref.member).read_bytes()
        archive = self._archives.get(ref.container)
        if archive is None:
            archive = zipfile.ZipFile(container)
            self._archives[ref.container] = archive
        return archive.read(ref.member)

    def close(self) -> None:
        """Ferme les archives ouvertes."""
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()

    def __enter__(self) -> ImageReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
