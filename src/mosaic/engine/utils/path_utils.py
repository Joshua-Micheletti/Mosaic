"""Path and directory utilities."""

from typing import TYPE_CHECKING, TypedDict

from mosaic import PACKAGE_ROOT

if TYPE_CHECKING:
    from pathlib import Path


class ImportantDirectories(TypedDict):
    """TypedDict for important directories in the project."""

    assets: Path
    shaders: Path
    textures: Path
    models: Path


important_directories: ImportantDirectories = {
    "assets": PACKAGE_ROOT / "assets",
    "shaders": PACKAGE_ROOT / "shaders",
    "textures": PACKAGE_ROOT / "assets" / "textures",
    "models": PACKAGE_ROOT / "assets" / "models",
}
