"""
Path-keyed caches for API-agnostic assets.

Loading the same file twice must yield the same object so that
`ScenePass`'s identity-based dedup works: two entities referencing the
same `Model` share one `VulkanMesh` upload (vertex/index buffers), and
the same for `Texture`/`VulkanTexture`.

The caches are owned by the AssetRegistry (core/entity/registry.py), not by
the passes — they are loaded once per run and survive pass recreation on
swapchain resize.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.engine.renderer.assets.model import Model
from mosaic.engine.renderer.assets.texture import Texture

if TYPE_CHECKING:
    from pathlib import Path


class ModelCache:
    """Loads each OBJ file at most once per run."""

    _models: dict[Path, Model]

    def __init__(self) -> None:
        self._models = {}

    def get(self, path: Path) -> Model:
        """
        Return the Model for `path`, loading it on first use.

        Args:
            path (Path): Path to the OBJ file.

        Returns:
            Model: The (cached) model; the same object on every call for
                the same path.

        """
        model = self._models.get(path)
        if model is None:
            model = Model.from_file(path)
            self._models[path] = model
        return model


class TextureCache:
    """Loads each image file at most once per run."""

    _textures: dict[Path, Texture]

    def __init__(self) -> None:
        self._textures = {}

    def get(self, path: Path) -> Texture:
        """
        Return the Texture for `path`, loading it on first use.

        Args:
            path (Path): Path to the image file.

        Returns:
            Texture: The (cached) texture; the same object on every call
                for the same path.

        """
        texture = self._textures.get(path)
        if texture is None:
            texture = Texture.from_file(path)
            self._textures[path] = texture
        return texture

    def close(self) -> None:
        """Close every cached CPU texture (releases the pixel data)."""
        for texture in self._textures.values():
            texture.close()
