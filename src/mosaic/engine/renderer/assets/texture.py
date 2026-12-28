"""API-agnostic texture data."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.media.image.image import load_image

if TYPE_CHECKING:
    from pathlib import Path

    from PIL.Image import Image


class Texture(Closable):
    """
    CPU-side texture data loaded from an image file.

    This is pure data — no GPU handles. A backend wrapper (e.g. VulkanTexture)
    uploads the pixels to GPU memory.
    """

    _image: Image
    _width: int
    _height: int

    def __init__(self, image: Image) -> None:
        self._image = image
        self._width = image.size[0]
        self._height = image.size[1]

    @classmethod
    def from_file(cls, path: Path, mode: str = "RGBA") -> Texture:
        """Load an image file into CPU-side pixel data."""
        return cls(load_image(image_path=path, mode=mode))

    @property
    def image(self) -> Image:
        """The underlying CPU image (pixels not yet uploaded to the GPU)."""
        return self._image

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return self._height

    @override
    def close(self) -> None:
        """Close the underlying CPU image."""
        self._image.close()
