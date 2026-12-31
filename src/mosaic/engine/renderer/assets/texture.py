"""API-agnostic texture data."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, override

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.media.image.image import load_image

if TYPE_CHECKING:
    from pathlib import Path

    from PIL.Image import Image

# PIL's factory function, imported for the synthetic (file-less) texture
# constructor below — `new` alone would shadow nothing but reads like a
# variable, hence the underscore-alias
from PIL.Image import new as _pil_image_new


class TexturePurpose(Enum):
    """
    What a texture's channels *mean* — the contract a material declares.

    The same image file may legitimately serve different roles (one PNG as
    albedo in one material, as a normal map in another), so every upload is
    keyed by `(texture ID, purpose)` and a backend picks its image format
    and sampling from this enum. The enum stays backend-free; the
    purpose → format/sampler mapping lives with each backend's texture
    wrapper (currently VulkanTexture).

    Members are the map slots materials expose (see Material). Adding a
    future map type is one enum member plus one settings row per backend.
    """

    ALBEDO = auto()  # base color, sRGB-decoded on sample
    NORMAL = auto()  # tangent-space normals, linear data
    ORM = auto()  # glTF packing: R = occlusion, G = roughness, B = metallic
    EMISSIVE = auto()  # emitted light color, sRGB-decoded on sample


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

    @classmethod
    def from_solid_color(cls, color: tuple[int, int, int, int]) -> Texture:
        """
        A synthetic 1x1 texture filled with one RGBA color (no file behind it).

        The engine's neutral placeholders (PBR_PLAN.md §3) are built this
        way: a normal map of (0.5, 0.5, 1.0), an ORM of white, an emissive
        of black — one texel, never really sampled, just a valid image so
        every descriptor is bound.
        """
        return cls(_pil_image_new("RGBA", (1, 1), color))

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
