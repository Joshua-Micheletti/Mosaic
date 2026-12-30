"""
API-agnostic cubemap: the six face images of an environment map.

A cubemap is six square images — one per cube face — sampled by world
direction instead of by UV. It owns no data of its own: the faces are
`Texture` objects shared with the registry's texture cache (registering
the same face file under two cubemaps loads it once), so this class is
pure bookkeeping — which is also why it is not Closable.

The face order is fixed by the cube layout every backend uses: the layers
are +X, -X, +Y, -Y, +Z, -Z (Vulkan's cube-compatible image, and the order
the direction-to-face math in the shader assumes).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mosaic.engine.renderer.assets.texture import Texture

# the cube layout has exactly six faces; a cubemap with any other count is
# a bug in the caller, caught at registration time
CUBE_FACE_COUNT = 6


class Cubemap:
    """
    Six face Textures in cube order (+X, -X, +Y, -Y, +Z, -Z).

    All faces must share one size — a cubemap image is a single GPU image
    with six layers, so mixed dimensions cannot be uploaded at all.
    """

    faces: tuple[Texture, ...]

    def __init__(self, faces: Sequence[Texture]) -> None:
        if len(faces) != CUBE_FACE_COUNT:
            error = f"a cubemap needs exactly {CUBE_FACE_COUNT} faces, got {len(faces)}"
            raise ValueError(error)
        sizes = {(face.width, face.height) for face in faces}
        if len(sizes) != 1:
            error = f"all cubemap faces must share one size, got {sorted(sizes)}"
            raise ValueError(error)
        self.faces = tuple(faces)

    @property
    def width(self) -> int:
        """Face width (all faces share it — see the constructor)."""
        return self.faces[0].width

    @property
    def height(self) -> int:
        """Face height (all faces share it — see the constructor)."""
        return self.faces[0].height
