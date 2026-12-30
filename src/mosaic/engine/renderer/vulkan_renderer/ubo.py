"""
Uniform buffer objects shared by render stages.

The UBOs are split by how often they change (see ``ScenePass``):

* one **model** UBO slice per entity (binding 0) — a single mat4, copied
  from ``EntityStore``'s packed buffer only when the store's version
  counter changed (the store recomposes just the entities that moved),
  so a static scene uploads them once and never again;
* one **camera** UBO per swapchain image (binding 1) — view and projection
  bundled into a single buffer because they always change together (the
  camera moves every frame, so packing them separately would only add an
  upload), and per-image because several frames are in flight at once.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm


def _flatten(matrix: glm.mat4) -> tuple[float, ...]:
    """
    Flatten a matrix column by column — 16 floats, std140-compatible.

    glm matrices are column-major and the shaders read mat4 as column-major,
    so the column-by-column order is exactly what std140 expects.
    """
    return tuple(float(matrix[column][row]) for column in range(4) for row in range(4))


@dataclass(slots=True)
class ModelUniformBuffer:
    """Per-entity model matrix (binding 0): one mat4 = 64 bytes."""

    model: glm.mat4

    def to_bytes(self) -> bytes:
        """Pack into GPU readable bytes: 16 floats, column-major."""
        return struct.pack("<16f", *_flatten(self.model))


@dataclass(slots=True)
class CameraUniformBuffer:
    """
    Per-swapchain-image camera (binding 1): view + projection = 128 bytes.

    Bundled into one buffer because view and projection always change
    together (the camera owns both), so they share a single per-image
    upload instead of two.
    """

    view: glm.mat4
    proj: glm.mat4

    def to_bytes(self) -> bytes:
        """Pack into GPU readable bytes: 32 floats, column-major."""
        return struct.pack("<32f", *_flatten(self.view), *_flatten(self.proj))
