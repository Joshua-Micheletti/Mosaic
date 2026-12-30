"""API-agnostic mesh data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm


@dataclass(eq=False)
class Vertex:
    """
    Vertex dataclass: position, texture coordinates, and normal.

    Per-vertex color is gone — surface color is a material property now
    (see lighting-and-materials.md §1/§3) — and the normal takes its
    bytes, so the vertex stays 8 floats / 32 bytes.
    """

    pos: glm.vec3
    uv: glm.vec2
    normal: glm.vec3

    def _key(self) -> tuple[float, ...]:
        return tuple(
            float(component) for vector in (self.pos, self.uv, self.normal) for component in vector
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vertex) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


@dataclass(slots=True)
class Mesh:
    """
    CPU-side mesh data: vertices and triangle indices.

    This is pure data — no GPU handles. A backend wrapper (e.g. VulkanMesh)
    uploads it to GPU memory.
    """

    vertices: list[Vertex]
    indices: list[int]
