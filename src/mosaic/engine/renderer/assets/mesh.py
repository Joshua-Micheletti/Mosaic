"""API-agnostic mesh data."""

from __future__ import annotations

from dataclasses import dataclass

# glm.vec3/vec2 are constructed at runtime by the cube factory below, so
# this is a real import, not a type-checking-only one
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


def cube_mesh(size: float = 1.0) -> Mesh:
    """
    An axis-aligned cube centered on the origin — debug/diagnostic geometry.

    Built without an asset file (light markers, collision proxies). Every
    face carries its own four corners with its own normal and 0..1 UVs: no
    vertex is shared between faces, so the normals stay crisp at the hard
    edges instead of averaging across two faces.
    """
    h = size / 2.0
    # each face: outward normal + its four corners in counter-clockwise
    # winding as seen from outside (the triangle order below relies on it)
    faces = (
        (glm.vec3(0.0, 0.0, 1.0), ((-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h))),
        (glm.vec3(0.0, 0.0, -1.0), ((h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h))),
        (glm.vec3(1.0, 0.0, 0.0), ((h, -h, h), (h, -h, -h), (h, h, -h), (h, h, h))),
        (glm.vec3(-1.0, 0.0, 0.0), ((-h, -h, -h), (-h, -h, h), (-h, h, h), (-h, h, -h))),
        (glm.vec3(0.0, 1.0, 0.0), ((-h, h, h), (h, h, h), (h, h, -h), (-h, h, -h))),
        (glm.vec3(0.0, -1.0, 0.0), ((-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h))),
    )
    face_uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    vertices: list[Vertex] = []
    indices: list[int] = []
    for normal, corners in faces:
        base = len(vertices)
        for (x, y, z), (u, v) in zip(corners, face_uvs, strict=True):
            vertices.append(Vertex(pos=glm.vec3(x, y, z), uv=glm.vec2(u, v), normal=normal))
        # two triangles from the quad's corners: (0,1,2) + (0,2,3)
        indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))
    return Mesh(vertices=vertices, indices=indices)
