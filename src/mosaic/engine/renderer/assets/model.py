"""API-agnostic model loading (OBJ files)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pywavefront
from pyglm import glm

from mosaic.engine.renderer.assets.mesh import Mesh, Vertex

if TYPE_CHECKING:
    from pathlib import Path

# pywavefront vertex format component widths: T2F=uv, C3F=color, N3F=normal, V3F=position
_COMPONENTS = {"T2F": 2, "C3F": 3, "N3F": 3, "V3F": 3}


class Model:
    """A model parsed from an OBJ file, holding API-agnostic mesh data."""

    _mesh: Mesh

    def __init__(self, mesh: Mesh) -> None:
        self._mesh = mesh

    @classmethod
    def from_file(cls, path: Path) -> Model:
        """
        Parse an OBJ file into a Mesh (CPU-side only; no GPU resources).

        Vertices are deduplicated so that identical position/color/uv triples
        share a single index — OBJ files often split geometry per material,
        which would otherwise duplicate every vertex.
        """
        scene = pywavefront.Wavefront(str(path), create_materials=True)

        vertices: list[Vertex] = []
        unique_vertices: dict[Vertex, int] = {}
        indices: list[int] = []

        for material in scene.materials.values():
            fields = material.vertex_format.split("_")
            stride = sum(_COMPONENTS[field] for field in fields)

            for start in range(0, len(material.vertices), stride):
                attributes = {}
                cursor = start

                for field in fields:
                    size = _COMPONENTS[field]
                    attributes[field] = material.vertices[cursor : cursor + size]
                    cursor += size

                position = attributes["V3F"]
                color = attributes.get("C3F", (1.0, 1.0, 1.0))
                uv = attributes.get("T2F", (0.0, 0.0))

                # OBJ uv origin is top-left; flip v to match the engine's convention
                vertex = Vertex(
                    glm.vec3(*position),
                    glm.vec3(*color),
                    glm.vec2(x=uv[0], y=1.0 - uv[1]),
                )
                vertex_index = unique_vertices.get(vertex)

                if vertex_index is None:
                    vertex_index = len(vertices)
                    unique_vertices[vertex] = vertex_index
                    vertices.append(vertex)

                indices.append(vertex_index)

        return cls(Mesh(vertices=vertices, indices=indices))

    @property
    def mesh(self) -> Mesh:
        """The parsed mesh data."""
        return self._mesh
