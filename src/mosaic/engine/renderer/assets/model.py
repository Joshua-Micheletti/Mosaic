"""API-agnostic model loading (OBJ files)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pywavefront
from pyglm import glm

from mosaic.engine.renderer.assets.mesh import Mesh, Vertex

if TYPE_CHECKING:
    from pathlib import Path

    from pywavefront.material import Material

# pywavefront vertex format component widths: T2F=uv, C3F=color, N3F=normal, V3F=position
_COMPONENTS = {"T2F": 2, "C3F": 3, "N3F": 3, "V3F": 3}

# Dedup key layout (float32): pos(3) | uv(2) | normal(3). Mirrors Vertex's own
# equality semantics — glm vectors hold float32 components, so keys compare
# at exactly the precision the per-vertex dedup always used. Per-vertex color
# is gone (color lives on the Material now), the normal takes its bytes.
_KEY_WIDTH = 8


def _corner_key_rows(material: Material) -> np.ndarray:
    """
    Pack one material's corner rows into an (n, 8) float32 dedup-key array.

    pywavefront appends vertices to ``material.vertices`` in face order —
    every triangle contributes its three corners as separate entries — so
    row ``i`` corresponds to corner ``i`` of the index buffer. Fields are
    sliced according to the material's ``vertex_format``; absent attributes
    take the same defaults Vertex construction used (uv ``(0, 0)`` with v
    flipped; normal ``(0, 0, 1)`` — models without normals still light
    sanely as flat-facing surfaces).
    """
    fields = material.vertex_format.split("_")
    stride = sum(_COMPONENTS[field] for field in fields)

    flat = np.asarray(material.vertices, dtype=np.float32)
    rows = flat.reshape(-1, stride)

    # column ranges per field, in the order the format declares them
    columns: dict[str, slice] = {}
    cursor = 0
    for field in fields:
        size = _COMPONENTS[field]
        columns[field] = slice(cursor, cursor + size)
        cursor += size

    keys = np.empty((rows.shape[0], _KEY_WIDTH), dtype=np.float32)
    keys[:, 0:3] = rows[:, columns["V3F"]]

    # OBJ uv origin is top-left; flip v to match the engine's convention.
    # The flipped default (0, 0) is (0, 1).
    if "T2F" in columns:
        uv = rows[:, columns["T2F"]]
        keys[:, 3] = uv[:, 0]
        keys[:, 4] = 1.0 - uv[:, 1]
    else:
        keys[:, 3:5] = (0.0, 1.0)

    if "N3F" in columns:
        keys[:, 5:8] = rows[:, columns["N3F"]]
    else:
        keys[:, 5:8] = (0.0, 0.0, 1.0)

    return keys


class Model:
    """A model parsed from an OBJ file, holding API-agnostic mesh data."""

    _mesh: Mesh

    def __init__(self, mesh: Mesh) -> None:
        self._mesh = mesh

    @classmethod
    def from_file(cls, path: Path) -> Model:
        """
        Parse an OBJ file into a Mesh (CPU-side only; no GPU resources).

        Vertices are deduplicated so that identical position/uv/normal
        triples share a single index — OBJ files often split geometry per
        material, which would otherwise duplicate every vertex.
        """
        scene = pywavefront.Wavefront(str(path), create_materials=True)

        # all corner rows, in face order, concatenated across materials
        key_rows = [_corner_key_rows(material) for material in scene.materials.values()]
        keys = np.concatenate(key_rows)

        # one sort over every corner yields both the unique rows and the
        # mapping (inverse) from each corner to its unique row. A big mesh
        # lists millions of corners; doing this with a per-corner dict
        # lookup — where Vertex.__hash__ rebuilds an 8-float tuple every
        # time — took 12.5 s on a 1.77M-triangle model, versus ~3 s here.
        unique_keys, inverse = np.unique(keys, return_inverse=True, axis=0)

        # Vertex objects are rebuilt only for the unique rows — usually far
        # fewer than corners (the blade scan has 6x more corners than vertices)
        vertices = [
            Vertex(
                glm.vec3(*row[0:3]),
                glm.vec2(x=row[3], y=row[4]),
                glm.vec3(*row[5:8]),
            )
            for row in unique_keys
        ]

        return cls(Mesh(vertices=vertices, indices=inverse.ravel().tolist()))

    @property
    def mesh(self) -> Mesh:
        """The parsed mesh data."""
        return self._mesh
