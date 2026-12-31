"""
Math utilities — small, dependency-light helpers shared across the engine.

Anything that is pure math (matrices, vectors, ranges) and needed by more
than one subsystem lives here, so the layout/semantics contracts it states
are written down exactly once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm


def mat4_upper_3x3_rows(value: glm.mat4) -> list[list[float]]:
    """
    The upper-left 3x3 of a glm mat4, as nested rows (row, then column).

    glm matrices are column-major: element (row r, column c) lives at
    column c, row r. Stated once here and shared by every mat4→rotation
    conversion (the entity handle's rotation setter and EntityStore's
    batch normalization) so the layout contract lives in exactly one place.
    """
    return [[value[c][r] for c in range(3)] for r in range(3)]
