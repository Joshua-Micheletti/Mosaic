"""Light data — the scene's declared light sources (lighting-and-materials.md §2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm


@dataclass(slots=True)
class Light:
    """
    One declared light source in the scene — a point light for now.

    A light is *scene data*, like a placed entity: the scene adds it once
    (or moves it per frame), the renderer copies the whole list into a
    fixed-size lights UBO each frame. There is no shadow, no GI, and no
    light entity — an emissive material is additive only and never lights
    anything else; a full light system is a later plan.

    `cutoff` is the radius at which the light's smooth falloff reaches
    zero (the plan calls this property "range"); the name avoids shadowing
    the builtin inside the shading UBO packer.
    """

    position: glm.vec3  # world space
    color: glm.vec3  # linear RGB at the source
    intensity: float = 1.0  # multiplier on color — 0 (or a missing slot) contributes nothing
    cutoff: float = 100.0  # world units at which the falloff reaches zero
