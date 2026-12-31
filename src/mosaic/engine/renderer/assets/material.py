"""API-agnostic material data — the surface properties of a mesh."""

from __future__ import annotations

from dataclasses import dataclass, field

# glm.vec3 default factories run at runtime, so this is a real import,
# not a type-checking-only one
from pyglm import glm


@dataclass(slots=True)
class Material:
    """
    A surface: what a mesh looks like when drawn (PBR_PLAN.md §2).

    Textures are referenced by their interned registry ID rather than by
    object: every GPU-facing path (the store's int32 columns, SceneGpuAssets,
    descriptor writes) is already keyed on those IDs, so materials speak the
    same language — no second identity scheme, no object-identity lookups on
    the render path. Each ID also declares a TexturePurpose when it is
    uploaded — the same file may serve as albedo here and as a normal map
    elsewhere.

    Semantics rule (mirrored in the shader): a scalar factor and its texture
    channel multiply. A material with no ORM map uses the factors alone;
    with a map, `roughness * orm.g` and `metallic * orm.b` (glTF semantics).
    """

    # interned texture ID of the albedo texture. Required for now: the
    # texture-upload path has no untextured fallback yet (a solid-color
    # material arrives with the PBR work).
    albedo_id: int

    # tint multiplied into the albedo sample — what per-vertex color became
    base_color: glm.vec3 = field(default_factory=lambda: glm.vec3(1.0, 1.0, 1.0))

    # optional map slots: each references another interned texture ID and
    # is uploaded under its own purpose (normal / ORM / emissive). None =
    # the slot is unbound; the shader learns this from the material flags,
    # not from the descriptor contents.
    normal_map_id: int | None = None
    orm_map_id: int | None = None  # R = occlusion, G = roughness, B = metallic
    emissive_map_id: int | None = None  # multiplied by the emissive color

    roughness: float = 0.5
    metallic: float = 0.0
    emissive: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 0.0, 0.0))
