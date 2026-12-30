"""API-agnostic material data — the surface properties of a mesh."""

from __future__ import annotations

from dataclasses import dataclass, field

# glm.vec3 default factories run at runtime, so this is a real import,
# not a type-checking-only one
from pyglm import glm


@dataclass(slots=True)
class Material:
    """
    A surface: what a mesh looks like when drawn (lighting-and-materials.md §1).

    Textures are referenced by their interned registry ID rather than by
    object: every GPU-facing path (the store's int32 columns, SceneGpuAssets,
    descriptor writes) is already keyed on those IDs, so materials speak the
    same language — no second identity scheme, no object-identity lookups on
    the render path.

    The PBR fields (normal_map, orm_map, roughness, metallic) are declared
    now so authoring code does not change when they get bound to texture
    slots and shading math; nothing reads them yet.
    """

    # interned texture ID of the albedo texture. Required for now: the
    # texture-upload path has no untextured fallback yet (a solid-color
    # material arrives with the PBR work).
    albedo_id: int

    # tint multiplied into the albedo sample — what per-vertex color became
    base_color: glm.vec3 = field(default_factory=lambda: glm.vec3(1.0, 1.0, 1.0))

    # --- reserved for PBR: present, nothing binds or reads them yet ---
    normal_map_id: int | None = None
    orm_map_id: int | None = None

    roughness: float = 0.5
    metallic: float = 0.0
    emissive: glm.vec3 = field(default_factory=lambda: glm.vec3(0.0, 0.0, 0.0))
