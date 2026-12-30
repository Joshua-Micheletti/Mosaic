"""
Uniform buffer objects shared by render stages.

The UBOs are split by how often they change (see ``ScenePass``):

* one **entity** UBO slice per entity (binding 0) — the model matrix plus
  the material's surface parameters (base color, emissive, roughness,
  metallic). The matrix half is copied from ``EntityStore``'s packed
  buffer only when the store's version counter changed (the store
  recomposes just the entities that moved); the parameter half is static
  per entity (a material is fixed at placement), so ``ScenePass`` writes
  it once at pass creation and never again;
* one **camera** UBO per swapchain image (binding 1) — view + projection,
  one buffer because they always change together (the camera moves every
  frame), per-image because several frames are in flight at once;
* one **lights** UBO per swapchain image (binding 3) — the scene's
  declared point lights, packed every frame (lights may move every frame);
* one **sky** UBO per swapchain image — the rotation-only view + projection
  the sky pass draws its far-plane cube with (same layout as the camera's).

Every struct here mirrors its Slang declaration byte for byte, and every
field slot carries a real property — the vec3s are grouped so the trailing
float (a scalar parameter) fills the 16-byte vec4, so the layouts are
identical under any struct packing rule (std140 or std430) with no
padding floats anywhere.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyglm import glm

    from mosaic.engine.core.light import Light

# how many point lights the shader's fixed-size loop covers — the Slang
# LightsUbo hardcodes the same number; changing one means changing both
MAX_LIGHTS = 16

# the byte size of the model-matrix half of an EntityUbo slice — where the
# material's surface parameters begin (ScenePass writes the two halves
# separately: matrices per frame, parameters once)
MODEL_MATRIX_BYTES = 64


def _flatten(matrix: glm.mat4) -> tuple[float, ...]:
    """
    Flatten a matrix column by column — 16 floats, std140-compatible.

    glm matrices are column-major and the shaders read mat4 as column-major,
    so the column-by-column order is exactly what std140 expects.
    """
    return tuple(float(matrix[column][row]) for column in range(4) for row in range(4))


@dataclass(slots=True)
class EntityUniformBuffer:
    """
    Per-entity UBO slice (binding 0): model matrix + material parameters.

    96 bytes total: the 64-byte matrix (see ``MODEL_MATRIX_BYTES``)
    followed by two fully-packed vec4s with no padding floats — the vec3s
    share each 16-byte slot with the scalar parameters (base color +
    roughness, then metallic + emissive), and the shader decodes the
    channels accordingly. Every field is 16-byte aligned and the whole
    struct is a multiple of 16, so the layout is identical under any
    packing rule. Roughness/metallic ride along for the PBR future — the
    current flat shading model reads only base_color and emissive.
    """

    model: glm.mat4
    base_color: glm.vec3
    roughness: float
    metallic: float
    emissive: glm.vec3

    def to_bytes(self) -> bytes:
        """Pack into GPU readable bytes: 24 floats, column-major matrix first."""
        return struct.pack(
            "<24f",
            *_flatten(self.model),
            self.base_color.x,
            self.base_color.y,
            self.base_color.z,
            self.roughness,
            self.metallic,
            self.emissive.x,
            self.emissive.y,
            self.emissive.z,
        )


@dataclass(slots=True)
class CameraUniformBuffer:
    """
    Per-swapchain-image camera (binding 1): view + projection = 128 bytes.

    One buffer because view and projection always change together (the
    camera owns both), so they share a single per-image upload. Only the
    vertex stage reads it — the flat shading model needs no eye position.
    """

    view: glm.mat4
    proj: glm.mat4

    def to_bytes(self) -> bytes:
        """Pack into GPU readable bytes: 32 floats, column-major matrices first."""
        return struct.pack("<32f", *_flatten(self.view), *_flatten(self.proj))


@dataclass(slots=True)
class SkyUniformBuffer:
    """
    Per-swapchain-image sky (binding 0): rotation-only view + projection = 128 bytes.

    Same 128-byte layout as ``CameraUniformBuffer`` (view + projection, both
    matrices read by the vertex stage only) — but the view matrix is the
    camera's with its translation column zeroed: the skybox cube is drawn at
    the far plane and must rotate with the camera yet never translate with
    it, so a sky drawn "at infinity" stays put as the camera flies. The
    SkyPass builds this from the camera every frame.
    """

    view: glm.mat4
    proj: glm.mat4

    def to_bytes(self) -> bytes:
        """Pack into GPU readable bytes: 32 floats, column-major matrices first."""
        return struct.pack("<32f", *_flatten(self.view), *_flatten(self.proj))


@dataclass(slots=True)
class LightsUniformBuffer:
    """
    Per-swapchain-image lights (binding 3): the scene's point lights.

    A fixed-size array of ``MAX_LIGHTS`` slots keeps the shader's loop a
    constant, branchless count. Unused slots are packed with zero color
    and intensity — every quantity they contribute multiplies by exactly
    zero — but with a *harmless* cutoff of 1.0 rather than zero: a zero
    cutoff would divide by zero for a fragment sitting exactly on the
    padded slot's position (the origin) and poison the accumulation with
    NaN.
    """

    lights: Sequence[Light]

    def to_bytes(self) -> bytes:
        """
        Pack into GPU readable bytes: 528 bytes.

        Each light fills one 32-byte slot (position+intensity, then
        color+cutoff, each pair a vec3/float padded to 16 bytes), unused
        slots are the zero-fill described above, and the trailing count
        (+ its padding to the 16-byte struct size) matches the shader.
        """
        packed = bytearray()
        for light in self.lights[:MAX_LIGHTS]:
            packed += struct.pack(
                "<8f",
                light.position.x,
                light.position.y,
                light.position.z,
                light.intensity,
                light.color.x,
                light.color.y,
                light.color.z,
                light.cutoff,
            )
        # zero intensity/color for the remaining slots, cutoff 1.0 (see above)
        while len(packed) < MAX_LIGHTS * 32:
            packed += struct.pack("<8f", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        # the count, plus padding to the 16-byte struct boundary — ints stay
        # 4-byte aligned under any packing rule
        packed += struct.pack("<4i", len(self.lights[:MAX_LIGHTS]), 0, 0, 0)
        return bytes(packed)
