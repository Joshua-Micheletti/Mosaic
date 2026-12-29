"""
EntityHandle — the object-style face of the engine's array-based state.

Scene code thinks in entities ("the crate", "the door"), not in rows of
parallel numpy arrays. This module bridges the two worlds: an EntityHandle
is a lightweight `(scene, index)` pair whose properties read and write
straight into the state arrays TransformSync watches. The handle holds no
transform data of its own — the arrays are the single source of truth — so
an entity moved through a handle is indistinguishable from one animated in
bulk: the sync's diff picks the change up on the next frame, with no dirty
flags and no special case anywhere.

That is the whole trick behind "write scene code that looks object-oriented
while the engine stays data-driven underneath": the handle is syntax, the
arrays are storage. A future data-driven scene feeds the same arrays from a
scene file; gameplay code reaches for handles when it needs to move one
specific entity.

The handle's owner contract: it reads the state through the `position`,
`rotation` and `scale` array properties, and routes transform *writes*
through the owner's `set_translation`/`set_scale` methods so the owner can
keep its own invariants in step (DemoScene: the oscillation anchors — see
`DemoScene.set_translation`). Rotation has no anchor (the simulation
integrates spin *into* the stored matrix), so it writes the array directly.

Handles stay valid for updates for their whole lifetime (they are indices,
not snapshots). Creating entities is a build-time operation — see
`DemoScene.create_entity` — because the renderer sizes its GPU buffers from
the entity count when the pass is created.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyglm import glm

if TYPE_CHECKING:
    from mosaic.engine.core.demo_scene import DemoScene
    from mosaic.engine.renderer.assets.mesh import Mesh
    from mosaic.engine.renderer.assets.texture import Texture


class EntityHandle:
    """
    A live view of one entity's slice of the scene's state arrays.

    Every property goes straight through to the arrays (by index), so a
    write here is immediately visible to the simulation and to
    TransformSync — there is no cached copy that can fall out of date. The
    glm-typed surface (vec3 translation/scale, mat4 rotation) is for the
    author's convenience; the storage underneath is the engine's numpy
    state, converted one entity at a time (a per-write conversion is
    nanoseconds — bulk paths never come through here).
    """

    _scene: DemoScene
    _index: int

    def __init__(self, scene: DemoScene, index: int) -> None:
        self._scene = scene
        self._index = index

    def __repr__(self) -> str:
        """Short identity — the handle is (scene, index), nothing else."""
        return f"EntityHandle(index={self._index})"

    @property
    def index(self) -> int:
        """This entity's row in the scene's state arrays."""
        return self._index

    @property
    def translation(self) -> glm.vec3:
        """The entity's position — a copy of its row in the position array."""
        return glm.vec3(*self._scene.position[self._index].tolist())

    @translation.setter
    def translation(self, value: glm.vec3) -> None:
        # through the scene, not the raw array: the scene keeps its
        # oscillation anchor in step, so update() won't re-derive the new
        # Z from the old anchor and snap the write back next frame
        self._scene.set_translation(self._index, value)

    @property
    def scale(self) -> glm.vec3:
        """The entity's scale — a copy of its row in the scale array."""
        return glm.vec3(*self._scene.scale[self._index].tolist())

    @scale.setter
    def scale(self, value: glm.vec3) -> None:
        # same anchor reasoning as translation: scale pulses around the
        # base scale, so the write has to move the base too
        self._scene.set_scale(self._index, value)

    @property
    def rotation(self) -> glm.mat4:
        """
        The entity's rotation as a mat4 — the stored 3x3 rotation embedded
        in an identity frame. The state stack holds pure rotations;
        translation and scale live in their own arrays, so a mat4 built
        here never carries them.
        """
        rot = self._scene.rotation[self._index]
        # glm matrices are column-major: column c holds this column's row
        # elements as (x, y, z, w) = rows 0..3; the fourth column/row stay
        # the identity's
        return glm.mat4(
            glm.vec4(*rot[:, 0].tolist(), 0.0),
            glm.vec4(*rot[:, 1].tolist(), 0.0),
            glm.vec4(*rot[:, 2].tolist(), 0.0),
            glm.vec4(0.0, 0.0, 0.0, 1.0),
        )

    @rotation.setter
    def rotation(self, value: glm.mat4) -> None:
        # keep the upper-left 3x3: element (row r, column c) lives at
        # column c, row r in glm's column-major layout. The state stack
        # stores pure rotations, so any translation/scale baked into the
        # argument is ignored — use the translation/scale properties for
        # those
        self._scene.rotation[self._index] = [[value[c][r] for c in range(3)] for r in range(3)]

    @property
    def mesh(self) -> Mesh:
        """The entity's geometry — build-time data behind the handle."""
        return self._scene.scene.entities[self._index].mesh

    @property
    def texture(self) -> Texture:
        """The entity's texture — build-time data behind the handle."""
        return self._scene.scene.entities[self._index].texture
