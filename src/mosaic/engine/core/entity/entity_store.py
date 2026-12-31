"""
EntityStore — the engine's single owner of entity data.

This is the layer between the scene and the GPU (see scene-ownership.md):

* the *scene* only describes the starting situation (what goes where, under
  which registered resource IDs) and writes each entity's new transform
  state every frame — absolute values, never deltas or dirty flags;
* *this layer* owns every entity's data — position, rotation, scale, the
  rest anchors the scene oscillates around, and the mesh/material resource
  IDs — diffs the state against what the GPU last saw, composes the model
  matrices that changed (numpy batch, no per-entity Python), and publishes
  one packed matrix buffer the renderer copies from.

Because the diff compares real state instead of a declared mask, changes
from *any* source are picked up automatically — the demo's animation today,
a handle write, a scripting layer or a data-driven scene edit tomorrow. An
entity that does not move reproduces its values bit for bit (zero motion
parameters produce exactly zero change), so it drops out of the diff with
no tolerance fiddling and is never recomposed or re-uploaded.

The packed matrix buffer *is* the publication: one (N, 16) float32 array
holding every entity's model matrix column-major (the layout the model UBO
and the shaders expect). The renderer bulk-copies it into each swapchain
image's UBO buffer whenever ``models_version`` changes — no intermediate
blob, no consume-once channel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pyglm import glm

from mosaic.engine.core.entity.entity_handle import EntityHandle
from mosaic.engine.utils.math_utils import mat4_upper_3x3_rows

if TYPE_CHECKING:
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.renderer.assets.material import Material
    from mosaic.engine.renderer.assets.mesh import Mesh


def _rotation_rows(value: glm.mat4 | np.ndarray | None, count: int) -> np.ndarray:
    """Normalize a place()-time rotation to (count, 3, 3) float32 rows."""
    if value is None:
        return np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
    if isinstance(value, glm.mat4):
        # one rotation for the whole batch: the upper-left 3x3, via the
        # shared glm layout contract (see utils/math_utils)
        upper = mat4_upper_3x3_rows(value)
        return np.tile(np.asarray(upper, dtype=np.float32), (count, 1, 1))
    rows = np.asarray(value, dtype=np.float32)
    if rows.shape != (count, 3, 3):
        error = f"rotation must be (n, 3, 3) for n = {count} entities, got shape {rows.shape}"
        raise ValueError(error)
    return rows


def _scale_rows(value: glm.vec3 | np.ndarray | None, count: int) -> np.ndarray:
    """Normalize a place()-time scale to (count, 3) float32 rows."""
    if value is None:
        return np.ones((count, 3), dtype=np.float32)
    if isinstance(value, glm.vec3):
        return np.tile(np.asarray((value.x, value.y, value.z), dtype=np.float32), (count, 1))
    rows = np.asarray(value, dtype=np.float32)
    if rows.shape != (count, 3):
        error = f"scale must be (n, 3) for n = {count} entities, got shape {rows.shape}"
        raise ValueError(error)
    return rows


class EntityStore:
    """
    All entity data in one place: state, anchors, resource IDs, matrices.

    Rows are the entity index — array row *i* is entity *i* everywhere
    (state arrays, ID columns, packed matrix rows, descriptor set slots).
    State arrays are exposed by reference so the scene's ``update()`` can
    mutate them in place; consumers must write through them (or through the
    store's ``set_translation``/``set_scale``), never rebind them.
    """

    _assets: AssetRegistry
    # live transform state — the scene's output, this layer's input
    _position: np.ndarray  # (N, 3) float32
    _rotation: np.ndarray  # (N, 3, 3) float32
    _scale: np.ndarray  # (N, 3) float32
    # the rest anchors: where an entity *belongs* — position bobs around
    # the rest position, scale pulses around the rest scale. The scene's
    # update() reads them as its oscillation bases; authoritative writes
    # (set_translation/set_scale, and the handle that routes through them)
    # move state and anchor together so the next update() cannot snap a
    # move back.
    _rest_position: np.ndarray  # (N, 3) float32
    _rest_scale: np.ndarray  # (N, 3) float32
    # interned registry IDs — what each entity draws (see AssetRegistry)
    _mesh_ids: np.ndarray  # (N,) int32
    _material_ids: np.ndarray  # (N,) int32
    # optional names — the human face of entity identity: name -> row and
    # row -> name, kept in lockstep. Naming is authoring sugar (by_name /
    # rename); every mechanism below still speaks in rows
    _names: dict[str, int]
    _entity_names: dict[int, str]
    # the state the GPU was last given — the reference side of the diff
    _last_position: np.ndarray
    _last_rotation: np.ndarray
    _last_scale: np.ndarray
    # the publication: every entity's model matrix, (N, 16) float32,
    # column-major (element (row r, column c) at [i, c * 4 + r]). Written
    # in place; the renderer bulk-copies it into the UBO buffers.
    _models: np.ndarray
    # bumps whenever _models changes — the renderer's change signal
    _models_version: int

    def __init__(self, assets: AssetRegistry) -> None:
        self._assets = assets
        self._position = np.zeros((0, 3), dtype=np.float32)
        self._rotation = np.zeros((0, 3, 3), dtype=np.float32)
        self._scale = np.zeros((0, 3), dtype=np.float32)
        self._rest_position = np.zeros((0, 3), dtype=np.float32)
        self._rest_scale = np.zeros((0, 3), dtype=np.float32)
        self._mesh_ids = np.zeros((0,), dtype=np.int32)
        self._material_ids = np.zeros((0,), dtype=np.int32)
        self._names = {}
        self._entity_names = {}
        self._last_position = self._position.copy()
        self._last_rotation = self._rotation.copy()
        self._last_scale = self._scale.copy()
        self._models = np.zeros((0, 16), dtype=np.float32)
        self._models_version = 0

    @property
    def entity_count(self) -> int:
        """How many entities the store holds."""
        return len(self._position)

    @property
    def position(self) -> np.ndarray:
        """Live positions — (N, 3), mutated in place by the scene's update()."""
        return self._position

    @property
    def rotation(self) -> np.ndarray:
        """Live rotation stack — (N, 3, 3), mutated in place."""
        return self._rotation

    @property
    def scale(self) -> np.ndarray:
        """Live scales — (N, 3), mutated in place by the scene's update()."""
        return self._scale

    @property
    def rest_position(self) -> np.ndarray:
        """Rest positions — (N, 3); the scene's oscillation bases."""
        return self._rest_position

    @property
    def rest_scale(self) -> np.ndarray:
        """Rest scales — (N, 3); the scene's pulse bases."""
        return self._rest_scale

    @property
    def mesh_ids(self) -> np.ndarray:
        """Per-entity mesh resource IDs — (N,) int32 (the renderer's build-time input)."""
        return self._mesh_ids

    @property
    def material_ids(self) -> np.ndarray:
        """Per-entity material resource IDs — (N,) int32 (the renderer's build-time input)."""
        return self._material_ids

    @property
    def models_packed(self) -> np.ndarray:
        """
        The packed model matrix buffer — (N, 16) float32, column-major.

        C-contiguous and written in place: the renderer bulk-copies it
        into the GPU (one memmove when the UBO stride is dense) whenever
        ``models_version`` changes.
        """
        return self._models

    @property
    def models_version(self) -> int:
        """Bumps whenever the packed buffer changes (the renderer's change signal)."""
        return self._models_version

    def place(
        self,
        mesh: str,
        material: str,
        positions: np.ndarray,
        rotation: glm.mat4 | np.ndarray | None = None,
        scale: glm.vec3 | np.ndarray | None = None,
        name: str | None = None,
    ) -> None:
        """
        Place a batch of entities under registered resource IDs.

        Appends rows: `positions` is (n, 3); `rotation`/`scale` are one
        glm value for the whole batch, a per-entity (n, 3, 3)/(n, 3)
        stack, or None for identity/unit. Each placed entity's state and
        rest anchor start identical (the placement transform is where it
        belongs), and its model matrix is composed immediately — the
        packed buffer must always hold a valid matrix for every entity,
        including the ones that never move and would never be recomposed
        by a later sync.

        `name` optionally gives the placed entity a human-readable identity
        (single-entity batches only — see by_name/rename); it is pure
        authoring sugar, the row index remains the entity's real identity.

        Build-time authoring: the renderer sizes its UBOs and descriptor
        sets from the entity count when the pass is created, so placement
        must happen before the scene is handed to the renderer (runtime
        add/remove is REVIEW item 6). A typo'd resource ID fails here,
        loudly — never silently at draw time.
        """
        positions = np.asarray(positions, dtype=np.float32)
        # a batch must match the store's own state layout — one (x, y, z)
        # vector per entity — in dimensionality *and* trailing columns
        if positions.ndim != self._position.ndim or positions.shape[1:] != self._position.shape[1:]:
            columns = self._position.shape[1]
            error = f"positions must be (n, {columns}), got shape {positions.shape}"
            raise ValueError(error)
        count = positions.shape[0]
        start = len(self._position)

        # a name identifies ONE entity: on a batch of n it would leave
        # n-1 rows unreachable by it — fail loudly here (same rule as a
        # typo'd resource ID), before any array grows
        if name is not None and count != 1:
            error = f"a name must identify a single entity, got a batch of {count}"
            raise ValueError(error)

        # resolve the IDs once for the batch — a typo'd ID fails here,
        # loudly, never silently at draw time
        mesh_id = self._assets.mesh_id(mesh)
        material_id = self._assets.material_id(material)

        rotation_rows = _rotation_rows(rotation, count)
        scale_rows = _scale_rows(scale, count)

        # grow every parallel array by the batch size (reallocation — see
        # _grow for why in-place resize is off the table)
        self._grow(count)

        # the new rows: state and rest anchor start identical, and the
        # resource IDs are constant for the batch
        self._position[start:] = positions
        self._rotation[start:] = rotation_rows
        self._scale[start:] = scale_rows
        self._rest_position[start:] = positions
        self._rest_scale[start:] = scale_rows
        self._mesh_ids[start:] = mesh_id
        self._material_ids[start:] = material_id

        # compose the new rows right away: the packed buffer must always
        # hold a valid matrix for every entity (the renderer's initial
        # fill copies it wholesale, and rows that never move are never
        # recomposed again)
        self._compose_into(np.arange(start, start + count))

        # the snapshots start out "already published" for the new rows —
        # the first sync must not see the placement itself as dirty
        np.copyto(self._last_position[start:], self._position[start:])
        np.copyto(self._last_rotation[start:], self._rotation[start:])
        np.copyto(self._last_scale[start:], self._scale[start:])

        if name is not None:
            self._register_name(start, name)

    def entity(self, index: int) -> EntityHandle:
        """
        Get a handle for one entity, for targeted per-entity updates.

        This is the way to reach one entity by its place in the store —
        "move the crate", "spin the door". Bounds-checked here rather than
        at first property access: numpy's negative indexing would silently
        address a row from the end, which is exactly the kind of quiet bug
        an authoring API should not have.
        """
        self._check_entity_index(index)
        return EntityHandle(self, index)

    def by_name(self, name: str) -> EntityHandle:
        """
        Get the handle of the entity placed under `name` (see place/rename).

        Pure lookup sugar: names resolve to the row the entity always
        occupied, and the returned handle is indistinguishable from the
        one entity() gives — "move the house" and "move row 0" are the
        same write. Unknown names raise (listing what is known) rather
        than returning None, so a typo fails at the call site.
        """
        index = self._names.get(name)
        if index is None:
            known = ", ".join(sorted(self._names)) or "(none)"
            error = f"no entity named {name!r} (known names: {known})"
            raise KeyError(error)
        return EntityHandle(self, index)

    def rename(self, index: int, name: str) -> None:
        """
        Give the entity at `index` the name `name` (replacing any it held).

        The row is unaffected — only the name table changes — so handles
        and descriptor slots keep working mid-scene.
        """
        self._check_entity_index(index)
        self._register_name(index, name)

    def _register_name(self, index: int, name: str) -> None:
        """
        Bind `name` to `index`, dropping whatever name the row held before.

        Both maps are updated together (name -> row for by_name, row ->
        name so rename can find and retire the old entry). A name already
        held by *another* row raises — silent rebinding would leave two
        authors believing they moved the same entity.
        """
        other = self._names.get(name)
        if other is not None and other != index:
            error = f"entity {other} already holds the name {name!r}"
            raise ValueError(error)
        old = self._entity_names.pop(index, None)
        if old is not None:
            del self._names[old]
        self._names[name] = index
        self._entity_names[index] = name

    def set_translation(self, index: int, value: glm.vec3) -> None:
        """
        Authoritative write of one entity's position: state and anchor move together.

        The scene's update() re-derives the bobbing Z from the rest anchor
        every frame, so writing the state array alone would snap the
        entity back to its old home on the next frame. Moving an entity
        means moving where it lives — the anchor — and the bob then
        oscillates around the new position. EntityHandle.translation
        routes here.
        """
        self._check_entity_index(index)
        self._position[index] = (value.x, value.y, value.z)
        self._rest_position[index] = (value.x, value.y, value.z)

    def set_scale(self, index: int, value: glm.vec3) -> None:
        """
        Authoritative write of one entity's scale — the pulse anchor moves with it.

        The scene's update() pulses scale around the rest scale, so the
        write has to move the anchor too (same reasoning as
        set_translation). EntityHandle.scale routes here.
        """
        self._check_entity_index(index)
        self._scale[index] = (value.x, value.y, value.z)
        self._rest_scale[index] = (value.x, value.y, value.z)

    def mesh(self, index: int) -> Mesh:
        """The Mesh the entity at `index` draws (resolved through the registry)."""
        self._check_entity_index(index)
        return self._assets.mesh_at(int(self._mesh_ids[index]))

    def material(self, index: int) -> Material:
        """The Material the entity at `index` draws (resolved through the registry)."""
        self._check_entity_index(index)
        return self._assets.material_at(int(self._material_ids[index]))

    def sync(self) -> None:
        """
        Recompose and publish the entities whose transforms changed.

        This is the whole sync layer: compare the live state against the
        state the GPU was last given, compose model = T * R * S for the
        rows that differ, advance the snapshots, bump the version. One
        numpy expression finds the movers (bitwise != over the state
        arrays — no tolerance, no dirty flags), and everything after it
        is batch work on the movers only. Entities that did not move
        reproduce their rows exactly, so they drop out of the diff with
        nothing to bookkeep — zero motion parameters produce exactly zero
        change, no mask needed.
        """
        moved = (
            (self._position != self._last_position).any(axis=1)
            | (self._rotation != self._last_rotation).any(axis=(1, 2))
            | (self._scale != self._last_scale).any(axis=1)
        )
        dirty = np.flatnonzero(moved)
        if dirty.size == 0:
            return

        self._compose_into(dirty)

        # the snapshots advance to the state the GPU now has — the next
        # diff starts from here
        np.copyto(self._last_position, self._position)
        np.copyto(self._last_rotation, self._rotation)
        np.copyto(self._last_scale, self._scale)

        # the packed buffer changed: bump the version so every swapchain
        # image copies it on its next update (ScenePass tracks the version
        # per image — nothing can be left stale the way a consume-once
        # channel could)
        self._models_version += 1

    def _compose_into(self, indices: np.ndarray) -> None:
        """
        Write model = T * R * S for `indices` straight into the packed buffer.

        No matmuls are needed: R * diag(S) is R with its columns scaled by
        S (scale first, then rotate — the column-vector convention), and
        T only fills the last column (a vertex is scaled, then rotated,
        then translated). The packed buffer stores each matrix column-major
        — the layout the model UBO and the shaders expect — so element
        (row r, column c) lands at packed[i, c * 4 + r]:

        * columns 0-2, rows 0-2: R * diag(S), three (n, 3) gathers — no
          transpose, no reshape, no per-entity temp;
        * column 3: the translation (x, y, z), plus the 1.0 in the (3, 3)
          slot;
        * the remaining slots (3, 7, 11) are zero padding, left at zero
          by the initial allocation.

        Every assignment is a C-speed gather/scatter into the store's own
        buffer — never a Python loop, never a temporary matrix array.
        """
        # R * diag(S): each column of R scaled by S component-wise
        rotated = self._rotation[indices] * self._scale[indices][:, None, :]
        packed = self._models
        packed[indices, 0:3] = rotated[:, :, 0]
        packed[indices, 4:7] = rotated[:, :, 1]
        packed[indices, 8:11] = rotated[:, :, 2]
        packed[indices, 12:15] = self._position[indices]
        packed[indices, 3] = 0.0
        packed[indices, 15] = 1.0

    def _check_entity_index(self, index: int) -> None:
        """Reject indices that would silently address the wrong row."""
        count = len(self._position)
        if not 0 <= index < count:
            error = f"entity index {index} is out of range (the store holds {count})"
            raise IndexError(error)

    def _grow(self, rows: int) -> None:
        """
        Grow every parallel array by `rows` rows.

        Reallocation, not in-place resize: numpy refuses ndarray.resize
        on arrays any other object references (the state arrays always
        are — the store's own attributes are the references the scene and
        the handles write through), and resize on a non-owning array is
        undefined territory anyway. The grown arrays own their data.
        """

        def grow(array: np.ndarray) -> np.ndarray:
            grown = np.zeros((array.shape[0] + rows, *array.shape[1:]), dtype=array.dtype)
            grown[: array.shape[0]] = array
            return grown

        self._position = grow(self._position)
        self._rotation = grow(self._rotation)
        self._scale = grow(self._scale)
        self._rest_position = grow(self._rest_position)
        self._rest_scale = grow(self._rest_scale)
        self._mesh_ids = grow(self._mesh_ids)
        self._material_ids = grow(self._material_ids)
        self._last_position = grow(self._last_position)
        self._last_rotation = grow(self._last_rotation)
        self._last_scale = grow(self._last_scale)
        self._models = grow(self._models)
