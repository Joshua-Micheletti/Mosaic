"""
Automatic model-matrix sync: keeps the GPU's matrices in step with scene state.

The split of responsibilities this layer exists for:

* the *scene* updates the state of its resources (position, rotation,
  scale). That is all it does — it never marks anything dirty, composes
  model matrices, or talks to the GPU.
* *this layer* owns everything downstream of that. After the scene has
  set the new properties it diffs the current state against the state the
  GPU was last given, recomposes only the entities that actually changed,
  and publishes one blob of model matrices for the render path to upload.

Because the diff compares real state instead of a declared mask, the
scene author never thinks about dirty tracking, and changes from *any*
source are picked up — the demo's animation today, a scripting layer or a
data-driven scene edit tomorrow. An entity that does not move reproduces
its values bit for bit (zero motion parameters produce exactly zero
change), so it drops out of the diff with no tolerance fiddling and is
never recomposed or re-uploaded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # annotations only — neither is imported at runtime, so this module
    # stays numpy-only and free of any import cycle with the scene modules
    from mosaic.engine.core.demo_scene import DemoScene
    from mosaic.engine.renderer.assets.scene import Scene


class TransformSync:
    """
    Diff a scene's transform state and publish the matrices that changed.

    Owns the *last-uploaded* snapshot plus the persistent (N, 4, 4)
    staging buffer of model matrices. Once per frame, after the scene has
    advanced its state, `sync()` finds the entities whose transforms
    actually moved, recomposes only those into the staging buffer, and
    publishes the whole buffer as one blob — a single bulk copy in the
    pass is cheaper than tracking which slices moved.
    """

    # references to the scene's live transform state — the very arrays
    # DemoScene.update() mutates in place, so a diff here sees each frame's
    # new values. Held by reference, never copied: the scene owns the data.
    _position: np.ndarray  # (N, 3)
    _rotation: np.ndarray  # (N, 3, 3)
    _scale: np.ndarray  # (N, 3)
    # the render-side channel the composed blob is published through
    _scene: Scene
    # the state the GPU was last given — the reference side of the diff.
    # These are snapshots (copies), so the scene mutating its live arrays
    # cannot retroactively change what we compare against.
    _last_position: np.ndarray
    _last_rotation: np.ndarray
    _last_scale: np.ndarray
    # persistent staging buffer: every entity's current model matrix.
    # sync() writes the changed subset in place and publishes the whole
    # buffer; unchanged rows keep their previous (still correct) matrices.
    _models: np.ndarray  # (N, 4, 4)

    def __init__(self, scene: DemoScene) -> None:
        self._position = scene.position
        self._rotation = scene.rotation
        self._scale = scene.scale
        self._scene = scene.scene

        # the snapshot starts as a copy of the current state: the GPU's
        # model buffers were filled with these same transforms when the
        # pass was created, so the first sync — before anything has moved —
        # correctly finds nothing to upload
        self._last_position = self._position.copy()
        self._last_rotation = self._rotation.copy()
        self._last_scale = self._scale.copy()

        count = len(self._position)
        self._models = np.zeros((count, 4, 4), dtype=np.float32)
        # pre-compose every entity into the staging buffer: sync() publishes
        # the *whole* buffer as one blob, so it must always hold a correct
        # matrix for every entity — including the ones that never change and
        # would therefore never be written by a later sync. This initial fill
        # also matches what the pass put in the GPU buffers at creation.
        self._compose_into(np.arange(count))

    def sync(self) -> None:
        """
        Recompose and publish the entities whose transforms changed.

        Cheap when nothing moved: the diff is one vectorized comparison and
        an empty result returns before any composition or upload happens
        (the static side of the performance comparison). When something did
        move, only the changed subset pays the composition cost.
        """
        # which entities' state differs from what the GPU last saw. A
        # bitwise != is exact here rather than sloppy: an unchanged entity
        # reproduces its values bit for bit, so it drops out with no
        # tolerance to tune. Every comparison is a C-speed vectorized op —
        # never a per-entity Python loop.
        moved = (
            (self._position != self._last_position).any(axis=1)
            | (self._rotation != self._last_rotation).any(axis=(1, 2))
            | (self._scale != self._last_scale).any(axis=1)
        )
        dirty = np.flatnonzero(moved)
        if dirty.size == 0:
            return

        # recompose only the changed subset into the staging buffer; the
        # unchanged rows keep the (still correct) matrices already there
        self._compose_into(dirty)

        # the UBO wants column-major mat4s: swap each matrix's rows/cols
        # (the reshape copies), then hand over one flat float32 blob —
        # 64 bytes per entity, the layout _write_model_ubo packs. The blob
        # always covers every entity: one bulk copy in the pass is cheaper
        # than tracking which slices changed.
        flat = self._models.transpose(0, 2, 1).reshape(-1)
        self._scene.set_batch_models(flat.tobytes())

        # the GPU now holds the current state for every entity, so advance
        # the snapshot to what was just published — the next diff starts
        # from here
        np.copyto(self._last_position, self._position)
        np.copyto(self._last_rotation, self._rotation)
        np.copyto(self._last_scale, self._scale)

    def _compose_into(self, indices: np.ndarray) -> None:
        """
        Write model = T * R * S for `indices` into the staging buffer.

        No matmuls are needed: R * diag(S) is R with its columns scaled by S
        (scale first, then rotate), and T only fills the last column
        (column-vector convention: a vertex is scaled, then rotated, then
        translated). Every assignment is a C-speed gather/scatter — never a
        per-entity Python loop.
        """
        self._models[indices, :3, :3] = self._rotation[indices] * self._scale[indices][:, None, :]
        self._models[indices, :3, 3] = self._position[indices]
        self._models[indices, 3, 3] = 1.0
