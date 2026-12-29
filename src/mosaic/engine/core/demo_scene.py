"""
The demo scene: builds the engine's test grid and drives its spin animation.

All scene-side logic lives here so the Engine stays what it is supposed to
be — lifecycle, input, camera, and the render loop. The scene content is a
plain `Scene` of `SceneEntity`es (see renderer/assets/scene.py); this module
owns the grid construction and the per-frame animation state (the numpy
batch TRS stacks and the dirty flags), and publishes the recomposed matrices
through the scene's batch channel for the render path to upload.

It is deliberately a code-built scene for now: the plan is to define scenes
as data (loaded without source code), at which point this builder becomes one
of several scene sources. The animation half (`update` /
`_compose_batch_models`) is content-agnostic and survives that change.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from pyglm import glm

from mosaic.engine.renderer.assets.scene import Scene, SceneEntity
from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.renderer.assets.cache import ModelCache, TextureCache

# how many entities the demo grid holds — the performance knob. Every entity
# shares one mesh and one texture (the caches guarantee identity), so GPU
# memory stays flat while draw count, descriptor sets, and per-frame UBO
# writes scale linearly with this value. Raise it until the frame rate drops,
# then look at where the cost lands.
SCENE_ENTITY_COUNT = 100000

# world units between neighbouring entities of the grid
SCENE_ENTITY_SPACING = 2.0

# radians per second that the spinning entities' rotation advances
# around Z each frame — the dynamic-model performance knob. Set to 0.0
# for the static comparison: nothing is marked dirty, nothing is
# published, and the per-frame UBO work collapses to the camera buffer
# alone.
SCENE_SPIN_SPEED = math.tau / 4.0

# which entities the spin animation touches: every SCENE_SPIN_STRIDE-th
# entity (2 = half the scene spins, the other half keeps its last
# matrix — the dirty-subset composition in _compose_batch_models only
# recomposes the marked ones, so the unmarked half costs nothing per
# frame). 1 spins every entity.
SCENE_SPIN_STRIDE = 2

# the axis every entity spins around: the grid lies in the XY plane, so Z
# is its "up" and the spin reads as a turntable
SCENE_SPIN_AXIS = glm.vec3(0.0, 0.0, 1.0)


class DemoScene:
    """
    Build the demo grid and drive its per-frame spin animation.

    Owns the `Scene` handed to the renderer (exposed as `scene`) plus the
    numpy batch TRS state the animation needs. The engine only ever sees
    the `Scene` and calls `update(dt)` once per frame.
    """

    _scene: Scene
    # numpy batch TRS state: the cumulative spin angle (the rotation
    # matrix is built from the absolute angle), the static
    # translation/scale matrix stacks, built once from the entities'
    # TRS state (~20 ms, one-time), the staging buffer holding every
    # entity's current model matrix, and the batch dirty flags. The
    # staging buffer starts composed from the same TRS state
    # (identity rotation, so T @ S) and every entity starts dirty, so
    # the first frame publishes all N matrices; afterwards only the
    # dirty subset is recomposed (see _compose_batch_models).
    _spin_angle: float
    _batch_translation: np.ndarray
    _batch_scale: np.ndarray
    _batch_models: np.ndarray
    _batch_dirty: np.ndarray

    def __init__(self, model_cache: ModelCache, texture_cache: TextureCache) -> None:
        self._scene = self._build_scene(model_cache, texture_cache)
        self._spin_angle = 0.0
        self._batch_translation, self._batch_scale = self._build_batch_trs()
        self._batch_models = self._batch_translation @ self._batch_scale
        self._batch_dirty = np.ones(len(self._scene.entities), dtype=bool)

    @property
    def scene(self) -> Scene:
        """The scene this demo builds — what the renderer draws."""
        return self._scene

    def update(self, dt: float) -> None:
        """
        Advance the scene's animation by `dt` seconds.

        Dirty-driven spin: mark the entities whose transform changed
        (here: every SCENE_SPIN_STRIDE-th one, so half the scene by
        default), recompose only those with vectorized matmuls
        (`_compose_batch_models`), and publish one blob with every
        matrix; the render path bulk-copies it into the model buffer
        and skips the dirty scan entirely. The unmarked entities keep
        their previous matrices and cost nothing per frame.

        A zero spin angle (SCENE_SPIN_SPEED = 0.0 — the static side of
        the comparison) returns early: nothing is marked dirty, nothing
        is published, and the per-frame UBO work collapses to the camera
        buffer.
        """
        spin_angle = SCENE_SPIN_SPEED * dt
        if spin_angle == 0.0:
            return

        # mark the spinning subset only — the composition recomposes
        # exactly these (a stride of 1 dirties every entity)
        self._spin_angle += spin_angle
        self._batch_dirty[::SCENE_SPIN_STRIDE] = True
        self._compose_batch_models()

    def _build_scene(self, model_cache: ModelCache, texture_cache: TextureCache) -> Scene:
        """
        Build the demo scene: SCENE_ENTITY_COUNT copies of one model.

        Every entity references the same Mesh and Texture objects (the
        caches guarantee identity), so ScenePass uploads the geometry and
        the image once each and draws the mesh N times — the
        identity-based dedup in action. That makes SCENE_ENTITY_COUNT a
        clean performance knob: GPU memory stays flat while draw count,
        descriptor sets, and per-frame UBO writes scale linearly.

        Entities sit on a grid centred on the origin, evenly spaced by
        SCENE_ENTITY_SPACING, at identity rotation and unit scale, so
        translation is the only difference between them. SCENE_SPIN_SPEED
        animates a subset of the entities' rotation each frame (see
        update / SCENE_SPIN_STRIDE); set it to 0.0 to keep the
        transforms static.
        """
        # the cache returns the Model wrapper; the scene holds the inner
        # Mesh (pure geometry data) — every entity references the same
        # object, which is what the pass deduplicates on
        mesh = model_cache.get(important_directories["models"] / "viking_room.obj").mesh
        texture = texture_cache.get(important_directories["textures"] / "viking_room.png")

        # grid centred on the origin: enough columns to fit the count,
        # rows for whatever is left over, cells SCENE_ENTITY_SPACING apart
        cols = max(1, math.ceil(math.sqrt(SCENE_ENTITY_COUNT)))
        rows = math.ceil(SCENE_ENTITY_COUNT / cols)
        entities: list[SceneEntity] = []
        for index in range(SCENE_ENTITY_COUNT):
            col, row = index % cols, index // cols
            position = glm.vec3(
                (col - (cols - 1) / 2) * SCENE_ENTITY_SPACING,
                (row - (rows - 1) / 2) * SCENE_ENTITY_SPACING,
                0.0,
            )
            entities.append(SceneEntity(mesh=mesh, texture=texture, translation=position))

        return Scene(entities=entities)

    def _compose_batch_models(self) -> None:
        """
        Recompose the dirty entities' model matrices and publish the blob.

        The dirty scan (`flatnonzero`) and the flag reset are single
        vectorized calls — never a per-entity Python loop — and only the
        dirty subset pays the matrix math: its translation/scale slices
        are gathered, composed with vectorized matmuls, and scattered
        back into `_batch_models` by fancy indexing. Nothing dirty means
        nothing to do: the previous frame's data is still correct, and
        the render path's per-entity scan will find nothing to write.
        """
        dirty = np.flatnonzero(self._batch_dirty)
        if dirty.size == 0:
            return

        cos_a = math.cos(self._spin_angle)
        sin_a = math.sin(self._spin_angle)
        # Z-axis rotation, shared by every entity — per-entity angles or
        # axes would only need `rotation` as an (N, 4, 4) stack; the
        # matmul shapes below are identical
        rotation = np.array(
            [
                [cos_a, -sin_a, 0.0, 0.0],
                [sin_a, cos_a, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        # compose only the dirty subset and scatter it back into the
        # staging buffer (both sides of the assignment are C-speed)
        self._batch_models[dirty] = (
            self._batch_translation[dirty] @ rotation @ self._batch_scale[dirty]
        )
        self._batch_dirty[:] = False

        # the UBO wants column-major mat4s: swap each matrix's rows/cols
        # (the reshape copies), then hand over one flat float32 blob —
        # 64 bytes per entity, the same layout _write_model_ubo packs.
        # The blob always covers every entity: one bulk copy in the pass
        # is cheaper than tracking which slices changed.
        flat = self._batch_models.transpose(0, 2, 1).reshape(-1)
        self._scene.set_batch_models(flat.tobytes())

    def _build_batch_trs(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Build the static halves of the batch TRS stacks.

        One (N, 4, 4) float32 array each for the translation and scale
        matrices, read once from the entities' TRS state; the per-frame
        batch math only has to supply the rotation. Layout note: glm's
        mat4 is column-major while numpy arrays are read row-major, so a
        matrix's translation column sits at numpy's [:, :3, 3].
        """
        entities = self._scene.entities
        eye = np.eye(4, dtype=np.float32)

        positions = np.array(
            [
                (entity.translation.x, entity.translation.y, entity.translation.z)
                for entity in entities
            ],
            dtype=np.float32,
        )
        translation = np.tile(eye, (len(entities), 1, 1))
        translation[:, :3, 3] = positions

        scales = np.array(
            [(entity.scale.x, entity.scale.y, entity.scale.z) for entity in entities],
            dtype=np.float32,
        )
        scale = np.tile(eye, (len(entities), 1, 1))
        scale[:, 0, 0] = scales[:, 0]
        scale[:, 1, 1] = scales[:, 1]
        scale[:, 2, 2] = scales[:, 2]

        return translation, scale
