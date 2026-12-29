"""
The demo scene: builds the engine's test grid and drives its animation.

All scene-side logic lives here so the Engine stays what it is supposed to
be — lifecycle, input, camera, and the render loop. The scene content is a
plain `Scene` of `SceneEntity`es (see renderer/assets/scene.py); this module
owns the grid construction and the per-entity animation.

This module is deliberately a *simulation* and nothing more: `update(dt)`
advances each entity's transform state and stops there. It never marks
anything dirty, composes model matrices, or talks to the GPU — that is the
TransformSync layer's job (core/transform_sync.py), which diffs this state
against what the GPU last saw and publishes only what changed. The scene
author therefore never has to think about which entities are dirty; they
just set the new properties.

The animation is general on purpose: every entity carries its own position,
rotation and scale as numpy arrays — the state TransformSync watches — and
its own motion parameters, so the same pipeline covers a uniformly spinning
grid, a half-static scene, or a scene where every entity's transform changes
every frame. Which entities move is data: the motion parameters are zero for
the static entities, and zero parameters produce exactly zero state change,
so the sync's diff leaves them alone on its own.

It is deliberately a code-built scene for now: the plan is to define scenes
as data (loaded without source code), at which point these arrays are
exactly what a scene file would carry — and TransformSync would drive them
unchanged.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from pyglm import glm

from mosaic.engine.core.entity_handle import EntityHandle
from mosaic.engine.renderer.assets.scene import Scene, SceneEntity
from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.renderer.assets.cache import ModelCache, TextureCache
    from mosaic.engine.renderer.assets.mesh import Mesh
    from mosaic.engine.renderer.assets.texture import Texture

# how many entities the demo grid holds — the performance knob. Every entity
# shares one mesh and one texture (the caches guarantee identity), so GPU
# memory stays flat while draw count, descriptor sets, and per-frame UBO
# writes scale linearly with this value. Raise it until the frame rate drops,
# then look at where the cost lands.
SCENE_ENTITY_COUNT = 100000

# world units between neighbouring entities of the grid
SCENE_ENTITY_SPACING = 2.0

# which entities carry motion: every SCENE_MOTION_STRIDE-th entity
# (2 = half the grid moves, the rest stay frozen — the static/dynamic
# performance comparison). Which entities move is data, not a flag hack:
# a data-driven scene would carry its own per-entity motion parameters
# instead of this stride.
SCENE_MOTION_STRIDE = 2

# base motion rates — each animated entity's parameters are these constants
# scaled by (0.5 + a per-entity variation), so the grid moves as a
# desynchronized wave rather than in unison. Zeroing a base constant stops
# that motion everywhere (the static side of the comparison).
SCENE_SPIN_SPEED = math.tau / 4.0  # radians/second around Z
SCENE_BOB_AMPLITUDE = 0.5  # world units of Z oscillation
SCENE_BOB_SPEED = math.tau / 2.0  # radians/second of the bob
SCENE_PULSE_AMPLITUDE = 0.2  # scale pulse depth (fraction of the base)
SCENE_PULSE_SPEED = math.tau / 3.0  # radians/second of the pulse


class DemoScene:
    """
    Build the demo grid and drive its per-entity animation.

    Owns the `Scene` handed to the renderer (exposed as `scene`) plus the
    per-entity transform state and motion parameters the animation needs.
    `update(dt)` advances the transform state and nothing else — turning
    that state into GPU model matrices is TransformSync's job (it watches
    the arrays exposed as `position`/`rotation`/`scale`). The engine only
    ever sees the `Scene` and calls `update(dt)` once per frame.

    Entities can also be authored object-style: `create_entity` adds one
    and returns an `EntityHandle` (core/entity_handle.py), `entity(index)`
    reaches an existing one, and the handle's properties write straight
    into the arrays below — authoring code never has to think in rows and
    columns while the engine stays data-driven underneath.
    """

    _scene: Scene
    # per-entity transform state — the simulation's output and TransformSync's
    # input, read once from the entities' TRS at startup (the SceneEntity TRS
    # parts are not consulted again). The rotation is a (N, 3, 3) stack: a
    # full rotation lives here per entity, not on the entity. Exposed as the
    # `position`/`rotation`/`scale` properties for TransformSync to watch.
    _position: np.ndarray  # (N, 3)
    _rotation: np.ndarray  # (N, 3, 3)
    _scale: np.ndarray  # (N, 3)
    # per-entity motion parameters (zero ⇒ the entity never moves)
    _spin_rate: np.ndarray  # (N,) radians/second around Z
    _bob_amplitude: np.ndarray  # (N,)
    _bob_frequency: np.ndarray  # (N,)
    _bob_phase: np.ndarray  # (N,)
    _pulse_amplitude: np.ndarray  # (N,)
    _pulse_frequency: np.ndarray  # (N,)
    _pulse_phase: np.ndarray  # (N,)
    # the oscillation anchors: position bobs around the base position,
    # scale pulses around the base scale
    _base_position: np.ndarray  # (N, 3)
    _base_scale: np.ndarray  # (N, 3)
    _time: float

    def __init__(self, model_cache: ModelCache, texture_cache: TextureCache) -> None:
        self._scene = self._build_scene(model_cache, texture_cache)
        count = len(self._scene.entities)

        # transform state, read once from the entities' TRS; the rotation
        # starts at identity (the entity's glm rotation is not used — the
        # (N, 3, 3) stack is the rotation's home now)
        self._position = np.array(
            [
                (entity.translation.x, entity.translation.y, entity.translation.z)
                for entity in self._scene.entities
            ],
            dtype=np.float32,
        )
        self._rotation = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
        self._scale = np.array(
            [(entity.scale.x, entity.scale.y, entity.scale.z) for entity in self._scene.entities],
            dtype=np.float32,
        )
        self._base_position = self._position.copy()
        self._base_scale = self._scale.copy()

        # motion parameters: one deterministic per-entity variation in
        # [0, 1) — the classic sin-dot hash of the index — drives every
        # parameter, so neighbouring entities move out of sync. No RNG,
        # no per-entity Python loop; a data-driven scene would carry
        # these values explicitly instead.
        index = np.arange(count, dtype=np.float32)
        variation = np.abs(np.sin(index * 12.9898 + 78.233) * 43758.5453) % 1.0
        animated = np.zeros(count, dtype=bool)
        animated[::SCENE_MOTION_STRIDE] = True

        self._spin_rate = np.where(animated, SCENE_SPIN_SPEED * (0.5 + variation), 0.0)
        self._bob_amplitude = np.where(animated, SCENE_BOB_AMPLITUDE * (0.5 + variation), 0.0)
        self._bob_frequency = np.where(animated, SCENE_BOB_SPEED * (0.5 + variation), 0.0)
        self._bob_phase = np.where(animated, variation * math.tau, 0.0)
        self._pulse_amplitude = np.where(animated, SCENE_PULSE_AMPLITUDE * (0.5 + variation), 0.0)
        self._pulse_frequency = np.where(animated, SCENE_PULSE_SPEED * (0.5 + variation), 0.0)
        self._pulse_phase = np.where(animated, variation * math.tau, 0.0)
        self._time = 0.0

    @property
    def scene(self) -> Scene:
        """The scene this demo builds — what the renderer draws."""
        return self._scene

    @property
    def position(self) -> np.ndarray:
        """Live per-entity positions — (N, 3), mutated in place by update().

        TransformSync watches this array by reference (not a copy) to find
        the entities that moved, so the simulation and the sync share one
        source of truth.
        """
        return self._position

    @property
    def rotation(self) -> np.ndarray:
        """Live per-entity rotation stack — (N, 3, 3), mutated in place."""
        return self._rotation

    @property
    def scale(self) -> np.ndarray:
        """Live per-entity scales — (N, 3), mutated in place by update()."""
        return self._scale

    def update(self, dt: float) -> None:
        """
        Advance every entity's motion by `dt` seconds — and nothing else.

        Rotation integrates each entity's Z-axis rate into its rotation
        matrix (incrementally, at C speed); position bobs around the grid
        position and scale pulses around the base scale — both per-entity
        sinusoids. That is the simulation's whole job: it writes the new
        transform state and returns. Working out what changed and getting
        it to the GPU is TransformSync's concern (it diffs this state), so
        there is no dirty bookkeeping here for the scene author to get
        wrong. Entities with zero motion parameters reproduce their state
        bit for bit, and the sync leaves them alone on its own.

        A zero dt advances nothing and returns early — the state is
        unchanged, so the sync's next diff comes back empty and nothing is
        published (the static side of the comparison).
        """
        if dt == 0.0:
            return
        self._time += dt

        # rotation: incremental Z rotation at each entity's rate. A zero
        # rate gives delta 0 → cos 1, sin 0 → the static rows come back
        # unchanged (exactly — no mask or branch needed)
        delta = self._spin_rate * dt
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)
        rotation = self._rotation
        new_x = cos_d[:, None] * rotation[:, 0, :] - sin_d[:, None] * rotation[:, 1, :]
        new_y = sin_d[:, None] * rotation[:, 0, :] + cos_d[:, None] * rotation[:, 1, :]
        rotation[:, 0, :] = new_x
        rotation[:, 1, :] = new_y

        # position: bob around the grid position (only Z oscillates; X/Y
        # never leave their base values)
        bob = np.sin(self._bob_frequency * self._time + self._bob_phase)
        self._position[:, 2] = self._base_position[:, 2] + self._bob_amplitude * bob

        # scale: pulse around the base scale (the factor is per entity —
        # [:, None] spreads it over the three axes)
        pulse = np.sin(self._pulse_frequency * self._time + self._pulse_phase)
        self._scale[:] = self._base_scale * (1.0 + self._pulse_amplitude * pulse)[:, None]

    def entity(self, index: int) -> EntityHandle:
        """
        Get a handle for an existing entity, for targeted per-entity updates.

        This is the way to reach one entity by its place in the scene —
        "move the crate", "spin the door". Bounds-checked here rather than
        at first property access: numpy's negative indexing would silently
        address a row from the end, which is exactly the kind of quiet bug
        an authoring API should not have.
        """
        self._check_entity_index(index)
        return EntityHandle(self, index)

    def create_entity(
        self,
        mesh: Mesh,
        texture: Texture,
        translation: glm.vec3,
        rotation: glm.mat4 | None = None,
        scale: glm.vec3 | None = None,
    ) -> EntityHandle:
        """
        Add one entity to the scene and hand back its handle.

        The object-style authoring entry point: describe what the entity
        *is* (geometry, material, initial transform) and receive an
        EntityHandle whose properties write straight into the state
        arrays — no indices, no parallel-array bookkeeping on the caller's
        side. Under the hood this is data, exactly like a row a scene file
        would carry; the handle is syntax, the arrays are storage.

        Build-time only: the renderer sizes its UBOs and descriptor sets
        from the entity count when the pass is created, so entities must
        exist before the scene is handed to the renderer — and
        TransformSync holds the state arrays by reference, so creating
        after it is built would leave it watching the pre-growth arrays.
        Runtime add/remove (buffer growth, handle invalidation, sync
        re-sizing) is future work. Each call is O(N) — every array grows
        by one row — so bulk construction should keep building the arrays
        directly, as _build_scene does.

        A created entity starts static: every motion parameter is zero,
        so its state reproduces bit for bit and the sync's diff leaves it
        alone until something gives it motion.
        """
        entity = SceneEntity(
            mesh=mesh,
            texture=texture,
            translation=translation,
            rotation=rotation,
            scale=scale,
        )
        self._scene.entities.append(entity)
        index = len(self._scene.entities) - 1

        # every array parallel to the entities grows by one row; the new
        # row of each is written explicitly below, so the zeros
        # _grow_state leaves there never matter
        self._grow_state()

        # the creation transform is the entity's state and its oscillation
        # anchor; zero motion parameters keep the entity static
        self._position[index] = (translation.x, translation.y, translation.z)
        self._base_position[index] = self._position[index]
        self._scale[index] = (1.0, 1.0, 1.0) if scale is None else (scale.x, scale.y, scale.z)
        self._base_scale[index] = self._scale[index]
        if rotation is None:
            self._rotation[index] = np.eye(3, dtype=np.float32)
        else:
            # upper-left 3x3 of the glm mat4 — element (row r, column c)
            # lives at column c, row r in glm's column-major layout
            self._rotation[index] = [[rotation[c][r] for c in range(3)] for r in range(3)]
        for array in (
            self._spin_rate,
            self._bob_amplitude,
            self._bob_frequency,
            self._bob_phase,
            self._pulse_amplitude,
            self._pulse_frequency,
            self._pulse_phase,
        ):
            array[index] = 0.0

        return EntityHandle(self, index)

    def set_translation(self, index: int, value: glm.vec3) -> None:
        """
        Authoritative write of one entity's position: state and anchor move together.

        update() re-derives each entity's Z position from its anchor every
        frame, so writing the state array alone would snap the entity back
        to its old home on the next frame. Moving an entity means moving
        where it lives — the anchor — and the bob then oscillates around
        the new position. EntityHandle.translation routes here.
        """
        self._check_entity_index(index)
        self._position[index] = (value.x, value.y, value.z)
        self._base_position[index] = (value.x, value.y, value.z)

    def set_scale(self, index: int, value: glm.vec3) -> None:
        """
        Authoritative write of one entity's scale — the pulse anchor moves with it.

        update() pulses scale around the base scale, so the write has to
        move the base too (same reasoning as set_translation).
        """
        self._check_entity_index(index)
        self._scale[index] = (value.x, value.y, value.z)
        self._base_scale[index] = (value.x, value.y, value.z)

    def _check_entity_index(self, index: int) -> None:
        """Reject indices that would silently address the wrong row."""
        count = len(self._scene.entities)
        if not 0 <= index < count:
            error = f"entity index {index} is out of range (scene holds {count})"
            raise IndexError(error)

    def _grow_state(self) -> None:
        """
        Add one row to every array that is parallel to the entities.

        Reallocation, not in-place resize: numpy refuses ndarray.resize
        on arrays any other object references (the state arrays always
        are — the instance attributes, the handles' lookups,
        TransformSync), and resize on a non-owning array (np.tile can
        hand one of those out) is undefined territory anyway. The grown
        arrays own their data; the caller writes the new rows, so the
        zeros never matter.
        """

        def grow(array: np.ndarray) -> np.ndarray:
            grown = np.zeros((array.shape[0] + 1, *array.shape[1:]), dtype=array.dtype)
            grown[: array.shape[0]] = array
            return grown

        self._position = grow(self._position)
        self._rotation = grow(self._rotation)
        self._scale = grow(self._scale)
        self._base_position = grow(self._base_position)
        self._base_scale = grow(self._base_scale)
        self._spin_rate = grow(self._spin_rate)
        self._bob_amplitude = grow(self._bob_amplitude)
        self._bob_frequency = grow(self._bob_frequency)
        self._bob_phase = grow(self._bob_phase)
        self._pulse_amplitude = grow(self._pulse_amplitude)
        self._pulse_frequency = grow(self._pulse_frequency)
        self._pulse_phase = grow(self._pulse_phase)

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
        SCENE_ENTITY_SPACING, at identity rotation and unit scale — their
        TRS parts seed the per-entity animation state (see __init__);
        which of them move is data (the motion parameters, built from
        SCENE_MOTION_STRIDE and the base rate constants).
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
