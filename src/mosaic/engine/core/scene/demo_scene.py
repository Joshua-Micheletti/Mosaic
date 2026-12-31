"""
The demo scene: the grid's starting state, and how it moves each frame.

The scene describes exactly two things (see scene-ownership.md):

* the *starting situation* — register the resources under readable IDs,
  then one call to EntityStore.place puts the whole grid in the world;
* the *per-frame motion* — update(dt) writes each entity's new transform
  state (absolute values, oscillating around the store's rest anchors)
  and stops there.

Everything downstream — which entities changed, how their model matrices
get composed, what the GPU sees — is the entity store's job
(core/entity/entity_store.py): it owns all entity data, diffs the state against
what the GPU last saw, and publishes the packed matrix buffer. The scene
never marks anything dirty and never talks to the GPU; changes from any
source (this animation, a handle write, a future scene file) are picked up
by the store's diff on its own.

The motion is general on purpose: every entity carries its own motion
parameters here (private to the scene — the store only ever sees the state
they produce), so the same update covers a uniformly spinning grid, a
half-static scene, or a scene where every transform changes every frame.
Zero parameters produce exactly zero state change, and the store's diff
leaves those entities alone on its own.

It is deliberately a code-built scene for now: the plan is to define
scenes as data (loaded without source code), at which point place()'s
arguments are exactly what a scene file would carry.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

import numpy as np
from pyglm import glm

from mosaic.engine.core.light import Light
from mosaic.engine.core.scene.scene import Scene
from mosaic.engine.renderer.assets.mesh import cube_mesh
from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.core.entity.entity_handle import EntityHandle
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry

# how many entities the demo grid holds — the performance knob. Every entity
# shares one mesh and one texture (the registry guarantees one loaded asset
# per file), so GPU memory stays flat while draw count, descriptor sets, and
# per-frame UBO writes scale linearly with this value. Raise it until the
# frame rate drops, then look at where the cost lands.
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

# the scene's lighting — the grid spans hundreds of units, so the shader's
# 0.03 ambient alone leaves everything pitch black (TestScene's single
# room-scale light can't reach this far). Instead: a ring of high, wide-
# cutoff point lights above the grid's centre, slowly orbiting, plus the
# placeholder sky so the background isn't void. The lights are scene data
# (Scene.add_light); update() moves them — the renderer repacks them every
# frame, no other plumbing.
SCENE_LIGHT_RING_COUNT = 8  # the shader's loop covers up to 16 (MAX_LIGHTS)
SCENE_LIGHT_RING_RADIUS = 60.0  # world units from the grid centre
SCENE_LIGHT_HEIGHT = 30.0  # world units up — lights the rooms from above
SCENE_LIGHT_CUTOFF = 200.0  # falloff radius: covers the ring's inner half
SCENE_LIGHT_INTENSITY = 4000.0  # inverse-square falloff needs a big multiplier
SCENE_LIGHT_ORBIT_DEGREES_PER_SECOND = 4.0  # the ring drifts slowly
SCENE_LIGHT_MARKER_SCALE = 0.5  # world units — half a room, visible at the
# ring's distance from the camera as a bright point of light


def _grid_positions() -> np.ndarray:
    """
    The starting layout: a grid of positions.

    SCENE_ENTITY_COUNT positions, centred on the origin, cells
    SCENE_ENTITY_SPACING apart.
    Enough columns to fit the count, rows for whatever is left over.
    Integer index math (exact), cast to float32 for placement — the grid
    is built once at startup, so clarity beats cleverness here.
    """
    cols = max(1, math.ceil(math.sqrt(SCENE_ENTITY_COUNT)))
    rows = math.ceil(SCENE_ENTITY_COUNT / cols)
    index = np.arange(SCENE_ENTITY_COUNT, dtype=np.int32)
    col = (index % cols).astype(np.float32)
    row = (index // cols).astype(np.float32)
    x = (col - (cols - 1) / 2) * SCENE_ENTITY_SPACING
    y = (row - (rows - 1) / 2) * SCENE_ENTITY_SPACING
    z = np.zeros(SCENE_ENTITY_COUNT, dtype=np.float32)
    return np.stack((x, y, z), axis=1)


class DemoScene(Scene):
    """
    The grid's starting state and its per-frame animation.

    Construction is the whole "starting situation": register the two
    resources, place the grid under their IDs, derive the per-entity
    motion parameters. update(dt) then writes the new transform state —
    absolute values around the store's rest anchors — and nothing else.
    Turning that state into GPU model matrices is the store's job (it
    watches the arrays it owns); the engine calls update(dt) once per
    frame and then store.sync().

    Reaching an existing entity for targeted updates goes through the
    store: store.entity(index) returns an EntityHandle
    (core/entity/entity_handle.py) whose properties write straight into the
    state. Authoring *new* rows is bulk-only — store.place() with any
    number of rows (one row is one entity); per-entity creation with
    motion parameters arrives with runtime add/remove (REVIEW item 6).
    """

    # per-entity motion parameters — the scene's private knowledge of
    # *how* things move; the store only ever sees the state they produce
    # (zero ⇒ the entity never moves)
    _spin_rate: np.ndarray  # (N,) radians/second around Z
    _bob_amplitude: np.ndarray  # (N,)
    _bob_frequency: np.ndarray  # (N,)
    _bob_phase: np.ndarray  # (N,)
    _pulse_amplitude: np.ndarray  # (N,)
    _pulse_frequency: np.ndarray  # (N,)
    _pulse_phase: np.ndarray  # (N,)
    _time: float
    _light_markers: list[EntityHandle]

    def __init__(self, store: EntityStore, assets: AssetRegistry) -> None:
        # the Scene base keeps self._store / self._assets for us; the sky
        # cubemap is declared by name (the same six gradient faces
        # TestScene uses — the renderer resolves the name through the
        # registry and SkyPass draws it behind the world)
        super().__init__(store, assets, sky_cubemap_name="sky")
        sky_dir = important_directories["textures"] / "skybox"
        assets.register_cubemap(
            "sky",
            [sky_dir / f"{face}.png" for face in ("px", "nx", "py", "ny", "pz", "nz")],
        )

        # the starting situation, in declaration order: name the files
        # under readable IDs (the registry — engine-owned — loads them),
        # then place the grid under those IDs. The scene never touches a
        # loader, a cache, or a store array row directly.
        assets.register_model("room", important_directories["models"] / "viking_room.obj")
        assets.register_texture("viking", important_directories["textures"] / "viking_room.png")
        assets.register_material("viking_room", "viking")
        store.place("room", "viking_room", _grid_positions())
        grid_count = store.entity_count

        # the light ring: evenly spaced around the circle, each at its own
        # base angle so update() can orbit them all at one shared rate.
        # Warm-white like TestScene's light — the room textures read best
        # under it, and the variety comes from the entities, not the light.
        self._light_base_angles = [
            math.tau * i / SCENE_LIGHT_RING_COUNT for i in range(SCENE_LIGHT_RING_COUNT)
        ]
        for angle in self._light_base_angles:
            self.add_light(
                Light(
                    position=glm.vec3(
                        SCENE_LIGHT_RING_RADIUS * math.cos(angle),
                        SCENE_LIGHT_RING_RADIUS * math.sin(angle),
                        SCENE_LIGHT_HEIGHT,
                    ),
                    color=glm.vec3(1.0, 0.95, 0.85),
                    intensity=SCENE_LIGHT_INTENSITY,
                    cutoff=SCENE_LIGHT_CUTOFF,
                )
            )

        # light markers: a small emissive cube sitting exactly at each
        # light's position, so the sources are visible as they orbit
        # (TestScene's pattern — the material zeroes its base color, so
        # the cube ignores lighting and shows pure emissive, reading as
        # the light itself rather than an object lit by it). ONE cube mesh
        # shared by every marker: mesh data uploads per registered mesh,
        # and all markers are the same cube — only the material differs
        # (emissive must match that light's color). Placed before the
        # motion parameters below so the arrays cover these rows too —
        # but excluded from the animation mask, so only the per-frame
        # translation writes move them (bob or spin would offset a marker
        # from the light it represents).
        assets.register_mesh("light_cube", cube_mesh())
        self._light_markers = []
        for i, light in enumerate(self.lights):
            marker_name = f"light_marker_{i}"
            assets.register_material(
                marker_name,
                "viking",  # albedo is required for now; the tint zeroes it out
                base_color=glm.vec3(0.0, 0.0, 0.0),
                emissive=light.color,
            )
            store.place(
                "light_cube",
                marker_name,
                np.array([light.position], dtype=np.float32),
                scale=glm.vec3(SCENE_LIGHT_MARKER_SCALE),
                name=marker_name,
            )
            self._light_markers.append(store.by_name(marker_name))

        # motion parameters: one deterministic per-entity variation in
        # [0, 1) — the classic sin-dot hash of the index — drives every
        # parameter, so neighbouring entities move out of sync. No RNG,
        # no per-entity Python loop; a data-driven scene would carry
        # these values explicitly instead.
        count = store.entity_count
        index = np.arange(count, dtype=np.float32)
        variation = np.abs(np.sin(index * 12.9898 + 78.233) * 43758.5453) % 1.0
        animated = np.zeros(count, dtype=bool)
        animated[:grid_count:SCENE_MOTION_STRIDE] = True

        self._spin_rate = np.where(animated, SCENE_SPIN_SPEED * (0.5 + variation), 0.0)
        self._bob_amplitude = np.where(animated, SCENE_BOB_AMPLITUDE * (0.5 + variation), 0.0)
        self._bob_frequency = np.where(animated, SCENE_BOB_SPEED * (0.5 + variation), 0.0)
        self._bob_phase = np.where(animated, variation * math.tau, 0.0)
        self._pulse_amplitude = np.where(animated, SCENE_PULSE_AMPLITUDE * (0.5 + variation), 0.0)
        self._pulse_frequency = np.where(animated, SCENE_PULSE_SPEED * (0.5 + variation), 0.0)
        self._pulse_phase = np.where(animated, variation * math.tau, 0.0)
        self._time = 0.0

    @override
    def update(self, dt: float) -> None:
        """
        Advance every entity's motion by `dt` seconds — and nothing else.

        Rotation integrates each entity's Z-axis rate into its rotation
        matrix (incrementally, at C speed); position bobs around the rest
        position and scale pulses around the rest scale — both per-entity
        sinusoids, both written as *absolute* state. That is the
        simulation's whole job; working out what changed and getting it to
        the GPU is the store's concern (core/entity/entity_store.py sync(), which
        diffs this state), so there is no dirty bookkeeping here for the
        scene author to get wrong. Entities with zero motion parameters
        reproduce their state bit for bit, and the store leaves them
        alone on its own.

        A zero dt advances nothing and returns early — the state is
        unchanged, so the store's next diff comes back empty and nothing
        is published (the static side of the comparison).
        """
        if dt == 0.0:
            return
        self._time += dt

        # the light ring orbits the grid centre at its base angles + one
        # shared drift; the height never changes (a flat circle, same rule
        # as TestScene's light)
        orbit = math.radians(self._time * SCENE_LIGHT_ORBIT_DEGREES_PER_SECOND)
        for light, base_angle in zip(self.lights, self._light_base_angles, strict=True):
            angle = base_angle + orbit
            light.position = glm.vec3(
                SCENE_LIGHT_RING_RADIUS * math.cos(angle),
                SCENE_LIGHT_RING_RADIUS * math.sin(angle),
                SCENE_LIGHT_HEIGHT,
            )

        # markers follow their lights — the ring moves every frame, and a
        # marker left behind would drift away from what it represents
        for marker, light in zip(self._light_markers, self.lights, strict=True):
            marker.translation = light.position

        # rotation: incremental Z rotation at each entity's rate. A zero
        # rate gives delta 0 → cos 1, sin 0 → the static rows come back
        # unchanged (exactly — no mask or branch needed)
        delta = self._spin_rate * dt
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)
        rotation = self._store.rotation
        new_x = cos_d[:, None] * rotation[:, 0, :] - sin_d[:, None] * rotation[:, 1, :]
        new_y = sin_d[:, None] * rotation[:, 0, :] + cos_d[:, None] * rotation[:, 1, :]
        rotation[:, 0, :] = new_x
        rotation[:, 1, :] = new_y

        # position: bob around the rest position (only Z oscillates; X/Y
        # never leave their rest values)
        bob = np.sin(self._bob_frequency * self._time + self._bob_phase)
        position = self._store.position
        position[:, 2] = self._store.rest_position[:, 2] + self._bob_amplitude * bob

        # scale: pulse around the rest scale (the factor is per entity —
        # [:, None] spreads it over the three axes)
        pulse = np.sin(self._pulse_frequency * self._time + self._pulse_phase)
        self._store.scale[:] = (
            self._store.rest_scale * (1.0 + self._pulse_amplitude * pulse)[:, None]
        )
