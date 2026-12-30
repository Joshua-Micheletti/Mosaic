"""TestScene — a usability sandbox for the authoring API (scratch, not the demo)."""

from typing import TYPE_CHECKING, override

import numpy as np
from pyglm import glm

from mosaic.engine.core.light import Light
from mosaic.engine.core.scene.scene import Scene
from mosaic.engine.renderer.assets.mesh import cube_mesh
from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry


class TestScene(Scene):
    """
    One named room, spun around Z by the clock.

    Lit by a point light orbiting the origin around Z, whose position is
    marked by an emissive cube.
    """

    # the light's orbit around the origin: radius in world units and
    # angular speed in degrees/second (the orbit keeps the light's height)
    _LIGHT_ORBIT_RADIUS = 5.0
    _LIGHT_ORBIT_DEGREES_PER_SECOND = 15.0

    def __init__(self, store: EntityStore, assets: AssetRegistry) -> None:
        # the Scene base keeps self._store / self._assets for us; the sky
        # cubemap is declared by name and registered below (the renderer
        # resolves the name through the registry)
        super().__init__(store, assets, sky_cubemap_name="sky")

        # the placeholder skybox: six procedural gradient faces (+X, -X, +Y,
        # -Y, +Z, -Z — the order register_cubemap expects) drawn by the sky
        # pass behind the world
        sky_dir = important_directories["textures"] / "skybox"
        assets.register_cubemap(
            "sky",
            [sky_dir / f"{face}.png" for face in ("px", "nx", "py", "ny", "pz", "nz")],
        )

        assets.register_model("room", important_directories["models"] / "viking_room.obj")
        assets.register_texture("viking", important_directories["textures"] / "viking_room.png")
        # the material binds the albedo texture to shader parameters; for
        # now albedo is required (no untextured fallback until PBR)
        assets.register_material("viking_room", "viking")
        store.place(
            "room",
            "viking_room",
            np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
            name="room",
        )
        # room = store.by_name("room")
        # room.scale = glm.vec3(0.01, 0.01, 0.01)

        # one warm point light: the shader's falloff is 1/(d²+1), so a
        # modest intensity suffices; cutoff is generous — the room fits
        # well inside. update() drives the position around the orbit, so
        # only the height (z) here is taken from this initial position.
        self.add_light(
            Light(
                position=glm.vec3(10.0, 0.0, 2.0),
                color=glm.vec3(1.0, 0.95, 0.85),
                intensity=30.0,
                cutoff=20.0,
            )
        )

        # debug markers: a small cube sitting exactly at each light's
        # position, so the light source is visible in the scene. The
        # marker material zeroes its base color, so the cube's albedo is
        # 0 * texture = 0 — it ignores lighting entirely and shows pure
        # emissive, reading as the light itself rather than an object
        # lit by it. update() keeps them glued to their lights.
        # ONE cube mesh shared by every marker: mesh data is uploaded to
        # the GPU per registered mesh, and all markers are the same cube —
        # only the material differs per light (emissive must match that
        # light's color).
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
                name=marker_name,
            )
            marker = store.by_name(marker_name)
            marker.scale = glm.vec3(0.1)
            self._light_markers.append(marker)

        self._time = 0.0

    @override
    def update(self, dt: float) -> None:
        """Spin the room around Z — the whole simulation, by name."""
        if dt == 0.0:
            return
        self._time += dt

        room = self._store.by_name("room")

        angle = -glm.radians(self._time * 5)
        axis = glm.vec3(0.0, 0.0, 1.0)
        room.rotation = glm.rotate(glm.mat4(1.0), angle, axis)

        # the light orbits the origin around Z at its current height; the
        # markers follow via the loop below
        orbit = glm.radians(self._time * self._LIGHT_ORBIT_DEGREES_PER_SECOND)
        for light in self.lights:
            light.position = glm.vec3(
                self._LIGHT_ORBIT_RADIUS * glm.cos(orbit),
                self._LIGHT_ORBIT_RADIUS * glm.sin(orbit),
                light.position.z,  # height is kept — the orbit is a flat circle
            )

        # markers follow their lights — lights may start animating, and
        # the marker would otherwise drift away from what it represents
        for marker, light in zip(self._light_markers, self.lights, strict=True):
            marker.translation = light.position
