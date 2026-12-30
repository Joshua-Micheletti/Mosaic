"""TestScene — a usability sandbox for the authoring API (scratch, not the demo)."""

from typing import TYPE_CHECKING, override

import numpy as np
from pyglm import glm

from mosaic.engine.core.light import Light
from mosaic.engine.core.scene.scene import Scene
from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry


class TestScene(Scene):
    """One named room, spun around Z by the clock, lit by one point light."""

    def __init__(self, store: EntityStore, assets: AssetRegistry) -> None:
        # the Scene base keeps self._store / self._assets for us
        super().__init__(store, assets)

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

        # one warm point light above and to the camera side of the room:
        # the shader's falloff is 1/(d²+1), so a modest intensity suffices
        # a few units away. Cutoff is generous — the room fits well inside.
        self.add_light(
            Light(
                position=glm.vec3(3.0, 2.0, 2.0),
                color=glm.vec3(1.0, 0.95, 0.85),
                intensity=30.0,
                cutoff=20.0,
            )
        )

        self._time = 0.0

    @override
    def update(self, dt: float) -> None:
        """Spin the room around Z — the whole simulation, by name."""
        if dt == 0.0:
            return
        self._time += dt

        room = self._store.by_name("room")

        angle = glm.radians(self._time * 5)
        axis = glm.vec3(0.0, 0.0, 1.0)
        room.rotation = glm.rotate(glm.mat4(1.0), angle, axis)
