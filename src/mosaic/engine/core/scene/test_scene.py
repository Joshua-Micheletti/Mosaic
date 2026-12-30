"""TestScene — a usability sandbox for the authoring API (scratch, not the demo)."""

from typing import TYPE_CHECKING, override

import numpy as np
from pyglm import glm

from mosaic.engine.core.scene.scene import Scene
from mosaic.engine.utils.path_utils import important_directories

if TYPE_CHECKING:
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry


class TestScene(Scene):
    """One named room, spun around Z by the clock."""

    def __init__(self, store: EntityStore, assets: AssetRegistry) -> None:
        # the Scene base keeps self._store / self._assets for us
        super().__init__(store, assets)

        assets.register_model("room", important_directories["models"] / "blade.obj")
        assets.register_texture("viking", important_directories["textures"] / "viking_room.png")
        store.place("room", "viking", np.array([[0.0, 0.0, 0.0]], dtype=np.float32), name="room")
        room = store.by_name("room")
        room.scale = glm.vec3(0.01, 0.01, 0.01)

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
