"""API-agnostic scene description: a flat list of drawable entities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm

    from mosaic.engine.renderer.assets.mesh import Mesh
    from mosaic.engine.renderer.assets.texture import Texture


@dataclass(slots=True)
class SceneEntity:
    """
    One drawable in the scene: geometry + material + transform.

    `mesh` and `texture` are *shared* references: the identity of the Python
    object is the dedup key — two entities referencing the same `Mesh`
    object must reuse one GPU upload (see `ScenePass`). The asset cache
    (`assets/cache.py`) guarantees that the same file loaded twice yields
    the same object, which is what makes that work.

    `model` is the *final* world matrix. A transform hierarchy can be added
    later by giving entities a parent and composing the final matrix at
    update time; the render path only consumes `model`, so nothing
    downstream changes.
    """

    mesh: Mesh
    texture: Texture
    model: glm.mat4


class Scene:
    """
    A flat list of scene entities. No hierarchy, no culling state.

    A plain container by design: adding "components" later (lights,
    triggers, animation state) means fields on `SceneEntity` or sibling
    lists here — the render path ignores what it doesn't draw.
    """

    _entities: list[SceneEntity]

    def __init__(self, entities: list[SceneEntity]) -> None:
        self._entities = entities

    @property
    def entities(self) -> list[SceneEntity]:
        """The scene's entities, in scene order."""
        return self._entities
