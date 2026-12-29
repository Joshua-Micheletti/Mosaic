"""API-agnostic scene description: a flat list of drawable entities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyglm import glm

    from mosaic.engine.renderer.assets.mesh import Mesh
    from mosaic.engine.renderer.assets.texture import Texture


@dataclass(slots=True, init=False)
class SceneEntity:
    """
    One drawable in the scene: geometry + material + transform.

    `mesh` and `texture` are *shared* references: the identity of the Python
    object is the dedup key — two entities referencing the same `Mesh`
    object must reuse one GPU upload (see `ScenePass`). The asset cache
    (`assets/cache.py`) guarantees that the same file loaded twice yields
    the same object, which is what makes that work.

    `model` is the *final* world matrix. Assigning to it marks the entity
    dirty (`model_dirty`), so the render path rewrites only that entity's
    model UBO instead of every entity's every frame (see `ScenePass.update`)
    — the flag is push-based on purpose: comparing 10k matrices per frame
    would cost more than the UBO packing it avoids. A transform hierarchy
    can be added later by giving entities a parent and composing the final
    matrix at update time; the render path only consumes `model`, so nothing
    downstream changes.
    """

    mesh: Mesh
    texture: Texture
    _model: glm.mat4
    _model_dirty: bool

    def __init__(self, mesh: Mesh, texture: Texture, model: glm.mat4) -> None:
        # hand-written __init__ (the dataclass can't generate one around the
        # `model` property below) — `model=` stays the constructor keyword
        self.mesh = mesh
        self.texture = texture
        self._model = model
        # start dirty: this entity's model UBO has never been written yet
        self._model_dirty = True

    @property
    def model(self) -> glm.mat4:
        """The final world matrix."""
        return self._model

    @model.setter
    def model(self, value: glm.mat4) -> None:
        self._model = value
        # any assignment marks the entity for a UBO rewrite — animation code
        # just assigns and forgets about the dirty bookkeeping
        self._model_dirty = True

    @property
    def model_dirty(self) -> bool:
        """True when `model` was assigned since the last UBO rewrite."""
        return self._model_dirty

    @model_dirty.setter
    def model_dirty(self, value: bool) -> None:
        # the render path clears the flag after rewriting the UBO
        self._model_dirty = value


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
