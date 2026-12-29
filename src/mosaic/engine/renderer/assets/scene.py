"""API-agnostic scene description: a flat list of drawable entities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

# glm is runtime-imported (not TYPE_CHECKING-only): the entity composes its
# model matrix from the TRS parts below, so the math library is real code
# here, not just annotations. It stays backend-agnostic — pure CPU math,
# no Vulkan types.
from pyglm import glm

if TYPE_CHECKING:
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

    The transform is stored as its TRS parts (`translation`, `rotation`,
    `scale`); `model` is the *derived* world matrix — translation *
    rotation * scale, recomposed whenever any part is assigned. It is
    read-only on purpose: the TRS parts are the single source of truth.

    `model` seeds the initial per-entity UBO fill when the render pass is
    created (see `ScenePass._create_model_ubos`); per-frame updates do not
    go through the entity at all — the simulation writes its own transform
    state and the sync layer (core/transform_sync.py) publishes the changed
    model matrices as a batch blob. A transform hierarchy can be added
    later by folding a parent's model into the parts at update time; the
    render path only consumes `model`, so nothing downstream changes.
    """

    mesh: Mesh
    texture: Texture
    _translation: glm.vec3
    _rotation: glm.mat4
    _scale: glm.vec3
    _model: glm.mat4

    def __init__(
        self,
        mesh: Mesh,
        texture: Texture,
        translation: glm.vec3,
        rotation: glm.mat4 | None = None,
        scale: glm.vec3 | None = None,
    ) -> None:
        # hand-written __init__ (the dataclass can't generate one around the
        # TRS properties below) — the keywords stay the constructor's API;
        # rotation defaults to identity and scale to unit, so a plain
        # translation-only call site reads `SceneEntity(..., translation=p)`
        self.mesh = mesh
        self.texture = texture
        self._translation = translation
        self._rotation = glm.mat4(1.0) if rotation is None else rotation
        self._scale = glm.vec3(1.0) if scale is None else scale
        self._model = self._compose_model()

    def _compose_model(self) -> glm.mat4:
        """
        Model = translation * rotation * scale.

        Column-vector order: a vertex is scaled first, then rotated, then
        translated — the standard TRS composition.
        """
        return (
            glm.translate(glm.mat4(1.0), self._translation)
            * self._rotation
            * glm.scale(glm.mat4(1.0), self._scale)
        )

    @property
    def translation(self) -> glm.vec3:
        """The entity's position in world space."""
        return self._translation

    @translation.setter
    def translation(self, value: glm.vec3) -> None:
        self._translation = value
        self._model = self._compose_model()

    @property
    def rotation(self) -> glm.mat4:
        """The entity's rotation matrix."""
        return self._rotation

    @rotation.setter
    def rotation(self, value: glm.mat4) -> None:
        self._rotation = value
        self._model = self._compose_model()

    @property
    def scale(self) -> glm.vec3:
        """The entity's per-axis scale."""
        return self._scale

    @scale.setter
    def scale(self, value: glm.vec3) -> None:
        self._scale = value
        self._model = self._compose_model()

    @property
    def model(self) -> glm.mat4:
        """The derived world matrix (translation * rotation * scale).

        Read-only: assigning a TRS part recomposes this matrix; the render
        path only ever reads it, to seed the initial UBO fill.
        """
        return self._model


class Scene:
    """
    A flat list of scene entities. No hierarchy, no culling state.

    A plain container by design: adding "components" later (lights,
    triggers, animation state) means fields on `SceneEntity` or sibling
    lists here — the render path ignores what it doesn't draw.
    """

    _entities: list[SceneEntity]
    # transient render channel for the batched model matrices (see
    # core/transform_sync.py): one blob holding every entity's model
    # matrix (column-major, 64 bytes each), published by the sync layer
    # whenever a transform changed and consumed by ScenePass.update.
    # Opaque bytes on purpose — this module stays numpy-free — and None
    # means "nothing changed; the buffers already hold the current
    # matrices".
    _batch_models: bytes | None

    def __init__(self, entities: list[SceneEntity]) -> None:
        self._entities = entities
        self._batch_models = None

    @property
    def entities(self) -> list[SceneEntity]:
        """The scene's entities, in scene order."""
        return self._entities

    def set_batch_models(self, blob: bytes) -> None:
        """
        Publish the batch model matrices for the render path.

        Transient: the blob replaces the entities' model UBO data at the
        next update(). It is the sync layer's output (core/transform_sync.py)
        and the single source of per-frame model matrices; the per-entity
        TRS state only seeds the initial fill.
        """
        self._batch_models = blob

    def take_batch_models(self) -> bytes | None:
        """
        Consume the batch blob, if one was published.

        Clears the channel so a producer that stops publishing (e.g. every
        transform went static) cannot keep the render path copying a stale
        blob forever.
        """
        blob = self._batch_models
        self._batch_models = None
        return blob
