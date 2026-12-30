"""
Scene — the contract every scene implements (see scene-ownership.md).

A scene describes two things and nothing else:

* the *starting situation* — in its constructor, under the registry's
  readable resource IDs, one ``EntityStore.place`` call puts the entities
  in the world;
* the *per-frame motion* — ``update(dt)`` writes each entity's new
  transform state (absolute values, oscillating around the store's rest
  anchors) and stops there.

Everything downstream — which entities changed, how their model matrices
get composed, what the GPU sees — is the entity store's job: it owns all
entity data and diffs the state the scene wrote against what the GPU last
saw. A scene never marks anything dirty and never talks to the GPU.

This ABC is a pure interface — not the old data-owning ``Scene`` class
the ownership rework deleted. It fixes the constructor contract (a store
and the asset registry) and the per-frame ``update(dt)`` the Engine calls
once per frame; everything else (motion parameters, scene files, future
scripting) stays the scene's private business.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.core.light import Light


class Scene(ABC):
    """
    Base class of every scene: the constructor contract plus update(dt).

    Subclasses receive the store as ``self._store`` — the single owner of
    entity data (state arrays, resource IDs, packed matrices) — and keep
    everything simulation-specific (motion parameters, timers) private to
    themselves. ``assets`` is the registry they register their files under
    before placing anything; it is kept for scenes that need it later.

    Lights are scene data too: the scene declares them once via
    ``add_light`` (and may move them from ``update``); the renderer copies
    the list into the lights UBO every frame.

    A scene may also declare a *sky*: the registry name of a cubemap the
    renderer draws behind the world (see SkyPass). The name — never the
    Cubemap itself — crosses into the renderer, which resolves it through
    the registry; a scene with no sky passes None (the default).
    """

    _store: EntityStore
    _assets: AssetRegistry
    _lights: list[Light]
    _sky_cubemap_name: str | None

    def __init__(
        self, store: EntityStore, assets: AssetRegistry, sky_cubemap_name: str | None = None
    ) -> None:
        self._store = store
        self._assets = assets
        self._lights = []
        self._sky_cubemap_name = sky_cubemap_name

    @property
    def lights(self) -> list[Light]:
        """The scene's declared lights — the renderer borrows this list."""
        return self._lights

    @property
    def sky_cubemap_name(self) -> str | None:
        """The registry name of the scene's sky cubemap, or None for no sky."""
        return self._sky_cubemap_name

    def add_light(self, light: Light) -> None:
        """Declare a light source for the scene (appended, never copied)."""
        self._lights.append(light)

    @abstractmethod
    def update(self, dt: float) -> None:
        """
        Advance the scene's simulation by ``dt`` seconds — writes state, nothing else.

        The contract implementations follow:

        * write *absolute* transform state through the store's arrays (or
          through EntityHandles) — never deltas against hidden memory and
          never dirty flags;
        * a zero ``dt`` may return early: unchanged state means the
          store's next diff comes back empty and nothing is published;
        * touch neither the GPU nor the registry — the store's ``sync()``
          (called by the engine right after ``update``) picks up whatever
          changed, from any source.
        """
