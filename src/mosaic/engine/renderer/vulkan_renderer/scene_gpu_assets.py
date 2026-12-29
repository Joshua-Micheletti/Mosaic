"""GPU-side uploads of a scene's meshes and textures, owned by the renderer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import VulkanMesh
from mosaic.engine.renderer.vulkan_renderer.vulkan_texture import VulkanTexture
from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    import vulkan_py as vk

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.renderer.assets.mesh import Mesh
    from mosaic.engine.renderer.assets.scene import Scene
    from mosaic.engine.renderer.assets.texture import Texture

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _MeshEntry:
    """
    One dedup entry: a CPU mesh paired with its GPU upload.

    The strong ``source`` reference is structural, not incidental: while
    this entry exists the ``Mesh`` cannot be garbage-collected, so its
    ``id()`` — the key this registry looks entries up by — cannot be
    recycled for a different object. Unloading an asset later is an
    explicit operation: pop the entry, close ``gpu``, and both references
    die together.
    """

    ordinal: int  # upload position; used to sort the static draw order
    source: Mesh  # strong ref — keeps the id() key sound (see above)
    gpu: VulkanMesh


@dataclass(slots=True)
class _TextureEntry:
    """One dedup entry: a CPU texture paired with its GPU upload (cf. _MeshEntry)."""

    ordinal: int  # upload position; used to sort the static draw order
    source: Texture  # strong ref — keeps the id() key sound (cf. _MeshEntry)
    gpu: VulkanTexture


class SceneGpuAssets(Closable):
    """
    The GPU side of a scene's meshes and textures, uploaded once.

    Two entities referencing the same ``Mesh`` object share one ``VulkanMesh``
    (a single vertex/index buffer pair); the same for ``Texture`` /
    ``VulkanTexture``. Object identity is the dedup key, which works because
    the asset cache guarantees that the same file loaded twice yields the same
    object. Each entry pairs the upload with a strong reference to its CPU
    asset, so the ``id()`` keys are sound by construction: a keyed object
    cannot be collected — and its address cannot be recycled — while its
    entry exists, instead of relying on the caches to keep everything alive.
    Entries are kept in order of first appearance (deterministic).

    Ownership: the *renderer* owns one of these for the whole run, not any
    single pass. The uploads depend only on the device — not on the swapchain —
    so they survive pass recreation (``resize``) instead of being re-uploaded,
    and every pass that draws the scene can share them. A future deferred
    pipeline (G-buffer, lighting, composition passes) pulls from this same set,
    so shared geometry is uploaded exactly once engine-wide.
    """

    _gpu_meshes: dict[int, _MeshEntry]  # id(mesh) -> entry
    _gpu_textures: dict[int, _TextureEntry]  # id(texture) -> entry
    _draw_order: list[int]  # entity indices sorted by (mesh, texture)

    def __init__(self, scene: Scene, device: VulkanDevice, command_pool: vk.VkCommandPool) -> None:
        self._gpu_meshes = {}
        self._gpu_textures = {}

        for entity in scene.entities:
            mesh_id = id(entity.mesh)
            if mesh_id not in self._gpu_meshes:
                self._gpu_meshes[mesh_id] = _MeshEntry(
                    len(self._gpu_meshes),
                    entity.mesh,
                    VulkanMesh(device, command_pool, entity.mesh),
                )

            texture_id = id(entity.texture)
            if texture_id not in self._gpu_textures:
                self._gpu_textures[texture_id] = _TextureEntry(
                    len(self._gpu_textures),
                    entity.texture,
                    VulkanTexture(device, command_pool, entity.texture),
                )

        # static draw order: sort entity indices by (mesh, texture) so
        # adjacent draws reuse the same vertex/index buffers and avoid
        # unnecessary context changes — no per-frame sorting
        self._draw_order = sorted(
            range(len(scene.entities)),
            key=lambda entity_index: (
                self._gpu_meshes[id(scene.entities[entity_index].mesh)].ordinal,
                self._gpu_textures[id(scene.entities[entity_index].texture)].ordinal,
            ),
        )

        logger.info(
            "Scene: %d entities, %d unique meshes, %d unique textures",
            len(scene.entities),
            len(self._gpu_meshes),
            len(self._gpu_textures),
        )

    @property
    def draw_order(self) -> list[int]:
        """Entity indices in the static (mesh, texture) sorted draw order."""
        return self._draw_order

    def mesh_for(self, mesh: Mesh) -> VulkanMesh:
        """The GPU mesh uploaded for this CPU mesh (shared by identity)."""
        return self._gpu_meshes[id(mesh)].gpu

    def texture_for(self, texture: Texture) -> VulkanTexture:
        """The GPU texture uploaded for this CPU texture (shared by identity)."""
        return self._gpu_textures[id(texture)].gpu

    @override
    def close(self) -> None:
        """Release every GPU upload owned by this asset set."""
        for entry in self._gpu_meshes.values():
            entry.gpu.close()
        for entry in self._gpu_textures.values():
            entry.gpu.close()
