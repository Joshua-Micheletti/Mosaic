"""GPU-side uploads of the store's meshes and textures, owned by the renderer."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

import numpy as np

from mosaic.engine.renderer.vulkan_renderer.vulkan_cubemap import VulkanCubemap
from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import VulkanMesh
from mosaic.engine.renderer.vulkan_renderer.vulkan_texture import VulkanTexture
from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    import vulkan_py as vk

    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice

logger = logging.getLogger(__name__)


class SceneGpuAssets(Closable):
    """
    The GPU side of the scene's resources, uploaded once per registry ID.

    Resources are keyed by their interned registry ID — the small int the
    store's mesh_ids column carries, and the albedo IDs the materials'
    reference — not by Python object identity. An ID can never point at a
    different resource, so the id() recycling hazard that identity-keyed
    tables carried simply does not exist here; the registry owns the CPU
    assets for the whole run (see scene-ownership.md / REVIEW item 5).
    Each *referenced* resource is uploaded exactly once, however many
    entities draw it: np.unique over the ID column is the dedup — C-speed,
    no Python loop, no bookkeeping.

    Ownership: the *renderer* owns one of these for the whole run, not any
    single pass. The uploads depend only on the device — not on the swapchain —
    so they survive pass recreation (``resize``) instead of being re-uploaded,
    and every pass that draws the scene can share them. A future deferred
    pipeline (G-buffer, lighting, composition passes) pulls from this same set,
    so shared geometry is uploaded exactly once engine-wide.
    """

    _mesh_uploads: dict[int, VulkanMesh]  # mesh ID -> upload
    _texture_uploads: dict[int, VulkanTexture]  # albedo texture ID -> upload
    # cubemap ID -> upload: cubemaps are scene content the *pass* set needs
    # (the sky), not entity resources, so they are not referenced through
    # the store — every registered cubemap is uploaded, keyed by its
    # registry ID like everything else
    _cubemap_uploads: dict[int, VulkanCubemap]
    _draw_order: list[int]  # entity indices sorted by (mesh ID, albedo texture ID)
    # aligned with _draw_order: the record path is a plain list walk of
    # these two lists — no per-draw array indexing or hashing
    _draw_meshes: list[VulkanMesh]
    _albedo_ids: np.ndarray  # albedo texture ID per entity (store order)

    def __init__(
        self,
        store: EntityStore,
        registry: AssetRegistry,
        device: VulkanDevice,
        command_pool: vk.VkCommandPool,
    ) -> None:
        mesh_ids = store.mesh_ids

        # one albedo texture ID per entity, resolved through its material:
        # the store's column is now material IDs (surface properties live
        # on the Material), but the GPU still uploads and binds textures —
        # materials are build-time constants, so this one-time mapping is
        # as cheap as reading the column it replaces
        albedo_ids = np.fromiter(
            (
                registry.material_at(int(material_id)).albedo_id
                for material_id in store.material_ids
            ),
            dtype=np.int32,
        )

        # upload each referenced resource exactly once, keyed by ID
        self._mesh_uploads = {
            int(mesh_id): VulkanMesh(device, command_pool, registry.mesh_at(int(mesh_id)))
            for mesh_id in np.unique(mesh_ids)
        }
        self._texture_uploads = {
            int(albedo_id): VulkanTexture(device, command_pool, registry.texture_at(int(albedo_id)))
            for albedo_id in np.unique(albedo_ids)
        }
        # every registered cubemap is uploaded (cubemaps() is already in ID
        # order, so enumerate is the ID) — unlike meshes/textures there is
        # no reference set to dedup against: the registry *is* the list
        self._cubemap_uploads = {
            cubemap_id: VulkanCubemap(device, command_pool, cubemap)
            for cubemap_id, cubemap in enumerate(registry.cubemaps())
        }

        # static draw order: sort entity indices by (mesh ID, albedo texture
        # ID) so adjacent draws reuse the same vertex/index buffers and avoid
        # unnecessary context changes — no per-frame sorting. np.lexsort
        # takes its keys least-significant-first, so the texture is secondary
        order = np.lexsort((albedo_ids, mesh_ids))
        self._draw_order = [int(entity_index) for entity_index in order]
        self._draw_meshes = [
            self._mesh_uploads[int(mesh_ids[entity_index])] for entity_index in order
        ]

        # kept for the pass: resolving a material to its albedo ID is pure
        # lookup work, so the pass reads this instead of repeating it for
        # its descriptor writes (see the albedo_ids property)
        self._albedo_ids = albedo_ids

        logger.info(
            "Scene: %d entities, %d unique meshes, %d unique textures",
            store.entity_count,
            len(self._mesh_uploads),
            len(self._texture_uploads),
        )

    @property
    def draw_order(self) -> list[int]:
        """Entity indices in the static (mesh, texture) sorted draw order."""
        return self._draw_order

    @property
    def draw_meshes(self) -> list[VulkanMesh]:
        """The GPU mesh of each draw, aligned with `draw_order`."""
        return self._draw_meshes

    @property
    def albedo_ids(self) -> np.ndarray:
        """
        Albedo texture ID per entity, in store order.

        The store's column holds material IDs; the GPU uploads and binds
        textures keyed by albedo ID. This mapping is a one-time resolution
        (materials are build-time constants) — the pass reads it here
        instead of resolving the same column again for its descriptors.
        """
        return self._albedo_ids

    def texture_for(self, texture_id: int) -> VulkanTexture:
        """The GPU texture uploaded for this registry texture ID (descriptor sets)."""
        return self._texture_uploads[texture_id]

    def cubemap_for(self, cubemap_id: int) -> VulkanCubemap:
        """The GPU cubemap uploaded for this registry cubemap ID (the sky pass)."""
        return self._cubemap_uploads[cubemap_id]

    @override
    def close(self) -> None:
        """Release every GPU upload owned by this asset set."""
        for gpu_mesh in self._mesh_uploads.values():
            gpu_mesh.close()
        for gpu_texture in self._texture_uploads.values():
            gpu_texture.close()
        for gpu_cubemap in self._cubemap_uploads.values():
            gpu_cubemap.close()
