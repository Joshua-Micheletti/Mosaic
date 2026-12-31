"""GPU-side uploads of the store's meshes and textures, owned by the renderer."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, override

import numpy as np

from mosaic.engine.renderer.assets.texture import Texture, TexturePurpose
from mosaic.engine.renderer.vulkan_renderer.vulkan_cubemap import VulkanCubemap
from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import VulkanMesh
from mosaic.engine.renderer.vulkan_renderer.vulkan_texture import VulkanTexture
from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    import vulkan_py as vk

    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.renderer.assets.material import Material

logger = logging.getLogger(__name__)

# which Material field carries each purpose's texture ID — the purpose-keyed
# upload table and the per-entity ID columns both read through this
_MATERIAL_SLOT_BY_PURPOSE: dict[TexturePurpose, str] = {
    TexturePurpose.ALBEDO: "albedo_id",
    TexturePurpose.NORMAL: "normal_map_id",
    TexturePurpose.ORM: "orm_map_id",
    TexturePurpose.EMISSIVE: "emissive_map_id",
}

# an unbound optional map slot in the per-entity columns. Albedo is
# required so its column never holds this; the sentinel exists so the
# descriptor path (and any future caller) can tell "no map" from a valid
# ID without a second table.
_UNBOUND = -1


def _unbound_if_none(texture_id: int | None) -> int:
    """An optional Material slot as a column value: None becomes _UNBOUND."""
    return _UNBOUND if texture_id is None else texture_id


# neutral 1x1 placeholders for the optional map slots (PBR_PLAN.md §3):
# every entity set binds *all* descriptor bindings, so an absent map points
# at one of these instead of leaving a descriptor unbound. The shader only
# samples a placeholder behind a false flags branch, so the exact values
# never matter in practice — they are the neutral choices:
#   * normal  (0.5, 0.5, 1.0) as 8-bit — a flat tangent-space normal;
#   * ORM     white — all factors pass through (R=AO 1, G=rough 1, B=metal 1);
#   * emissive black — contributes no light.
# ALBEDO has no placeholder: it is a required map (an absent one is a
# registry-level error, never a fallback).
_PLACEHOLDER_COLOR_BY_PURPOSE: dict[TexturePurpose, tuple[int, int, int, int]] = {
    TexturePurpose.NORMAL: (128, 128, 255, 255),
    TexturePurpose.ORM: (255, 255, 255, 255),
    TexturePurpose.EMISSIVE: (0, 0, 0, 255),
}


class SceneGpuAssets(Closable):
    """
    The GPU side of the scene's resources, uploaded once per registry ID.

    Resources are keyed by their interned registry ID — the small int the
    store's mesh_ids column carries — with texture uploads keyed by the
    additional purpose a material declares for them (§3), not by Python
    object identity. An ID can never point at a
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
    # (texture ID, purpose) -> upload: the same file may legitimately serve
    # as albedo in one material and normal map in another, so uploads are
    # keyed by the pair, never by the ID alone
    _texture_uploads: dict[tuple[int, TexturePurpose], VulkanTexture]
    # purpose -> engine-wide neutral placeholder, uploaded once for the whole
    # run and shared by every entity set whose material lacks that map
    # (only the optional slots; albedo is required)
    _placeholder_uploads: dict[TexturePurpose, VulkanTexture]
    # cubemap ID -> upload: cubemaps are scene content the *pass* set needs
    # (the sky), not entity resources, so they are not referenced through
    # the store — every registered cubemap is uploaded, keyed by its
    # registry ID like everything else
    _cubemap_uploads: dict[int, VulkanCubemap]
    _draw_order: list[int]  # entity indices sorted by (mesh ID, albedo texture ID)
    # aligned with _draw_order: the record path is a plain list walk of
    # these two lists — no per-draw array indexing or hashing
    _draw_meshes: list[VulkanMesh]
    # per-purpose texture ID per entity (store order); an unbound optional
    # map slot holds _UNBOUND (-1)
    _map_ids: dict[TexturePurpose, np.ndarray]

    def __init__(
        self,
        store: EntityStore,
        registry: AssetRegistry,
        device: VulkanDevice,
        command_pool: vk.VkCommandPool,
    ) -> None:
        mesh_ids = store.mesh_ids
        material_ids = store.material_ids

        # materials are build-time constants and a scene has few of them,
        # so resolving every unique material once up front feeds all four
        # per-entity ID columns without repeating the registry lookup per
        # entity per purpose
        materials_by_id: dict[int, Material] = {
            int(material_id): registry.material_at(int(material_id))
            for material_id in np.unique(material_ids)
        }

        # one texture ID column per purpose, in store order: the same
        # resolution the albedo column used to do alone, now for every map
        # slot a Material declares. An unbound optional slot (None on the
        # Material) lands in the column as _UNBOUND — numpy cannot store
        # None in an int32 array
        self._map_ids = {
            purpose: np.fromiter(
                (
                    _unbound_if_none(
                        getattr(
                            materials_by_id[int(material_id)], _MATERIAL_SLOT_BY_PURPOSE[purpose]
                        )
                    )
                    for material_id in material_ids
                ),
                dtype=np.int32,
            )
            for purpose in TexturePurpose
        }
        albedo_ids = self._map_ids[TexturePurpose.ALBEDO]

        # upload each referenced mesh exactly once, keyed by its ID
        self._mesh_uploads = {
            int(mesh_id): VulkanMesh(device, command_pool, registry.mesh_at(int(mesh_id)))
            for mesh_id in np.unique(mesh_ids)
        }

        # upload each referenced resource exactly once, keyed by ID —
        # only the (ID, purpose) pairs the scene's materials actually
        # reference; the same file under two purposes uploads twice
        # (correctly, with each purpose's format)
        self._texture_uploads = {
            (int(texture_id), purpose): VulkanTexture(
                device,
                command_pool,
                registry.texture_at(int(texture_id)),
                purpose,
            )
            for purpose in TexturePurpose
            for texture_id in np.unique(self._map_ids[purpose])
            if int(texture_id) >= 0
        }
        # engine-wide neutral placeholders (one per optional purpose): a
        # 1x1 synthetic texture per slot, uploaded once and shared by every
        # entity descriptor set whose material lacks that map
        self._placeholder_uploads = {
            purpose: VulkanTexture(
                device,
                command_pool,
                Texture.from_solid_color(color),
                purpose,
            )
            for purpose, color in _PLACEHOLDER_COLOR_BY_PURPOSE.items()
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

        # kept for the pass: resolving a material to its texture IDs is pure
        # lookup work, so the pass reads the columns instead of repeating it
        # for its descriptor writes (see the map_ids method)

        logger.info(
            "Scene: %d entities, %d unique meshes, %d texture uploads",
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

    def map_ids(self, purpose: TexturePurpose) -> np.ndarray:
        """
        Texture ID per entity for one purpose, in store order.

        The store's column holds material IDs; the GPU uploads and binds
        textures keyed by `(texture ID, purpose)`. This mapping is a
        one-time resolution (materials are build-time constants) — the pass
        reads the columns here instead of resolving them again for its
        descriptor writes. An unbound optional map slot holds -1.
        """
        return self._map_ids[purpose]

    def texture_for(self, texture_id: int, purpose: TexturePurpose) -> VulkanTexture:
        """
        The GPU texture for this (registry ID, purpose) pair (descriptor sets).

        An unbound optional slot (``_UNBOUND``) resolves to the purpose's
        engine-wide neutral placeholder, so every descriptor write has a
        valid image to point at. ALBEDO has no placeholder — a -1 albedo ID
        raises KeyError here, which is the failure mode we want for a
        required map.
        """
        if texture_id < 0:
            return self._placeholder_uploads[purpose]
        return self._texture_uploads[(texture_id, purpose)]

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
        for gpu_texture in self._placeholder_uploads.values():
            gpu_texture.close()
        for gpu_cubemap in self._cubemap_uploads.values():
            gpu_cubemap.close()
