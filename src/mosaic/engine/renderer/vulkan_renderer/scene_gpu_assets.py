"""GPU-side uploads of a scene's meshes and textures, owned by the renderer."""

from __future__ import annotations

import logging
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


class SceneGpuAssets(Closable):
    """
    The GPU side of a scene's meshes and textures, uploaded once.

    Two entities referencing the same ``Mesh`` object share one ``VulkanMesh``
    (a single vertex/index buffer pair); the same for ``Texture`` /
    ``VulkanTexture``. Object identity is the dedup key, which works because
    the asset cache guarantees that the same file loaded twice yields the same
    object. The lists are in order of first appearance (deterministic).

    Ownership: the *renderer* owns one of these for the whole run, not any
    single pass. The uploads depend only on the device — not on the swapchain —
    so they survive pass recreation (``resize``) instead of being re-uploaded,
    and every pass that draws the scene can share them. A future deferred
    pipeline (G-buffer, lighting, composition passes) pulls from this same set,
    so shared geometry is uploaded exactly once engine-wide.
    """

    _gpu_meshes: list[VulkanMesh]
    _gpu_textures: list[VulkanTexture]
    _gpu_mesh_index: dict[int, int]  # id(mesh) -> index into _gpu_meshes
    _gpu_texture_index: dict[int, int]  # id(texture) -> index into _gpu_textures
    _draw_order: list[int]  # entity indices sorted by (mesh, texture)

    def __init__(self, scene: Scene, device: VulkanDevice, command_pool: vk.VkCommandPool) -> None:
        self._gpu_meshes = []
        self._gpu_textures = []
        self._gpu_mesh_index = {}
        self._gpu_texture_index = {}

        for entity in scene.entities:
            mesh_index = self._gpu_mesh_index.get(id(entity.mesh))
            if mesh_index is None:
                mesh_index = len(self._gpu_meshes)
                self._gpu_mesh_index[id(entity.mesh)] = mesh_index
                self._gpu_meshes.append(VulkanMesh(device, command_pool, entity.mesh))

            texture_index = self._gpu_texture_index.get(id(entity.texture))
            if texture_index is None:
                texture_index = len(self._gpu_textures)
                self._gpu_texture_index[id(entity.texture)] = texture_index
                self._gpu_textures.append(VulkanTexture(device, command_pool, entity.texture))

        # static draw order: sort entity indices by (mesh, texture) so
        # adjacent draws reuse the same vertex/index buffers and avoid
        # unnecessary context changes — no per-frame sorting
        self._draw_order = sorted(
            range(len(scene.entities)),
            key=lambda entity_index: (
                self._gpu_mesh_index[id(scene.entities[entity_index].mesh)],
                self._gpu_texture_index[id(scene.entities[entity_index].texture)],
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
        return self._gpu_meshes[self._gpu_mesh_index[id(mesh)]]

    def texture_for(self, texture: Texture) -> VulkanTexture:
        """The GPU texture uploaded for this CPU texture (shared by identity)."""
        return self._gpu_textures[self._gpu_texture_index[id(texture)]]

    @override
    def close(self) -> None:
        """Release every GPU upload owned by this asset set."""
        for gpu_mesh in self._gpu_meshes:
            gpu_mesh.close()
        for gpu_texture in self._gpu_textures:
            gpu_texture.close()
