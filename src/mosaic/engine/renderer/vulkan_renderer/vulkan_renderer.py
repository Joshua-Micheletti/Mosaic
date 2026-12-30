"""Vulkan rendering implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.platform.backend.vulkan.vulkan_backend import DrawFrameStatus
from mosaic.engine.renderer.render_driver import RenderDriver
from mosaic.engine.renderer.vulkan_renderer.scene_gpu_assets import SceneGpuAssets
from mosaic.engine.renderer.vulkan_renderer.scene_pass import ScenePass
from mosaic.engine.renderer.vulkan_renderer.vulkan_command_pool import VulkanCommandPool
from mosaic.engine.utils.vulkan.debug import check

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mosaic.engine.core.camera.camera import Camera
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.core.light import Light
    from mosaic.engine.platform.backend.vulkan.vulkan_backend import VulkanBackend
    from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage


class VulkanRenderer(RenderDriver):
    """Record configured render stages and ask the backend to present each frame."""

    def __init__(
        self,
        backend: VulkanBackend,
        store: EntityStore,
        registry: AssetRegistry,
        camera: Camera,
        lights: Sequence[Light],
    ) -> None:
        self._backend = backend
        self._command_pool = VulkanCommandPool(
            backend.device, len(backend.swapchain.swapchain_images)
        )
        # the entity store, the resource table and the camera are borrowed
        # from the composition layer (Engine), not built here: they are
        # API-agnostic data (no backend types) and must survive pass
        # recreation (see scene-ownership.md)
        self._store = store
        self._registry = registry
        # the camera is borrowed from the Engine the same way: backend-agnostic
        # state (orientation + view/projection matrices) that the passes read
        # each frame in update() — no shader changes, the UBO already carries
        # view/proj per draw
        self._camera = camera
        # the scene's lights are borrowed the same way; the passes repack
        # them into their per-image lights UBOs each frame
        self._lights = lights
        # the GPU uploads of the referenced meshes/textures are owned here,
        # not by the passes: they depend only on the device, so they survive
        # pass recreation (resize) instead of being re-uploaded, and every
        # pass drawing the scene shares them (see SceneGpuAssets)
        self._gpu_assets = SceneGpuAssets(
            store, registry, backend.device, self._command_pool.command_pool
        )
        self._passes: list[RenderStage] = [
            ScenePass(
                backend.device,
                backend.swapchain,
                self._store,
                self._registry,
                self._gpu_assets,
                camera,
                self._lights,
            )
        ]
        self._record_command_buffers()

    @override
    def run(self) -> None:
        """Render and present one frame."""
        result = self._backend.draw_frame(
            self._command_pool.command_buffers, self._update_render_stages
        )

        if result == DrawFrameStatus.RECREATE_SWAPCHAIN:
            self.resize()

    @override
    def close(self) -> None:
        """Release renderer resources while the Vulkan device is alive."""
        self._backend.wait_idle()
        # reverse creation order: passes first (they record against the GPU
        # assets), then the GPU asset uploads, then the command pool. The
        # store and the registry are borrowed, not owned here — their owner
        # (Engine) releases them.
        for render_stage in reversed(self._passes):
            render_stage.close()
        self._gpu_assets.close()
        self._command_pool.close()

    @override
    def resize(self, width: int = 0, height: int = 0) -> None:
        """
        Rebuild everything that depends on the swapchain after a resize.

        Tears the old command pool and passes down, recreates the swapchain
        with the new extent, then builds a fresh pool and pass set and
        re-records the command buffers. The GPU asset uploads are *not*
        rebuilt: they depend only on the device, not the swapchain, so they
        survive the resize untouched and the new passes draw against them.
        """
        self._backend.wait_for_framebuffer()
        self._backend.wait_idle()
        self._command_pool.close()

        for render_stage in reversed(self._passes):
            render_stage.close()

        self._backend.recreate_swapchain()
        self._command_pool = VulkanCommandPool(
            self._backend.device, len(self._backend.swapchain.swapchain_images)
        )
        # the same store and GPU assets are reused: the new passes draw
        # against the existing uploads, no re-upload
        self._passes = [
            ScenePass(
                self._backend.device,
                self._backend.swapchain,
                self._store,
                self._registry,
                self._gpu_assets,
                self._camera,
                self._lights,
            )
        ]

        self._record_command_buffers()

    def _record_command_buffers(self) -> None:
        for image_index, command_buffer in enumerate(self._command_pool.command_buffers):
            check(
                self._backend.device.device.vkBeginCommandBuffer(
                    command_buffer, vk.VkCommandBufferBeginInfo()
                ),
                "vkBeginCommandBuffer",
            )

            for render_stage in self._passes:
                render_stage.record(command_buffer, image_index)

            check(
                self._backend.device.device.vkEndCommandBuffer(command_buffer),
                "vkEndCommandBuffer",
            )

    def _update_render_stages(self, image_index: int) -> None:
        for render_pass in self._passes:
            render_pass.update(image_index)
