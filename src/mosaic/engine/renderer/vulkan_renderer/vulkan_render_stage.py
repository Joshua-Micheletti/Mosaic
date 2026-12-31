"""Vulkan rendering stage."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    import vulkan_py as vk

    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain
    from mosaic.engine.renderer.vulkan_renderer.render_targets import RenderTargets


class RenderStage(Closable):
    """A Vulkan render stage that records work into a command buffer."""

    @abstractmethod
    def record(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        """
        Record the render stage.

        Args:
            command_buffer (vk.VkCommandBuffer): Command buffer to record into.
            image_index (int): Index of the image to render to.

        """

    @abstractmethod
    def update(self, image_index: int) -> None:
        """
        Update the render stage for the image that was just acquired.

        Args:
            image_index (int): Index of the swapchain image being rendered to.

        """

    @abstractmethod
    def retarget(self, swapchain: VulkanSwapchain, targets: RenderTargets) -> None:
        """
        Re-point the stage's borrowed swapchain and render targets.

        The renderer calls this when it recreates the swapchain on a window
        resize. The stage keeps every extent-independent resource (pipeline,
        descriptor state, UBOs) and refreshes only what it derived from the
        old extent. Valid only while the swapchain's image count is
        unchanged — stages size their per-image state by it; the renderer
        rebuilds the passes wholesale when it changes.

        Args:
            swapchain (VulkanSwapchain): The new swapchain to record against.
            targets (RenderTargets): The new render targets to record into.

        """
