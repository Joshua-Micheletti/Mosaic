"""
Vulkan pass that finishes the frame: resolve (if MSAA) and hand over for present.

The scene pass used to end with the swapchain image transition and, above
1x, the whole resolve — recorded inline after its rendering instance. The
sky pass broke that shape: it draws *after* the scene in the same command
buffer, so the "hand the image to the presentation engine" step could no
longer live inside the scene pass. This pass is the frame tail, recorded as
a sibling stage after ScenePass and SkyPass:

* 1x: the swapchain image is already the color attachment — a single
  COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR transition finishes it;
* MSAA: the MSAA target becomes TRANSFER_SRC, the swapchain image
  TRANSFER_DST, vkCmdResolveImage averages the samples, and the resolved
  image goes PRESENT_SRC.

Command-buffer order is execution order, so the existing submit/semaphore
flow still covers everything — no extra synchronization is needed. The pass
owns nothing: it borrows the device, the swapchain and the render targets,
so it has no per-frame state and no per-swapchain state to keep.
"""

from __future__ import annotations

from ctypes import pointer
from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain
    from mosaic.engine.renderer.vulkan_renderer.render_targets import RenderTargets


class PresentTargets(RenderStage):
    """Record the resolve (when MSAA) and the presentation transition."""

    _device: VulkanDevice
    _swapchain: VulkanSwapchain
    _targets: RenderTargets

    def __init__(
        self,
        device: VulkanDevice,
        swapchain: VulkanSwapchain,
        targets: RenderTargets,
    ) -> None:
        # everything here is borrowed: the renderer creates the targets
        # before the passes and closes the passes before the targets
        self._device = device
        self._swapchain = swapchain
        self._targets = targets

    @override
    def record(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        if self._targets.multisampled:
            self._record_resolve(command_buffer, image_index)
            return

        # 1x path: the swapchain image was the scene's color attachment —
        # hand the finished image over to the presentation engine
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=self._swapchain.swapchain_images[image_index],
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            ),
        )

    @override
    def update(self, image_index: int) -> None:
        # nothing to update: this pass only reads the attachments the other
        # passes filled (no UBOs, no per-frame CPU state)
        return

    @override
    def retarget(self, swapchain: VulkanSwapchain, targets: RenderTargets) -> None:
        # only the borrowed references move: this pass holds no state of
        # its own — every handle it touches is read fresh from the
        # (new) swapchain and targets while recording
        self._swapchain = swapchain
        self._targets = targets

    @override
    def close(self) -> None:
        # nothing owned: the device, swapchain and targets outlive this pass
        return

    def _record_resolve(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        """
        Resolve the frame's MSAA target into its swapchain image.

        Args:
            command_buffer (VkCommandBuffer): Command buffer being recorded.
            image_index (int): Index of the acquired swapchain image.

        """
        msaa_image = self._targets.multisampled_color_images[image_index]
        swapchain_image = self._swapchain.swapchain_images[image_index]

        # MSAA target: ColorAttachmentOptimal -> TransferSrcOptimal so the
        # resolve below can read the samples back
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=msaa_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            ),
        )

        # swapchain image: UNDEFINED -> TransferDstOptimal (resolve destination)
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=swapchain_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            ),
        )

        # resolve: average the N samples of the MSAA target into the
        # single-sample swapchain image over the full extent
        subresource = vk.VkImageSubresourceLayers(
            aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel=0,
            baseArrayLayer=0,
            layerCount=1,
        )
        resolve = vk.VkImageResolve(
            srcSubresource=subresource,
            srcOffset=vk.VkOffset3D(x=0, y=0, z=0),
            dstSubresource=subresource,
            dstOffset=vk.VkOffset3D(x=0, y=0, z=0),
            extent=vk.VkExtent3D(
                width=self._swapchain.swapchain_extent.width,
                height=self._swapchain.swapchain_extent.height,
                depth=1,
            ),
        )
        self._device.device.vkCmdResolveImage(
            command_buffer,
            msaa_image,
            vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            swapchain_image,
            vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,  # region count
            pointer(resolve),
        )

        # hand the resolved image over to the presentation engine
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=swapchain_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            ),
        )
