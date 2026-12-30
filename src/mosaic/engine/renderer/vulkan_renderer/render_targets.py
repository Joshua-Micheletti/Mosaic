"""
Shared render-target storage for the frame, owned by the renderer.

The depth image and the per-swapchain-image MSAA color targets used to live
inside ``ScenePass`` — fine while the scene pass was the only pass. It is
not: the sky pass records a *second* rendering instance into the same
attachments (after an ordering barrier), and the resolve/present tail moved
out with them. So the attachments got an owner of their own, created by the
renderer *before* any pass and borrowed by every pass that touches them:

* ``ScenePass``  — clears the attachments and draws the scene into them;
* ``SkyPass``    — loads the attachments (depth from the scene) and draws
                   the skybox over whatever the depth test leaves visible;
* ``PresentTargets`` — resolves the MSAA target (when 1x is off) and hands
                   the swapchain image to the presentation engine.

Like ``SceneGpuAssets``, the targets depend on the swapchain extent, not on
any single pass, so they are rebuilt on resize while the passes are too —
and unlike the GPU assets they *are* extent-sized, so they cannot outlive
the swapchain they were sized against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.texture import create_texture

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain


class RenderTargets(Closable):
    """
    The frame's depth image and MSAA color targets, one set per swapchain.

    Ownership: the renderer owns one of these for the lifetime of the
    current swapchain. It is created before the passes (which only borrow
    it) and closed after them — the passes record against these images, so
    they must not outlive any pass that reads them.
    """

    _device: VulkanDevice
    _swapchain: VulkanSwapchain
    _gpu_objects: GpuObjects
    _depth_image: vk.VkImage
    _depth_image_view: vk.VkImageView
    _depth_image_memory: vk.VkDeviceMemory
    _depth_format: vk.VkFormat
    _sample_count: vk.VkSampleCountFlagBits
    _multisampled: bool
    _multisampled_color_images: list[vk.VkImage]
    _multisampled_image_views: list[vk.VkImageView]

    def __init__(
        self,
        device: VulkanDevice,
        swapchain: VulkanSwapchain,
    ) -> None:
        self._device = device
        self._swapchain = swapchain

        # every GPU handle allocated here is registered in the bag, so
        # close() destroys them in the safe (reverse creation) order
        self._gpu_objects = GpuObjects(device.device)

        # MSAA state: the swapchain only picks and exposes the sample count
        # (it needs it to add TRANSFER_DST to the swapchain usage). At 1x the
        # swapchain image *is* the color attachment; above 1x the scene
        # renders into these pass-shared multisampled targets, which
        # PresentTargets resolves into the swapchain image.
        self._sample_count = swapchain.sample_count
        self._multisampled = self._sample_count != vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT

        self._create_depth_resources()
        self._create_multisampled_targets()

    @property
    def depth_image(self) -> vk.VkImage:
        """The shared depth image (one per swapchain, not per image)."""
        return self._depth_image

    @property
    def depth_image_view(self) -> vk.VkImageView:
        """The depth image view bound as the depth attachment."""
        return self._depth_image_view

    @property
    def depth_format(self) -> vk.VkFormat:
        """The resolved depth format (pipelines must match the attachment)."""
        return self._depth_format

    @property
    def sample_count(self) -> vk.VkSampleCountFlagBits:
        """The rasterization sample count shared by color and depth."""
        return self._sample_count

    @property
    def multisampled(self) -> bool:
        """True when the frame renders into MSAA targets (sample count > 1)."""
        return self._multisampled

    @property
    def multisampled_color_images(self) -> list[vk.VkImage]:
        """The MSAA color image per swapchain image (empty at 1x)."""
        return self._multisampled_color_images

    def color_image_view(self, image_index: int) -> vk.VkImageView:
        """
        The image view the frame's color attachment is for this swapchain image.

        The single answer to "which view does the scene (or sky) render
        into?": the MSAA target above 1x, the swapchain image itself at 1x.
        PresentTargets needs the raw swapchain image for the resolve
        transition, so that stays a direct swapchain read there.
        """
        if self._multisampled:
            return self._multisampled_image_views[image_index]
        return self._swapchain.swapchain_image_views[image_index]

    @override
    def close(self) -> None:
        """Release the target images, views and memory owned here."""
        self._gpu_objects.close()

    def _create_depth_resources(self) -> None:
        # depth attachment matching the swapchain size, stored device-local
        # since only the GPU ever reads it. The sample count must match the
        # color attachment's — Vulkan requires equal attachment sample
        # counts unless the (not guaranteed) mixed-attachment-samples
        # feature is enabled, so MSAA drags the depth buffer along with it.
        self._depth_format = self._device.find_supported_format(
            candidates=[
                vk.VkFormat.VK_FORMAT_D32_SFLOAT,
                vk.VkFormat.VK_FORMAT_D24_UNORM_S8_UINT,
                vk.VkFormat.VK_FORMAT_D32_SFLOAT_S8_UINT,
            ],
            tiling=vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
            features=vk.VkFormatFeatureFlagBits.VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
        )

        self._depth_image, self._depth_image_view, self._depth_image_memory = create_texture(
            self._device,
            self._swapchain.swapchain_extent.width,
            self._swapchain.swapchain_extent.height,
            vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
            vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            self._depth_format,
            vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_DEPTH_BIT,
            samples=self._sample_count,
        )
        # the bag destroys the view first, then the image, then frees the
        # memory behind it — the order Vulkan requires for the unit
        self._gpu_objects.add_image(
            self._depth_image, self._depth_image_memory, view=self._depth_image_view
        )

    def _create_multisampled_targets(self) -> None:
        """
        Create the per-image MSAA color targets, or nothing when 1x.

        One multisampled image (plus view and device-local memory) per
        swapchain image: each acquired swapchain image resolves out of its
        own MSAA target. At 1x the lists stay empty and the scene renders
        straight into the swapchain images.
        """
        self._multisampled_color_images = []
        self._multisampled_image_views = []
        if not self._multisampled:
            return

        for _ in self._swapchain.swapchain_images:
            # device-local: only the GPU ever reads or writes these targets.
            # TRANSFER_SRC is required on the resolve *source* image
            # (VUID-vkCmdResolveImage-srcImage-06762)
            (image, image_view, memory) = create_texture(
                self._device,
                self._swapchain.swapchain_extent.width,
                self._swapchain.swapchain_extent.height,
                vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
                vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                self._swapchain.swapchain_format,
                samples=self._sample_count,
            )
            self._multisampled_color_images.append(image)
            self._multisampled_image_views.append(image_view)
            # the bag unwinds each unit view -> image -> memory, the order
            # Vulkan requires; registered after the depth unit, so the
            # targets are destroyed before it (both are independent of the
            # swapchain, and the targets are always closed before the
            # backend tears the swapchain down)
            self._gpu_objects.add_image(image, memory, view=image_view)
