"""Vulkan image-layout transition helper."""

from ctypes import byref, pointer
from dataclasses import dataclass

import vulkan_py as vk


@dataclass(frozen=True)
class ImageLayoutTransition:
    """Describe the synchronization and layouts for an image transition."""

    old_layout: int
    new_layout: int
    src_access_mask: int
    dst_access_mask: int
    src_stage_mask: int
    dst_stage_mask: int


def transition_image_layout(
    device: vk.Device,
    command_buffer: vk.VkCommandBuffer,
    image: vk.VkImage,
    transition: ImageLayoutTransition,
    image_aspect: vk.VkImageAspectFlagBits = vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
    base_mip_level: int = 0,
    mip_levels: int = 1,
    base_array_layer: int = 0,
    layer_count: int = 1,
) -> None:
    """
    Record an image layout transition into a command buffer.

    Args:
        device (vk.Device): Vulkan device (raw — this helper lives below
            the backend layer boundary)
        command_buffer (vk.VkCommandBuffer): Command buffer to record into
        image (vk.VkImage): Image to transition
        transition (ImageLayoutTransition): Layouts and synchronization masks
        image_aspect (vk.VkImageAspectFlagBits): Aspect of the subresources
        base_mip_level (int): First mip level of the transition — the mip
            chain generators walk level by level and need this to target
            one level at a time
        mip_levels (int): Number of mip levels covered, counting from
            `base_mip_level`
        base_array_layer (int): First array layer covered (0 for plain 2D
            images)
        layer_count (int): Number of array layers covered — a cubemap
            transitions all six faces as one unit

    """
    image_barrier = vk.VkImageMemoryBarrier2(
        srcStageMask=transition.src_stage_mask,
        srcAccessMask=transition.src_access_mask,
        dstStageMask=transition.dst_stage_mask,
        dstAccessMask=transition.dst_access_mask,
        oldLayout=transition.old_layout,
        newLayout=transition.new_layout,
        srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
        image=image,
        subresourceRange=vk.VkImageSubresourceRange(
            aspectMask=image_aspect,
            baseMipLevel=base_mip_level,
            levelCount=mip_levels,
            baseArrayLayer=base_array_layer,
            layerCount=layer_count,
        ),
    )
    dependency_info = vk.VkDependencyInfo(
        imageMemoryBarrierCount=1,
        pImageMemoryBarriers=pointer(image_barrier),
    )
    device.vkCmdPipelineBarrier2(command_buffer, byref(dependency_info))
