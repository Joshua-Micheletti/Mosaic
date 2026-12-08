"""Vulkan Texture Util Module."""

from ctypes import byref
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.memory import find_memory_type

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice


def create_image(
    device: VulkanDevice,
    width: int,
    height: int,
    format_flag: int,
    tiling: int,
    usage: int,
    memory_properties: int,
) -> tuple[vk.VkImage, vk.VkDeviceMemory]:
    """
    Create a vulkan image based on the provided settings.

    Args:
        device (vk.Device): Vulkan device to use for creating the image
        width (int): Width of the image
        height (int): Height of the image
        format_flag (int): Vulkan format flag for the image
        tiling (int): Vulkan tiling flag for the image
        usage (int): Vulkan usage flag for the image
        memory_properties (int): Vulkan memory property flag for the image

    Returns:
        tuple[vk.VkImage, vk.VkDeviceMemory]: Created image and its associated memory

    """
    image_info = vk.VkImageCreateInfo(
        imageType=vk.VkImageType.VK_IMAGE_TYPE_2D,
        format=format_flag,
        extent=vk.VkExtent3D(width=width, height=height, depth=1),
        mipLevels=1,
        arrayLayers=1,
        samples=vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
        tiling=tiling,
        usage=usage,
        sharingMode=vk.VkSharingMode.VK_SHARING_MODE_EXCLUSIVE,
        initialLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
    )

    image = vk.VkImage()

    check(device.device.vkCreateImage(image_info, None, byref(image)), "vkCreateImage")

    memory_requirements = vk.VkMemoryRequirements()
    device.device.vkGetImageMemoryRequirements(
        image,
        byref(memory_requirements),
    )

    allocation_info = vk.VkMemoryAllocateInfo(
        allocationSize=memory_requirements.size,
        memoryTypeIndex=find_memory_type(
            memory_requirements.memoryTypeBits,
            memory_properties,
            device.memory_properties,
        ),
    )

    image_memory = vk.VkDeviceMemory()
    check(
        device.device.vkAllocateMemory(
            allocation_info,
            None,
            byref(image_memory),
        ),
        "vkAllocateMemory",
    )

    check(
        device.device.vkBindImageMemory(image, image_memory, 0),
        "vkBindImageMemory",
    )

    return image, image_memory


def create_image_view(
    device: vk.Device,
    texture_image: vk.VkImage,
    image_format: vk.VkFormat = vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
) -> vk.VkImageView:
    """
    Create the image views of the texture image.

    Args:
        device (VulkanDevice): Vulkan Device.
        texture_image (vk.VkImage): The texture image for which to create a view.
        image_format (vk.VkFormat): The format for the image view.

    Returns:
        vk.VkImageView: The created image view.

    """
    create_info = vk.VkImageViewCreateInfo(
        image=texture_image,
        viewType=vk.VkImageViewType.VK_IMAGE_VIEW_TYPE_2D,
        format=image_format,
        components=vk.VkComponentMapping(
            r=vk.VkComponentSwizzle.VK_COMPONENT_SWIZZLE_IDENTITY,
            g=vk.VkComponentSwizzle.VK_COMPONENT_SWIZZLE_IDENTITY,
            b=vk.VkComponentSwizzle.VK_COMPONENT_SWIZZLE_IDENTITY,
            a=vk.VkComponentSwizzle.VK_COMPONENT_SWIZZLE_IDENTITY,
        ),
        subresourceRange=vk.VkImageSubresourceRange(
            aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel=0,
            levelCount=1,
            baseArrayLayer=0,
            layerCount=1,
        ),
    )
    texture_image_view = vk.VkImageView()
    check(
        device.vkCreateImageView(create_info, None, byref(texture_image_view)),
        "vkCreateImageView",
    )

    return texture_image_view
