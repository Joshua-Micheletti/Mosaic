"""Vulkan Texture Util Module."""

import math
from ctypes import byref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.memory import (
    copy_buffer_to_image,
    create_buffer,
    find_memory_type,
    load_data_to_buffer,
)

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice


@dataclass
class ImageData:
    """Class for storing image information."""

    data: bytes
    size: int
    width: int
    height: int


def create_image(
    device: VulkanDevice,
    width: int,
    height: int,
    tiling: int,
    usage: int,
    memory_properties: int,
    image_format: vk.VkFormat = vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
    mip_levels: int = 1,
) -> tuple[vk.VkImage, vk.VkDeviceMemory]:
    """
    Create a vulkan image based on the provided settings.

    Args:
        device (vk.Device): Vulkan device to use for creating the image
        width (int): Width of the image
        height (int): Height of the image
        tiling (int): Vulkan tiling flag for the image
        usage (int): Vulkan usage flag for the image
        memory_properties (int): Vulkan memory property flag for the image
        image_format (int): Vulkan format flag for the image
        mip_levels (int): Number of mipmaps to generate. Setting it to 0 will use the highest
                          amount of mip levels available

    Returns:
        tuple[vk.VkImage, vk.VkDeviceMemory]: Created image and its associated memory

    """
    if mip_levels != 1:
        max_mip_levels = calculate_mip_levels(width, height)

        if mip_levels == 0:
            mip_levels = max_mip_levels
        elif max_mip_levels < mip_levels:
            print(
                "Max mip levels surpassed in create_image."
                f"Max: {max_mip_levels}, Given: {mip_levels}"
            )
            mip_levels = max_mip_levels

    image_info = vk.VkImageCreateInfo(
        imageType=vk.VkImageType.VK_IMAGE_TYPE_2D,
        format=image_format,
        extent=vk.VkExtent3D(width=width, height=height, depth=1),
        mipLevels=mip_levels,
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
    image_aspect: vk.VkImageAspectFlagBits = vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
    mip_levels: int = 1,
) -> vk.VkImageView:
    """
    Create the image views of the texture image.

    Args:
        device (VulkanDevice): Vulkan Device.
        texture_image (vk.VkImage): The texture image for which to create a view.
        image_format (vk.VkFormat): The format for the image view.
        image_aspect (vk.VkImageAspectFlagBits): How the image is used.
        mip_levels (int): Number of mipmaps to generate. Here it's impossible to calculate
        the available mip levels, so make sure to provide an available one for the image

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
            aspectMask=image_aspect,
            baseMipLevel=0,
            levelCount=mip_levels,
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


def create_texture(
    device: VulkanDevice,
    width: int,
    height: int,
    tiling: int,
    usage: int,
    memory_properties: int,
    image_format: vk.VkFormat = vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
    image_aspect: vk.VkImageAspectFlagBits = vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
    mip_levels: int = 1,
) -> tuple[vk.VkImage, vk.VkImageView, vk.VkDeviceMemory]:
    """
    Create a vulkan image, image view and image memory.

    Args:
        device (VulkanDevice): High level vulkan device object
        width (int): Width of the image to create
        height (int): Height of the image to create
        tiling (int): Flags for setting up tiling
        usage (int): Flags for specifying how the image will be used
        memory_properties (int): Memory properties for the memory of the image
        image_format (vk.VkFormat, optional): Format of the image.
                                              Defaults to vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM
        image_aspect (vk.VkImageAspectFlagBits, optional): What will be stored in the image.
                                    Defaults to vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT
        mip_levels (int): Number of mipmaps to generate. Setting it to 0 will use the highest
                          amount of mip levels available

    Returns:
        tuple[vk.VkImage, vk.VkImageView, vk.VkDeviceMemory]: Image, Image View and Image Memory

    """
    if mip_levels != 1:
        max_mip_levels = calculate_mip_levels(width, height)

        if mip_levels == 0:
            mip_levels = max_mip_levels
        elif max_mip_levels < mip_levels:
            print(
                "Max mip levels surpassed in create_texture."
                f"Max: {max_mip_levels}, Given: {mip_levels}"
            )
            mip_levels = max_mip_levels

    # create the image and associated memory
    texture_image, texture_image_memory = create_image(
        device, width, height, tiling, usage, memory_properties, image_format, mip_levels=mip_levels
    )
    # create the image view from the image
    texture_image_view = create_image_view(
        device.device, texture_image, image_format, image_aspect, mip_levels=mip_levels
    )

    # return the created objects
    return texture_image, texture_image_view, texture_image_memory


def create_texture_from_image(
    device: VulkanDevice,
    command_pool: vk.VkCommandPool,
    tiling: int,
    usage: int,
    memory_properties: int,
    image_format: vk.VkFormat,
    image: ImageData,
    mip_levels: int = 1,
) -> tuple[vk.VkImage, vk.VkImageView, vk.VkDeviceMemory]:
    """
    Create image, image view and image memory already filled with image data.

    Args:
        device (VulkanDevice): High level vulkan device object
        command_pool (vk.VkCommandPool): Command pool for instancing commands
        tiling (int): Flags for tiling options
        usage (int): Flags for image usage options
        memory_properties (int): Image memory properties
        image_format (vk.VkFormat): Image format
        image (ImageData): Data of the image to load
        mip_levels (int): Number of mipmaps to generate. Setting it to 0 will use the highest
                          amount of mip levels available

    Returns:
        tuple[vk.VkImage, vk.VkImageView, vk.VkDeviceMemory]: Image, Image View and Image Memory

    """
    if mip_levels != 1:
        max_mip_levels = calculate_mip_levels(image.width, image.height)

        if mip_levels == 0:
            mip_levels = max_mip_levels
        elif max_mip_levels < mip_levels:
            print(
                "Max mip levels surpassed in create_texture_from_image.",
                f"Max: {max_mip_levels}, Given: {mip_levels}",
            )
            mip_levels = max_mip_levels
    # create the vertex buffer that is optimized for the GPU and invisible by the CPU
    staging_buffer, staging_memory = create_buffer(
        data_length=image.size,
        device=device,
        usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )

    load_data_to_buffer(data=image.data, device=device, buffer_memory=staging_memory)

    texture_image, texture_image_view, texture_image_memory = create_texture(
        device,
        image.width,
        image.height,
        tiling,
        usage,
        memory_properties,
        image_format,
        mip_levels=mip_levels,
    )

    copy_buffer_to_image(
        device=device,
        command_pool=command_pool,
        buffer=staging_buffer,
        image=texture_image,
        width=image.width,
        height=image.height,
        mip_levels=mip_levels,
    )

    device.device.vkDestroyBuffer(staging_buffer, None)
    device.device.vkFreeMemory(staging_memory, None)

    return texture_image, texture_image_view, texture_image_memory


def calculate_mip_levels(width: int, height: int) -> int:
    """
    Calculate the available mipmap levels in an image.

    Args:
        width (int): Width of the image.
        height (int): Height of the image.

    Returns:
        int: Maximum number of available mipmap levels.

    """
    return math.floor(math.log2(max(width, height))) + 1
