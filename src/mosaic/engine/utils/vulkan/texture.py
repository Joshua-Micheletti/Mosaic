"""Vulkan Texture Util Module."""

from __future__ import annotations

import logging
import math
from ctypes import byref, pointer
from dataclasses import dataclass
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.memory import (
    allocate_memory,
    begin_single_time_commands,
    copy_buffer_to_image,
    end_single_time_commands,
    load_data_to_buffer,
    staging_buffer,
)

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects

logger = logging.getLogger(__name__)


@dataclass
class ImageData:
    """Class for storing image information."""

    data: bytes
    size: int
    width: int
    height: int


def _clamp_mip_levels(mip_levels: int, width: int, height: int, caller: str) -> int:
    """
    Resolve a requested mip-level count against the image's maximum.

    0 means "all levels the format supports"; a count above the maximum is
    clamped with a warning naming `caller`. Idempotent — an already-clamped
    value passes through untouched, so nested creation helpers can all
    funnel through this without double warnings.
    """
    if mip_levels == 1:
        return mip_levels
    max_mip_levels = calculate_mip_levels(width, height)
    if mip_levels == 0:
        return max_mip_levels
    if max_mip_levels < mip_levels:
        logger.warning(
            "Max mip levels surpassed in %s. Max: %s, given: %s",
            caller,
            max_mip_levels,
            mip_levels,
        )
        return max_mip_levels
    return mip_levels


def create_image(
    device: VulkanDevice,
    width: int,
    height: int,
    tiling: int,
    usage: int,
    memory_properties: int,
    image_format: vk.VkFormat = vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
    mip_levels: int = 1,
    samples: vk.VkSampleCountFlagBits = vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
    array_layers: int = 1,
    flags: int = 0,
) -> tuple[vk.VkImage, vk.VkDeviceMemory]:
    """
    Create a vulkan image based on the provided settings.

    Args:
        device (VulkanDevice): Vulkan device to use for creating the image
        width (int): Width of the image
        height (int): Height of the image
        tiling (int): Vulkan tiling flag for the image
        usage (int): Vulkan usage flag for the image
        memory_properties (int): Vulkan memory property flag for the image
        image_format (vk.VkFormat): Vulkan format flag for the image
        mip_levels (int): Number of mipmaps to generate. Setting it to 0 will use the highest
                          amount of mip levels available
        samples (VkSampleCountFlagBits): Multisample count of the image
                          (1 disables multisampling)
        array_layers (int): Number of array layers. 1 for regular textures,
                            6 for cubemaps (their faces are stacked layers
                            of one 2D image)
        flags (int): Vulkan image create flags — cubemaps need
                     VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT

    Returns:
        tuple[vk.VkImage, vk.VkDeviceMemory]: Created image and its associated memory

    """
    if mip_levels != 1:
        mip_levels = _clamp_mip_levels(mip_levels, width, height, "create_image")

    image_info = vk.VkImageCreateInfo(
        imageType=vk.VkImageType.VK_IMAGE_TYPE_2D,
        format=image_format,
        extent=vk.VkExtent3D(width=width, height=height, depth=1),
        mipLevels=mip_levels,
        arrayLayers=array_layers,
        samples=samples,
        tiling=tiling,
        usage=usage,
        sharingMode=vk.VkSharingMode.VK_SHARING_MODE_EXCLUSIVE,
        initialLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
        flags=flags,
    )

    image = vk.VkImage()

    check(device.device.vkCreateImage(image_info, None, byref(image)), "vkCreateImage")

    memory_requirements = vk.VkMemoryRequirements()
    device.device.vkGetImageMemoryRequirements(
        image,
        byref(memory_requirements),
    )

    image_memory = allocate_memory(device, memory_requirements, memory_properties)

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
    view_type: vk.VkImageViewType = vk.VkImageViewType.VK_IMAGE_VIEW_TYPE_2D,
    layer_count: int = 1,
) -> vk.VkImageView:
    """
    Create the image views of the texture image.

    Args:
        device (vk.Device): Vulkan device.
        texture_image (vk.VkImage): The texture image for which to create a view.
        image_format (vk.VkFormat): The format for the image view.
        image_aspect (vk.VkImageAspectFlagBits): How the image is used.
        mip_levels (int): Number of mipmaps to generate. Here it's impossible to calculate
        the available mip levels, so make sure to provide an available one for the image
        view_type (vk.VkImageViewType): How the layers are interpreted — 2D for
        textures, CUBE for cubemaps (the sampler picks a face from a direction
        vector instead of a layer index)
        layer_count (int): Array layers the view covers — 1 for textures,
        CUBE_FACE_COUNT for cubemaps

    Returns:
        vk.VkImageView: The created image view.

    """
    create_info = vk.VkImageViewCreateInfo(
        image=texture_image,
        viewType=view_type,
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
            layerCount=layer_count,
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
    samples: vk.VkSampleCountFlagBits = vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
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
        samples (VkSampleCountFlagBits): Multisample count of the image
                           (1 disables multisampling)

    Returns:
        tuple[vk.VkImage, vk.VkImageView, vk.VkDeviceMemory]: Image, Image View and Image Memory

    """
    if mip_levels != 1:
        mip_levels = _clamp_mip_levels(mip_levels, width, height, "create_texture")

    # create the image and associated memory
    texture_image, texture_image_memory = create_image(
        device,
        width,
        height,
        tiling,
        usage,
        memory_properties,
        image_format,
        mip_levels=mip_levels,
        samples=samples,
    )
    # create the image view from the image
    texture_image_view = create_image_view(
        device.device, texture_image, image_format, image_aspect, mip_levels=mip_levels
    )

    # return the created objects
    return texture_image, texture_image_view, texture_image_memory


def create_sampler(
    device: VulkanDevice,
    bag: GpuObjects,
    *,
    max_lod: float,
    anisotropic: bool,
) -> vk.VkSampler:
    """
    Create a linear-filtering sampler and register it with the owner's bag.

    The sampler creation both GPU wrapper classes used (filtering, address
    modes, LOD clamp, anisotropy) differed only in the LOD range and whether
    anisotropy is on — everything else was identical. Registering here means
    no caller can forget to destroy the sampler: it goes into the same
    GpuObjects bag as its image, so close() frees it in the safe order.

    Args:
        device (VulkanDevice): Vulkan device wrapper object
        bag (GpuObjects): The owner's handle bag; the sampler is registered
            for destruction at its close()
        max_lod (float): Clamp on the LOD the sampler reads — the last mip
            level of the image (pass 0.0 for single-level images, which
            disables mip filtering entirely)
        anisotropic (bool): Enable anisotropic filtering at the GPU's
            maximum supported ratio (a cubemap samples directions, so it
            has nothing to sharpen and passes False)

    Returns:
        vk.VkSampler: The created sampler, already registered with the bag

    """
    if anisotropic:
        anisotropy_enable = vk.VK_TRUE
        # beyond the GPU's supported ratio, results are undefined per spec
        max_anisotropy = device.physical_device_properties.limits.maxSamplerAnisotropy
    else:
        anisotropy_enable = vk.VK_FALSE
        # ignored when anisotropy is off; 1.0 keeps it well-defined
        max_anisotropy = 1.0

    sampler_info = vk.VkSamplerCreateInfo(
        magFilter=vk.VkFilter.VK_FILTER_LINEAR,
        minFilter=vk.VkFilter.VK_FILTER_LINEAR,
        mipmapMode=vk.VkSamplerMipmapMode.VK_SAMPLER_MIPMAP_MODE_LINEAR,
        mipLodBias=0.0,
        minLod=0.0,
        maxLod=max_lod,
        addressModeU=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
        addressModeV=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
        # cubemap addressing is direction-based; W only matters for 3D
        # textures, REPEAT keeps it well-defined everywhere
        addressModeW=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
        anisotropyEnable=anisotropy_enable,
        maxAnisotropy=max_anisotropy,
        compareEnable=vk.VK_FALSE,
        compareOp=vk.VkCompareOp.VK_COMPARE_OP_ALWAYS,
        borderColor=vk.VkBorderColor.VK_BORDER_COLOR_INT_OPAQUE_BLACK,
        unnormalizedCoordinates=vk.VK_FALSE,
    )

    sampler = vk.VkSampler()
    check(
        device.device.vkCreateSampler(sampler_info, None, byref(sampler)),
        "vkCreateSampler",
    )

    bag.add(sampler, lambda handle: device.device.vkDestroySampler(handle, None))

    return sampler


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
        mip_levels = _clamp_mip_levels(
            mip_levels, image.width, image.height, "create_texture_from_image"
        )

    if mip_levels > 1:
        # call used as a validation check, ignore the return value
        device.find_supported_format(
            [image_format],
            vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
            vk.VkFormatFeatureFlagBits.VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
        )
        usage |= vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_SRC_BIT

    # create a host-visible staging buffer holding the CPU-side pixels; it
    # only has to live long enough for the copy into the GPU image below —
    # the context manager destroys it even if anything in between raises
    with staging_buffer(
        device,
        image.size,
        vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    ) as (staging, staging_memory):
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
            buffer=staging,
            image=texture_image,
            width=image.width,
            height=image.height,
            mip_levels=mip_levels,
            transition_to_shader_read=mip_levels == 1,
        )

        # generate the mipmaps for the texture
        if mip_levels > 1:
            command_buffers = begin_single_time_commands(command_pool, device)
            generate_mipmaps(
                device,
                command_buffers[0],
                texture_image,
                image.width,
                image.height,
                mip_levels,
            )
            end_single_time_commands(command_buffers, device, command_pool)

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
    # each level halves the larger dimension, so the level count is how many
    # times the largest side can be halved before reaching 1 pixel (plus the
    # original level itself)
    return math.floor(math.log2(max(width, height))) + 1


def generate_mipmaps(
    device: VulkanDevice,
    command_buffer: vk.VkCommandBuffer,
    image: vk.VkImage,
    width: int,
    height: int,
    mip_levels: int,
) -> None:
    """
    Generate mipmaps for the specified image.

    Args:
        device (VulkanDevice): Vulkan device wrapper object.
        command_buffer (vk.VkCommandBuffer): Command buffer to submit job to the GPU
        image (vk.VkImage): Vulkan image to create mipmaps of
        width (int): Width of the image
        height (int): Height of the image
        mip_levels (int): Amount of mipmaps to generate

    """
    # transition level 0 (the uploaded base level) from TRANSFER_DST — what
    # the pixel upload left it in — to TRANSFER_SRC so the blit loop can read
    # it; this same barrier struct is then mutated as scratch for each level
    barrier = vk.VkImageMemoryBarrier2(
        srcStageMask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        dstStageMask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        srcAccessMask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
        dstAccessMask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
        oldLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        newLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
        image=image,
        subresourceRange=vk.VkImageSubresourceRange(
            aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel=0,
            levelCount=1,
            baseArrayLayer=0,
            layerCount=1,
        ),
    )

    mip_width = width
    mip_height = height

    # iterate through all the mip levels
    for i in range(1, mip_levels):
        barrier.subresourceRange.baseMipLevel = i - 1
        barrier.oldLayout = vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        barrier.newLayout = vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        barrier.srcStageMask = vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT
        barrier.dstStageMask = vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT
        barrier.srcAccessMask = vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT
        barrier.dstAccessMask = vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT

        dependency_info = vk.VkDependencyInfo(
            imageMemoryBarrierCount=1,
            pImageMemoryBarriers=pointer(barrier),
        )

        # generate the barrier to wait
        device.device.vkCmdPipelineBarrier2(command_buffer, byref(dependency_info))

        # blit the image to the mipmap with scaling
        blit = vk.VkImageBlit2(
            srcSubresource=vk.VkImageSubresourceLayers(
                aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel=i - 1,
                baseArrayLayer=0,
                layerCount=1,
            ),
            srcOffsets=(
                vk.VkOffset3D(x=0, y=0, z=0),
                vk.VkOffset3D(x=mip_width, y=mip_height, z=1),
            ),
            dstSubresource=vk.VkImageSubresourceLayers(
                aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel=i,
                baseArrayLayer=0,
                layerCount=1,
            ),
            dstOffsets=(
                vk.VkOffset3D(x=0, y=0, z=0),
                # blit extents must be at least 1x1, so clamp instead of
                # letting the final level round down to zero
                vk.VkOffset3D(x=max(1, mip_width // 2), y=max(1, mip_height // 2), z=1),
            ),
        )

        blit_info = vk.VkBlitImageInfo2(
            srcImage=image,
            srcImageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dstImage=image,
            dstImageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            regionCount=1,
            pRegions=pointer(blit),
            filter=vk.VkFilter.VK_FILTER_LINEAR,
        )

        # send the blit command to the GPU
        device.device.vkCmdBlitImage2(command_buffer, byref(blit_info))

        barrier.oldLayout = vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        barrier.newLayout = vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        barrier.srcStageMask = vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT
        barrier.dstStageMask = vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
        barrier.srcAccessMask = vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT
        barrier.dstAccessMask = vk.VkAccessFlagBits2.VK_ACCESS_2_SHADER_READ_BIT

        dependency_info = vk.VkDependencyInfo(
            imageMemoryBarrierCount=1,
            pImageMemoryBarriers=pointer(barrier),
        )
        device.device.vkCmdPipelineBarrier2(command_buffer, byref(dependency_info))

        if mip_width > 1:
            mip_width //= 2
        if mip_height > 1:
            mip_height //= 2

    # final transition to prepare the mips
    barrier.subresourceRange.baseMipLevel = mip_levels - 1
    barrier.oldLayout = vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
    barrier.newLayout = vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    barrier.srcStageMask = vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT
    barrier.dstStageMask = vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
    barrier.srcAccessMask = vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT
    barrier.dstAccessMask = vk.VkAccessFlagBits2.VK_ACCESS_2_SHADER_READ_BIT

    dependency_info = vk.VkDependencyInfo(
        imageMemoryBarrierCount=1,
        pImageMemoryBarriers=pointer(barrier),
    )
    device.device.vkCmdPipelineBarrier2(command_buffer, byref(dependency_info))
