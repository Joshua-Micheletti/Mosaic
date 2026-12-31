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
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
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
    mag_filter: int = vk.VkFilter.VK_FILTER_LINEAR,
    min_filter: int = vk.VkFilter.VK_FILTER_LINEAR,
    mip_mode: int = vk.VkSamplerMipmapMode.VK_SAMPLER_MIPMAP_MODE_LINEAR,
    address_u: int = vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
    address_v: int = vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
    address_w: int = vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
) -> vk.VkSampler:
    """
    Create a linear-filtering sampler and register it with the owner's bag.

    The sampler creation both GPU wrapper classes used (filtering, address
    modes, LOD clamp, anisotropy) differed only in the LOD range and whether
    anisotropy is on — everything else was identical. Registering here means
    no caller can forget to destroy the sampler: it goes into the same
    GpuObjects bag as its image, so close() frees it in the safe order.

    The filter and addressing defaults below are the current linear/REPEAT
    behavior; they are keyword-only so a future backend-agnostic caller can
    opt into nearest/CLAMP_TO_EDGE without touching every call site.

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
        mag_filter (int): Filter used when magnifying (VkFilter)
        min_filter (int): Filter used when minifying (VkFilter; LINEAR
            implies mip filtering — pair it with mip_mode accordingly)
        mip_mode (int): Mipmap interpolation mode (VkSamplerMipmapMode)
        address_u (int): Wrap mode for the U coordinate (VkSamplerAddressMode)
        address_v (int): Wrap mode for the V coordinate (VkSamplerAddressMode)
        address_w (int): Wrap mode for the W coordinate — only matters for
            3D textures (VkSamplerAddressMode)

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
        magFilter=mag_filter,
        minFilter=min_filter,
        mipmapMode=mip_mode,
        mipLodBias=0.0,
        minLod=0.0,
        maxLod=max_lod,
        addressModeU=address_u,
        addressModeV=address_v,
        # cubemap addressing is direction-based; W only matters for 3D
        # textures, REPEAT (the default) keeps it well-defined everywhere
        addressModeW=address_w,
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
    # the transitions each mip step needs, described once and recorded
    # through the shared helper instead of a mutated hand-rolled barrier
    # struct. The per-level flow: a level is written as TRANSFER_DST, turns
    # into the next blit's source (DST -> SRC), then — after that blit — is
    # sampled, so it goes SRC -> SHADER_READ. The blit destination stays in
    # TRANSFER_DST until it plays that same role one level deeper in the
    # chain; only the deepest level is never blitted *from*, so it needs
    # its own DST -> SHADER_READ transition after the loop.
    to_transfer_src = ImageLayoutTransition(
        old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
        dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
        src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
    )
    from_transfer_src = ImageLayoutTransition(
        # the blit's read of this level is done: hand it to fragment
        # sampling, where the texture sampler reads it
        old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
        dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_SHADER_READ_BIT,
        src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
    )
    to_shader_read = ImageLayoutTransition(
        # for the deepest level: a blit wrote it and nothing reads it as a
        # source, so go straight from the blit's write to sampling
        old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
        dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_SHADER_READ_BIT,
        src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
    )

    mip_width = width
    mip_height = height

    # iterate through all the mip levels: each step turns level i-1 into a
    # blit source, blits the downsampled copy into level i, and releases
    # level i-1 to the shader
    for i in range(1, mip_levels):
        transition_image_layout(
            device.device,
            command_buffer,
            image,
            to_transfer_src,
            base_mip_level=i - 1,
        )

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

        # the source level has served its purpose: release it to sampling
        transition_image_layout(
            device.device,
            command_buffer,
            image,
            from_transfer_src,
            base_mip_level=i - 1,
        )

        # halve the size for the next level (the guards keep the chain
        # terminating at 1x1 instead of rounding down to zero)
        if mip_width > 1:
            mip_width //= 2
        if mip_height > 1:
            mip_height //= 2

    # the deepest level was only ever a blit destination: hand it straight
    # to the shader
    transition_image_layout(
        device.device,
        command_buffer,
        image,
        to_shader_read,
        base_mip_level=mip_levels - 1,
    )
