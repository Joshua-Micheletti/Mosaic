"""Vulkan GPU resources for API-agnostic cubemaps."""

from __future__ import annotations

from ctypes import byref, pointer
from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.renderer.assets.cubemap import CUBE_FACE_COUNT
from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.memory import (
    begin_single_time_commands,
    create_buffer,
    end_single_time_commands,
    find_memory_type,
    load_data_to_buffer,
)

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.renderer.assets.cubemap import Cubemap


class VulkanCubemap(Closable):
    """
    Uploads a CPU-side Cubemap to the GPU; owns image, view, memory, sampler.

    Unlike `VulkanTexture` (one 2D image per texture), the six faces live in
    ONE cube-compatible image — a plain 2D image with `arrayLayers = 6` plus
    the `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` flag, which is what lets a
    `VK_IMAGE_VIEW_TYPE_CUBE` view cover all faces and lets the sampler pick
    a face from a direction vector. The upload mirrors that: one staging
    buffer holding all six faces back to back, copied in a single
    `vkCmdCopyBufferToImage` with six regions (one per layer).

    Mipmaps are deliberately not generated — the placeholder skybox has no
    detail worth filtering, and per-face mip generation would need a blit
    loop over the cube's layers; revisit with real skybox art.
    """

    _device: VulkanDevice
    _gpu_objects: GpuObjects
    _cubemap_image: vk.VkImage
    _cubemap_image_memory: vk.VkDeviceMemory
    _cubemap_image_view: vk.VkImageView
    _cubemap_sampler: vk.VkSampler

    def __init__(
        self,
        device: VulkanDevice,
        command_pool: vk.VkCommandPool,
        cubemap: Cubemap,
    ) -> None:
        self._device = device

        # every GPU handle this class creates is registered here, so close()
        # can destroy them all in the safe order without a hand-written list
        self._gpu_objects = GpuObjects(device.device)

        # the constructor of Cubemap guarantees every face shares one size,
        # so the six regions below tile a single buffer exactly
        face_bytes = cubemap.faces[0].image.tobytes()
        face_size: int = len(face_bytes)
        width = cubemap.width
        height = cubemap.height

        (
            self._cubemap_image,
            self._cubemap_image_memory,
        ) = self._create_image(device, width, height)
        self._upload_faces(device, command_pool, cubemap, face_size, width, height)
        self._create_view(device)

        # the bag destroys the view first, then the image, then frees the
        # memory behind it — the order Vulkan requires for the unit
        self._gpu_objects.add_image(
            self._cubemap_image,
            self._cubemap_image_memory,
            view=self._cubemap_image_view,
        )

        self._create_sampler()

    def _create_image(
        self, device: VulkanDevice, width: int, height: int
    ) -> tuple[vk.VkImage, vk.VkDeviceMemory]:
        """Create the six-layer cube-compatible image and its memory."""
        image_info = vk.VkImageCreateInfo(
            imageType=vk.VkImageType.VK_IMAGE_TYPE_2D,
            # the cube layout is a plain 2D image shape — six stacked layers
            # is all a cubemap is at the Vulkan level
            format=vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
            extent=vk.VkExtent3D(width=width, height=height, depth=1),
            mipLevels=1,
            arrayLayers=CUBE_FACE_COUNT,
            samples=vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
            # the flag is what marks the image as cube-shaped for layout
            # purposes: face selection in the sampler relies on it
            flags=vk.VkImageCreateFlagBits.VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            tiling=vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
            usage=vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_DST_BIT
            | vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_SAMPLED_BIT,
            sharingMode=vk.VkSharingMode.VK_SHARING_MODE_EXCLUSIVE,
            initialLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
        )

        image = vk.VkImage()
        check(device.device.vkCreateImage(image_info, None, byref(image)), "vkCreateImage")

        memory_requirements = vk.VkMemoryRequirements()
        device.device.vkGetImageMemoryRequirements(image, byref(memory_requirements))

        allocation_info = vk.VkMemoryAllocateInfo(
            allocationSize=memory_requirements.size,
            memoryTypeIndex=find_memory_type(
                memory_requirements.memoryTypeBits,
                vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                device.memory_properties,
            ),
        )

        image_memory = vk.VkDeviceMemory()
        check(
            device.device.vkAllocateMemory(allocation_info, None, byref(image_memory)),
            "vkAllocateMemory",
        )

        check(
            device.device.vkBindImageMemory(image, image_memory, 0),
            "vkBindImageMemory",
        )

        return image, image_memory

    def _upload_faces(
        self,
        device: VulkanDevice,
        command_pool: vk.VkCommandPool,
        cubemap: Cubemap,
        face_size: int,
        width: int,
        height: int,
    ) -> None:
        """Copy the six faces into the image in one submit, then leave it shader-readable."""
        # one staging buffer holding all six faces back to back; it only has
        # to live long enough for the copy below
        data = b"".join(face.image.tobytes() for face in cubemap.faces)
        staging_buffer, staging_memory = create_buffer(
            data_length=len(data),
            device=device,
            usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )
        load_data_to_buffer(data, device, staging_memory)

        # one region per layer: region i reads face i's slice of the buffer
        # and writes it to array layer i (the cube order +X, -X, +Y, -Y, +Z, -Z).
        # the ctypes array is filled element by element: a vulkan-py
        # Structure constructor treats its first positional argument as a
        # source instance to copy from, so the list cannot be passed to it
        regions = (vk.VkBufferImageCopy * CUBE_FACE_COUNT)()
        for index in range(CUBE_FACE_COUNT):
            regions[index] = vk.VkBufferImageCopy(
                bufferOffset=index * face_size,
                bufferRowLength=0,  # tightly packed — the default
                bufferImageHeight=0,
                imageSubresource=vk.VkImageSubresourceLayers(
                    aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
                    mipLevel=0,
                    baseArrayLayer=index,
                    layerCount=1,
                ),
                imageOffset=vk.VkOffset3D(x=0, y=0, z=0),
                imageExtent=vk.VkExtent3D(width=width, height=height, depth=1),
            )

        command_buffers = begin_single_time_commands(command_pool, device)

        # the whole cube transitions together: one barrier covering all six
        # layers is cheaper than six per-layer barriers, and the layers are
        # only ever touched as one unit anyway
        barrier = vk.VkImageMemoryBarrier2(
            srcStageMask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            dstStageMask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            srcAccessMask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
            dstAccessMask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
            oldLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
            newLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
            dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
            image=self._cubemap_image,
            subresourceRange=vk.VkImageSubresourceRange(
                aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
                baseMipLevel=0,
                levelCount=1,
                baseArrayLayer=0,
                layerCount=CUBE_FACE_COUNT,
            ),
        )
        dependency_info = vk.VkDependencyInfo(
            imageMemoryBarrierCount=1,
            pImageMemoryBarriers=pointer(barrier),
        )
        device.device.vkCmdPipelineBarrier2(command_buffers[0], byref(dependency_info))

        device.device.vkCmdCopyBufferToImage(
            command_buffers[0],
            staging_buffer,
            self._cubemap_image,
            vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            CUBE_FACE_COUNT,
            regions,
        )

        # transfer done: hand the cube over to fragment sampling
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
        device.device.vkCmdPipelineBarrier2(command_buffers[0], byref(dependency_info))

        end_single_time_commands(command_buffers, device, command_pool)

        # the staging buffer is no longer needed once the pixels are on the GPU
        device.device.vkDestroyBuffer(staging_buffer, None)
        device.device.vkFreeMemory(staging_memory, None)

    def _create_view(self, device: VulkanDevice) -> None:
        """Create the cube image view covering all six layers."""
        view_info = vk.VkImageViewCreateInfo(
            image=self._cubemap_image,
            # the view type is what makes the sampler interpret the layers as
            # cube faces instead of a 2D array
            viewType=vk.VkImageViewType.VK_IMAGE_VIEW_TYPE_CUBE,
            format=vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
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
                layerCount=CUBE_FACE_COUNT,
            ),
        )

        view = vk.VkImageView()
        check(
            device.device.vkCreateImageView(view_info, None, byref(view)),
            "vkCreateImageView",
        )
        self._cubemap_image_view = view

    def _create_sampler(self) -> None:
        """Create a linear-direction sampler for the cubemap image."""
        sampler_info = vk.VkSamplerCreateInfo(
            magFilter=vk.VkFilter.VK_FILTER_LINEAR,
            minFilter=vk.VkFilter.VK_FILTER_LINEAR,
            mipmapMode=vk.VkSamplerMipmapMode.VK_SAMPLER_MIPMAP_MODE_LINEAR,
            mipLodBias=0.0,
            minLod=0.0,
            # single mip level (see the class docstring), so no LOD range
            maxLod=0.0,
            addressModeU=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
            addressModeV=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
            # cubemap addressing is direction-based; W only matters for 3D
            # textures, REPEAT keeps it well-defined
            addressModeW=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
            # no anisotropy: cube filtering is already direction-aware and
            # the placeholder has no mips to sharpen
            anisotropyEnable=vk.VK_FALSE,
            maxAnisotropy=1.0,
            compareEnable=vk.VK_FALSE,
            compareOp=vk.VkCompareOp.VK_COMPARE_OP_ALWAYS,
            borderColor=vk.VkBorderColor.VK_BORDER_COLOR_INT_OPAQUE_BLACK,
            unnormalizedCoordinates=vk.VK_FALSE,
        )

        sampler = vk.VkSampler()
        check(
            self._device.device.vkCreateSampler(sampler_info, None, byref(sampler)),
            "vkCreateSampler",
        )
        self._cubemap_sampler = sampler
        self._gpu_objects.add(
            sampler, lambda handle: self._device.device.vkDestroySampler(handle, None)
        )

    @property
    def image_view(self) -> vk.VkImageView:
        """The GPU cube image view bound to the cubemap."""
        return self._cubemap_image_view

    @property
    def sampler(self) -> vk.VkSampler:
        """The GPU sampler for the cubemap."""
        return self._cubemap_sampler

    @override
    def close(self) -> None:
        """Release the GPU resources owned by this cubemap."""
        self._gpu_objects.close()
