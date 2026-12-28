"""Vulkan GPU resources for API-agnostic textures."""

from __future__ import annotations

from ctypes import byref
from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.texture import (
    ImageData,
    calculate_mip_levels,
    create_texture_from_image,
)

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.renderer.assets.texture import Texture


class VulkanTexture(Closable):
    """Uploads a CPU-side Texture to the GPU; owns image, view, memory, sampler."""

    _device: VulkanDevice
    _gpu_objects: GpuObjects
    _texture_image: vk.VkImage
    _texture_image_memory: vk.VkDeviceMemory
    _texture_image_view: vk.VkImageView
    _texture_sampler: vk.VkSampler
    _mip_levels: int

    def __init__(
        self,
        device: VulkanDevice,
        command_pool: vk.VkCommandPool,
        texture: Texture,
    ) -> None:
        self._device = device

        # every GPU handle this class creates is registered here, so close()
        # can destroy them all in the safe order without a hand-written list
        self._gpu_objects = GpuObjects(device.device)

        image_bytes = texture.image.tobytes()
        image_size: int = len(image_bytes)
        image_width = texture.width
        image_height = texture.height

        self._mip_levels = calculate_mip_levels(image_width, image_height)

        self._texture_image, self._texture_image_view, self._texture_image_memory = (
            create_texture_from_image(
                device=device,
                command_pool=command_pool,
                tiling=vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
                usage=vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_SAMPLED_BIT,
                memory_properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                image_format=vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
                image=ImageData(image_bytes, image_size, image_width, image_height),
                mip_levels=self._mip_levels,
            )
        )
        # the bag destroys the view first, then the image, then frees the
        # memory behind it — the order Vulkan requires for the unit
        self._gpu_objects.add_image(
            self._texture_image,
            self._texture_image_memory,
            view=self._texture_image_view,
        )

        self._create_sampler()

    def _create_sampler(self) -> None:
        """Create a linear filtering sampler with anisotropic filtering enabled."""
        sampler_info = vk.VkSamplerCreateInfo(
            magFilter=vk.VkFilter.VK_FILTER_LINEAR,
            minFilter=vk.VkFilter.VK_FILTER_LINEAR,
            mipmapMode=vk.VkSamplerMipmapMode.VK_SAMPLER_MIPMAP_MODE_LINEAR,
            mipLodBias=0.0,
            minLod=0.0,
            maxLod=float(self._mip_levels - 1),
            addressModeU=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
            addressModeV=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
            addressModeW=vk.VkSamplerAddressMode.VK_SAMPLER_ADDRESS_MODE_REPEAT,
            anisotropyEnable=vk.VK_TRUE,
            maxAnisotropy=self._device.physical_device_properties.limits.maxSamplerAnisotropy,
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
        self._texture_sampler = sampler
        self._gpu_objects.add(
            sampler, lambda handle: self._device.device.vkDestroySampler(handle, None)
        )

    @property
    def image_view(self) -> vk.VkImageView:
        """The GPU image view bound to the texture."""
        return self._texture_image_view

    @property
    def sampler(self) -> vk.VkSampler:
        """The GPU sampler for the texture."""
        return self._texture_sampler

    @override
    def close(self) -> None:
        """Release the GPU resources owned by this texture."""
        self._gpu_objects.close()
