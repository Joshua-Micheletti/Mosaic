"""Vulkan memory utilities."""

import ctypes
from ctypes import Array, byref, c_void_p
from dataclasses import dataclass
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

if TYPE_CHECKING:
    import glm

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice


@dataclass(eq=False)
class Vertex:
    """Vertex dataclass."""

    pos: glm.vec3
    color: glm.vec3
    uv: glm.vec2

    def _key(self) -> tuple[float, ...]:
        return tuple(
            float(component) for vector in (self.pos, self.color, self.uv) for component in vector
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vertex) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


def find_memory_type(
    type_filter: int,
    properties: int,
    memory_properties: vk.VkPhysicalDeviceMemoryProperties,
) -> int:
    """Find a physical-device memory type matching the filter and required properties."""
    for index in range(memory_properties.memoryTypeCount):
        if (type_filter & (1 << index)) and (
            memory_properties.memoryTypes[index].propertyFlags & properties
        ) == properties:
            return index

    error = "failed to find suitable memory type!"
    raise RuntimeError(error)


def create_and_fill_gpu_buffer(
    data: bytes, device: VulkanDevice, usage: int, command_pool: vk.VkCommandPool
) -> tuple[vk.VkBuffer, vk.VkDeviceMemory]:
    """
    Create and fill a GPU ready buffer.

    Args:
        data (Any): Data to load in the buffer
        device (VulkanDevice): Vulkan device for sending operations
        usage (int): vk.VkBufferUsageFlagBits enumerator
        command_pool (vk.VkCommandPool): Command pool to queue the command for copying data

    Returns:
        tuple[vk.VkBuffer, vk.VkDeviceMemory]: The buffer and memory created

    """
    # create a temporary staging buffer with memory that is visibile by the CPU
    (staging_buffer, staging_buffer_memory) = create_buffer(
        data_length=len(data),
        device=device,
        usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )

    # load the data to the staging buffer CPU wise
    load_data_to_buffer(data, device, staging_buffer_memory)

    # create the vertex buffer that is optimized for the GPU and invisible by the CPU
    (buffer, buffer_memory) = create_buffer(
        data_length=len(data),
        device=device,
        usage=usage | vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    )

    # copy the data from the CPU buffer to the GPU buffer
    copy_buffer(
        source=staging_buffer,
        destination=buffer,
        size=len(data),
        device=device,
        command_pool=command_pool,
    )

    # destroy the temporary staging buffer
    device.device.vkDestroyBuffer(staging_buffer, None)
    device.device.vkFreeMemory(staging_buffer_memory, None)

    return (buffer, buffer_memory)


def create_buffer(
    data_length: int,
    device: VulkanDevice,
    usage: int,
    properties: int,
) -> tuple[vk.VkBuffer, vk.VkDeviceMemory]:
    """
    Create a buffer with the specified flags.

    Args:
        data_length (int): Length of the data to allocate the buffer memory
        device (VulkanDevice): Vulkan Device
        usage (int): Vulkan buffer usage flags
        properties (int): Vulkan buffer properties flags

    Returns:
        tuple[vk.VkBuffer, vk.VkDeviceMemory]: The created buffer and corresponding memory

    """
    buffer_info = vk.VkBufferCreateInfo(
        size=data_length,
        usage=usage,
        # usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        sharingMode=vk.VkSharingMode.VK_SHARING_MODE_EXCLUSIVE,
    )

    buffer = vk.VkBuffer()
    check(
        device.device.vkCreateBuffer(buffer_info, None, byref(buffer)),
        "vkCreateBuffer",
    )

    memory_requirements = vk.VkMemoryRequirements()

    device.device.vkGetBufferMemoryRequirements(buffer, byref(memory_requirements))

    memory_properties = device.memory_properties

    memory_allocate_info = vk.VkMemoryAllocateInfo(
        allocationSize=memory_requirements.size,
        memoryTypeIndex=find_memory_type(
            type_filter=memory_requirements.memoryTypeBits,
            properties=properties,
            # properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            #| vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            memory_properties=memory_properties,
        ),
    )

    buffer_memory = vk.VkDeviceMemory()
    check(
        device.device.vkAllocateMemory(
            memory_allocate_info,
            None,
            byref(buffer_memory),
        ),
        "vkAllocateMemory",
    )

    check(
        device.device.vkBindBufferMemory(
            buffer,
            buffer_memory,
            0,
        ),
        "vkBindBufferMemory",
    )

    return (buffer, buffer_memory)


def load_data_to_buffer(
    data: bytes, device: VulkanDevice, buffer_memory: vk.VkDeviceMemory
) -> None:
    """
    Load bytes in a CPU visible buffer.

    Args:
        data (bytes): Data to load
        device (VulkanDevice): Vulkan device
        buffer_memory (vk.VkDeviceMemory): Memory area to load the data into

    """
    mapped = c_void_p()
    size = len(data)

    check(
        device.device.vkMapMemory(buffer_memory, 0, size, 0, byref(mapped)),
        "vkMapMemory",
    )

    ctypes.memmove(mapped, data, size)
    device.device.vkUnmapMemory(buffer_memory)


def copy_buffer(
    source: vk.VkBuffer,
    destination: vk.VkBuffer,
    size: int,
    device: VulkanDevice,
    command_pool: vk.VkCommandPool,
) -> None:
    """
    Copy the bytes from a source buffer to a destination buffer.

    Works by creating a command buffer with the operation of copying the data
    from one buffer to the other, submitting the work to the GPU and cleaning up

    Args:
        source (vk.VkBuffer): Source buffer.
        destination (vk.VkBuffer): Destination buffer.
        size (int): Size of the data to move.
        device (VulkanDevice): Vulkan Device.
        command_pool (vk.VkCommandPool): Command Pool.

    """
    # define the region of data to copy
    copy_region = vk.VkBufferCopy(
        srcOffset=0,
        dstOffset=0,
        size=size,
    )
    copy_regions = (vk.VkBufferCopy * 1)(copy_region)

    command_buffers = begin_single_time_commands(command_pool, device)

    # send the command to copy the data between buffers
    device.device.vkCmdCopyBuffer(
        command_buffers[0],
        source,
        destination,
        1,
        copy_regions,
    )

    end_single_time_commands(command_buffers, device, command_pool)


def copy_buffer_to_image(
    device: VulkanDevice,
    command_pool: vk.VkCommandPool,
    buffer: vk.VkBuffer,
    image: vk.VkImage,
    width: int,
    height: int,
    mip_levels: int = 1,
    transition_to_shader_read: bool = True,
) -> None:
    """
    Copy buffer data to an image object.

    Args:
        device (VulkanDevice): High level vulkan device object.
        command_pool (vk.VkCommandPool): Pool of commands for submitting work.
        buffer (vk.VkBuffer): Buffer with the data to copy from.
        image (vk.VkImage): Image object to copy the data into.
        width (int): Width of the region to cover.
        height (int): Height of the region to cover.
        mip_levels (int): Number of mipmaps to generate.
        transition_to_shader_read (bool): Whether to transition the image after copying.

    """
    # create an object that represents the region of data to cover
    region = vk.VkBufferImageCopy(
        bufferOffset=0,
        bufferRowLength=0,
        bufferImageHeight=0,
        imageSubresource=vk.VkImageSubresourceLayers(
            aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel=0,
            baseArrayLayer=0,
            layerCount=1,
        ),
        imageOffset=vk.VkOffset3D(x=0, y=0, z=0),
        imageExtent=vk.VkExtent3D(width=width, height=height, depth=1),
    )

    # get the command buffers after initializing them
    command_buffers = begin_single_time_commands(command_pool, device)

    # transition the image layout from undefined to TRANSFER DESTINATION
    transition_image_layout(
        device=device.device,
        command_buffer=command_buffers[0],
        image=image,
        transition=ImageLayoutTransition(
            old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
            new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
            dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
            src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
            dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        ),
        mip_levels=mip_levels,
    )
    # send the command to copy the data between buffers
    device.device.vkCmdCopyBufferToImage(
        command_buffers[0],
        buffer,
        image,
        vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        region,
    )

    if transition_to_shader_read:
        transition_image_layout(
            device=device.device,
            command_buffer=command_buffers[0],
            image=image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_SHADER_READ_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            ),
            mip_levels=mip_levels,
        )

    # submit the work to be executed by the GPU
    end_single_time_commands(command_buffers, device, command_pool)


def begin_single_time_commands(
    command_pool: vk.VkCommandPool, device: VulkanDevice
) -> Array[vk.VkCommandBuffer]:
    """
    Initialize the command buffers to write commands into and later execute.

    Args:
        command_pool (vk.VkCommandPool): Pool of command buffers to create the command buffer from.
        device (VulkanDevice): High level vulkan device object.

    Returns:
        Array[vk.VkCommandBuffer]: Array of created command buffers to fill with instructions.

    """
    # allocate a command buffer for the moving operation
    allocate_info = vk.VkCommandBufferAllocateInfo(
        commandPool=command_pool,
        level=vk.VkCommandBufferLevel.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount=1,
    )
    command_buffers = (vk.VkCommandBuffer * 1)()
    check(
        device.device.vkAllocateCommandBuffers(allocate_info, command_buffers),
        "vkAllocateCommandBuffers",
    )
    command_buffer = command_buffers[0]

    # define the command buffer to be a one time use
    begin_info = vk.VkCommandBufferBeginInfo(
        flags=vk.VkCommandBufferUsageFlagBits.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    )

    check(
        device.device.vkBeginCommandBuffer(command_buffer, begin_info),
        "vkBeginCommandBuffer",
    )

    return command_buffers


def end_single_time_commands(
    command_buffers: Array[vk.VkCommandBuffer], device: VulkanDevice, command_pool: vk.VkCommandPool
) -> None:
    """
    Finish writing commands to the command buffer and submit the work to the GPU.

    Args:
        command_buffers (Array[vk.VkCommandBuffer]): Command buffers to execute.
        device (VulkanDevice): High level vulkan device object.
        command_pool (vk.VkCommandPool): Command pool that the command buffers created from.

    """
    # end the operations in the command buffer
    check(
        device.device.vkEndCommandBuffer(command_buffers[0]),
        "vkEndCommandBuffer",
    )

    # submit the request of the command buffer to the graphics_queue
    submit_info = vk.VkSubmitInfo(
        commandBufferCount=1,
        pCommandBuffers=command_buffers,
    )

    check(
        device.device.vkQueueSubmit(
            device.graphics_queue,
            1,
            byref(submit_info),
            vk.VkFence(0),
        ),
        "vkQueueSubmit",
    )

    # wait for the device to be idle and free the temporary command buffer
    device.device.vkQueueWaitIdle(device.graphics_queue)
    device.device.vkFreeCommandBuffers(command_pool, 1, command_buffers)
