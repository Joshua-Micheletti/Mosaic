"""Vulkan memory utilities."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import Array, byref, c_void_p
from functools import partial
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects


def find_memory_type(
    type_filter: int,
    properties: int,
    memory_properties: vk.VkPhysicalDeviceMemoryProperties,
) -> int:
    """Find a physical-device memory type matching the filter and required properties."""
    for index in range(memory_properties.memoryTypeCount):
        # type_filter is a bitmask: bit i set means memory type i can be used
        # for the resource; the type must also offer *all* the requested
        # property flags (hence the & properties == properties check)
        if (type_filter & (1 << index)) and (
            memory_properties.memoryTypes[index].propertyFlags & properties
        ) == properties:
            return index

    error = "failed to find suitable memory type!"
    raise RuntimeError(error)


def allocate_memory(
    device: VulkanDevice,
    requirements: vk.VkMemoryRequirements,
    properties: int,
) -> vk.VkDeviceMemory:
    """
    Allocate device memory for a resource from its memory requirements.

    The allocate tail every creating helper ends with — requirements →
    find a suitable memory type → VkMemoryAllocateInfo → vkAllocateMemory →
    check — was hand-copied per resource type. Binding the memory to its
    resource (vkBindBufferMemory / vkBindImageMemory) stays with the
    caller, as does registering the handles with the caller's GpuObjects bag.

    Args:
        device (VulkanDevice): Vulkan device
        requirements (vk.VkMemoryRequirements): Memory requirements of the
            resource this memory is for
        properties (int): Vulkan memory property flags the allocation must
            offer (e.g. DEVICE_LOCAL, or HOST_VISIBLE | HOST_COHERENT)

    Returns:
        vk.VkDeviceMemory: The allocated memory, not yet bound to a resource

    """
    allocation_info = vk.VkMemoryAllocateInfo(
        allocationSize=requirements.size,
        memoryTypeIndex=find_memory_type(
            type_filter=requirements.memoryTypeBits,
            properties=properties,
            memory_properties=device.memory_properties,
        ),
    )

    memory = vk.VkDeviceMemory()
    check(
        device.device.vkAllocateMemory(allocation_info, None, byref(memory)),
        "vkAllocateMemory",
    )

    return memory


def create_and_fill_gpu_buffer(
    data: bytes, device: VulkanDevice, usage: int, command_pool: vk.VkCommandPool
) -> tuple[vk.VkBuffer, vk.VkDeviceMemory]:
    """
    Create and fill a GPU ready buffer.

    Args:
        data (bytes): Data to load in the buffer
        device (VulkanDevice): Vulkan device for sending operations
        usage (int): vk.VkBufferUsageFlagBits enumerator
        command_pool (vk.VkCommandPool): Command pool to queue the command for copying data

    Returns:
        tuple[vk.VkBuffer, vk.VkDeviceMemory]: The buffer and memory created

    """
    # the staging buffer only has to live long enough for the copy below;
    # the context manager destroys it even if anything in between raises
    with staging_buffer(
        device,
        len(data),
        vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    ) as (staging, staging_memory):
        # load the data to the staging buffer CPU wise
        load_data_to_buffer(data, device, staging_memory)

        # create the GPU-side buffer, optimized for the GPU and invisible to the CPU
        (buffer, buffer_memory) = create_buffer(
            data_length=len(data),
            device=device,
            usage=usage | vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )

        # copy the data from the CPU buffer to the GPU buffer
        copy_buffer(
            source=staging,
            destination=buffer,
            size=len(data),
            device=device,
            command_pool=command_pool,
        )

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
        sharingMode=vk.VkSharingMode.VK_SHARING_MODE_EXCLUSIVE,
    )

    buffer = vk.VkBuffer()
    check(
        device.device.vkCreateBuffer(buffer_info, None, byref(buffer)),
        "vkCreateBuffer",
    )

    memory_requirements = vk.VkMemoryRequirements()

    device.device.vkGetBufferMemoryRequirements(buffer, byref(memory_requirements))

    buffer_memory = allocate_memory(device, memory_requirements, properties)

    check(
        device.device.vkBindBufferMemory(
            buffer,
            buffer_memory,
            0,
        ),
        "vkBindBufferMemory",
    )

    return (buffer, buffer_memory)


@contextmanager
def staging_buffer(
    device: VulkanDevice,
    length: int,
    usage: int,
) -> Generator[tuple[vk.VkBuffer, vk.VkDeviceMemory]]:
    """
    Create a host-visible staging buffer, yield it, and always destroy it.

    Feeding CPU data to the GPU needs a temporary host-visible buffer that
    only lives as long as the copy out of it. Hand-copying the
    create + load + copy + destroy pattern leaks the buffer and its memory
    whenever anything between creation and destruction raises; the
    context manager runs the destroy on every exit path, exception
    included.

    The caller loads its data through ``load_data_to_buffer`` and reads
    the buffer through commands flagged with ``usage`` before the block
    ends (the copy helpers wait for the GPU, so nothing is still reading
    the staging memory when the block exits).

    Args:
        device (VulkanDevice): Vulkan device
        length (int): Buffer size in bytes
        usage (int): Vulkan buffer usage flags — TRANSFER_SRC for upload
            paths, TRANSFER_DST for a future readback path

    Yields:
        tuple[vk.VkBuffer, vk.VkDeviceMemory]: The staging buffer and its
            memory, valid only until the with-block ends

    """
    (buffer, buffer_memory) = create_buffer(
        data_length=length,
        device=device,
        usage=usage,
        properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )

    try:
        yield (buffer, buffer_memory)
    finally:
        # unmap is not needed: load_data_to_buffer() maps and unmaps itself
        device.device.vkDestroyBuffer(buffer, None)
        device.device.vkFreeMemory(buffer_memory, None)


def create_mapped_ubo(
    data_length: int,
    device: VulkanDevice,
) -> tuple[vk.VkBuffer, vk.VkDeviceMemory, c_void_p]:
    """
    Create a host-visible, host-coherent uniform buffer and map it.

    The one UBO pattern both render passes follow: a per-swapchain-image
    buffer the CPU writes through every frame. Returns the buffer, its
    memory and the mapped pointer. Ownership stays with the caller — it
    registers the buffer with its GpuObjects bag and pairs the memory
    with unmap_and_free_memory() as the destroy callback.

    Args:
        data_length (int): Buffer size in bytes
        device (VulkanDevice): Vulkan Device

    Returns:
        tuple[vk.VkBuffer, vk.VkDeviceMemory, c_void_p]: Buffer, its memory,
            and the mapped pointer (write through it until unmap)

    """
    (buffer, buffer_memory) = create_buffer(
        data_length=data_length,
        device=device,
        usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )

    # map once at creation: the whole buffer stays mapped for the pass's
    # lifetime and the CPU writes through the returned pointer
    mapped = c_void_p()
    check(
        device.device.vkMapMemory(buffer_memory, 0, data_length, 0, byref(mapped)),
        "vkMapMemory",
    )

    return (buffer, buffer_memory, mapped)


def unmap_and_free_memory(device: VulkanDevice, memory: vk.VkDeviceMemory) -> None:
    """
    Unmap mapped memory, then release it (the order Vulkan requires).

    The GpuObjects destroy callback for memory allocated with vkMapMemory
    (the mapped UBO buffers): pairing map/unmap with free in one function
    keeps the ordering rule in a single place.
    """
    device.device.vkUnmapMemory(memory)
    device.device.vkFreeMemory(memory, None)


def create_mapped_ubo_ring(
    device: VulkanDevice,
    bag: GpuObjects,
    size: int,
    count: int,
) -> tuple[list[vk.VkBuffer], list[c_void_p]]:
    """
    Create `count` mapped UBO buffers owned by the caller's bag.

    The per-swapchain-image UBO pattern every pass follows (entity, camera,
    lights, sky): one buffer per image so the CPU can write the acquired
    image's buffer while older frames are still in flight. Registration is
    part of creation — each buffer gets a destroy callback, each memory a
    unmap-before-free callback — so no pass can forget to own them.

    Args:
        device (VulkanDevice): Vulkan device
        bag (GpuObjects): The owner's handle bag the buffers are registered
            with for destruction
        size (int): Size of each buffer in bytes
        count (int): Number of buffers (the swapchain's image count)

    Returns:
        tuple[list[vk.VkBuffer], list[c_void_p]]: The buffers and their
            mapped pointers, both in the same order

    """
    buffers: list[vk.VkBuffer] = []
    mapped_pointers: list[c_void_p] = []

    for _ in range(count):
        (buffer, buffer_memory, mapped) = create_mapped_ubo(size, device)

        buffers.append(buffer)
        mapped_pointers.append(mapped)

        # the memory entry unmaps before freeing, since mapped memory must
        # not be freed while mapped
        bag.add(buffer, lambda handle: device.device.vkDestroyBuffer(handle, None))
        bag.add(buffer_memory, partial(unmap_and_free_memory, device))

    return (buffers, mapped_pointers)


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
    from one buffer to the other, submitting the work to the GPU and cleaning
    up afterwards.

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
