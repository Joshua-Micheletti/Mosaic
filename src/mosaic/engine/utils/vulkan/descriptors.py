"""
Descriptor pool and set allocation helpers.

Pool creation and per-image set allocation were duplicated between the
render passes (each pass hand-rolled the same create-pool / allocate-sets
sequence around its own pool sizing). Both now live here so the pool
architecture is auditable in one place as new binding types are added;
the passes keep ownership of their *layouts* (which encode their shader's
binding declarations) and of the write batches that feed the sets.
"""

from __future__ import annotations

from ctypes import byref
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check

if TYPE_CHECKING:
    from _ctypes import Array
    from collections.abc import Sequence

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects


def create_descriptor_pool(
    device: VulkanDevice,
    gpu_objects: GpuObjects,
    set_count: int,
    pool_sizes: Sequence[tuple[vk.VkDescriptorType, int]],
) -> vk.VkDescriptorPool:
    """
    Create a descriptor pool sized for `set_count` sets.

    Each pass sizes the pool from its own layout (one entry per descriptor
    type it writes); the helper only owns the mechanics that were identical
    everywhere: the FREE_DESCRIPTOR_SET_BIT flag (so individual sets can be
    freed later if a pass ever needs to release one before the pool goes
    away) and the bag registration that destroys the pool on close().

    Args:
        device: The Vulkan device.
        gpu_objects: The caller's handle bag; the pool is registered here.
        set_count: Maximum number of sets allocated from the pool.
        pool_sizes: (descriptor type, total count) pairs — the per-pool
            capacity of each descriptor type the pass writes.

    Returns:
        VkDescriptorPool: The created pool.

    """
    size_array = (vk.VkDescriptorPoolSize * len(pool_sizes))(
        *(
            vk.VkDescriptorPoolSize(type=descriptor_type, descriptorCount=count)
            for descriptor_type, count in pool_sizes
        )
    )

    pool_info = vk.VkDescriptorPoolCreateInfo(
        flags=vk.VkDescriptorPoolCreateFlagBits.VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        maxSets=set_count,
        poolSizeCount=len(pool_sizes),
        pPoolSizes=size_array,
    )

    pool = vk.VkDescriptorPool()
    check(
        device.device.vkCreateDescriptorPool(pool_info, None, byref(pool)),
        "vkCreateDescriptorPool",
    )
    gpu_objects.add(pool, lambda handle: device.device.vkDestroyDescriptorPool(handle, None))
    return pool


def allocate_descriptor_sets(
    device: VulkanDevice,
    pool: vk.VkDescriptorPool,
    layout: vk.VkDescriptorSetLayout,
    count: int,
) -> list[vk.VkDescriptorSet]:
    """
    Allocate `count` descriptor sets of one layout out of `pool`.

    The sets are not registered in the bag: freeing the pool releases them
    all (the Vulkan spec makes a pool's lifetime contain its sets'
    lifetimes). The caller fills them with its own writes afterwards.

    Args:
        device: The Vulkan device.
        pool: The pool to allocate from.
        layout: The (single) set layout every allocated set uses.
        count: Number of sets to allocate.

    Returns:
        list[VkDescriptorSet]: The allocated sets, in allocation order.

    """
    layouts = (vk.VkDescriptorSetLayout * count)(*([layout] * count))

    alloc_info = vk.VkDescriptorSetAllocateInfo(
        descriptorPool=pool,
        descriptorSetCount=count,
        pSetLayouts=layouts,
    )

    descriptor_sets: Array[vk.VkDescriptorSet] = (vk.VkDescriptorSet * count)()
    check(
        device.device.vkAllocateDescriptorSets(alloc_info, descriptor_sets),
        "vkAllocateDescriptorSets",
    )
    return list(descriptor_sets)
