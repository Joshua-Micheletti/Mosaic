"""Vulkan GPU resources for API-agnostic meshes."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, override

import vulkan_py as vk

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.memory import create_and_fill_gpu_buffer

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.renderer.assets.mesh import Mesh

# Vertex input descriptions matching the layout VulkanMesh packs below
# (8 floats per vertex: position, normal, uv; stride 32 bytes). Locations
# are pos=0, normal=1, uv=2 — the vertex shader's VSInput must declare the
# same. Passes that draw a VulkanMesh pass these to create_graphics_pipeline
# so the pipeline description and the vertex packing stay in sync.
MESH_VERTEX_BINDINGS: tuple[vk.VkVertexInputBindingDescription, ...] = (
    vk.VkVertexInputBindingDescription(
        binding=0,
        stride=32,  # ((3 + 3 + 2) floats) * 4 bytes
        # specify if the data should change per vertex or per instance
        inputRate=vk.VkVertexInputRate.VK_VERTEX_INPUT_RATE_VERTEX,
    ),
)

MESH_VERTEX_ATTRIBUTES: tuple[vk.VkVertexInputAttributeDescription, ...] = (
    vk.VkVertexInputAttributeDescription(
        location=0, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32B32_SFLOAT, offset=0
    ),
    vk.VkVertexInputAttributeDescription(
        location=1, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32B32_SFLOAT, offset=12
    ),
    vk.VkVertexInputAttributeDescription(
        location=2, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32_SFLOAT, offset=24
    ),
)


class VulkanMesh(Closable):
    """Uploads a CPU-side Mesh to the GPU and owns its Vulkan buffers."""

    _device: VulkanDevice
    _gpu_objects: GpuObjects
    _vertex_buffer: vk.VkBuffer
    _vertex_buffer_memory: vk.VkDeviceMemory
    _index_buffer: vk.VkBuffer
    _index_buffer_memory: vk.VkDeviceMemory
    _index_count: int

    def __init__(
        self,
        device: VulkanDevice,
        command_pool: vk.VkCommandPool,
        mesh: Mesh,
    ) -> None:
        self._device = device
        self._index_count = len(mesh.indices)

        # every GPU handle this class creates is registered here, so close()
        # can destroy them all in the safe order without a hand-written list
        self._gpu_objects = GpuObjects(device.device)

        # pack the vertices in a byte configuration that is useful by the GPU:
        # 8 floats per vertex (position, normal, uv), matching the vertex input
        # description of the graphics pipeline (stride 32)
        packed_vertices = b"".join(
            struct.pack("<8f", *vertex.pos, *vertex.normal, *vertex.uv) for vertex in mesh.vertices
        )
        packed_indices = struct.pack(f"<{self._index_count}I", *mesh.indices)

        # create the vertex buffer that is optimized for the GPU and invisible by the CPU
        (self._vertex_buffer, self._vertex_buffer_memory) = create_and_fill_gpu_buffer(
            packed_vertices,
            device,
            vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            command_pool,
        )
        # the bag destroys the buffer before freeing the memory behind it
        self._gpu_objects.add_buffer(self._vertex_buffer, self._vertex_buffer_memory)

        # create the index buffer that is optimized for the GPU and invisible by the CPU
        (self._index_buffer, self._index_buffer_memory) = create_and_fill_gpu_buffer(
            packed_indices,
            device,
            vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            command_pool,
        )
        self._gpu_objects.add_buffer(self._index_buffer, self._index_buffer_memory)

    @property
    def vertex_buffer(self) -> vk.VkBuffer:
        """The GPU vertex buffer."""
        return self._vertex_buffer

    @property
    def index_buffer(self) -> vk.VkBuffer:
        """The GPU index buffer."""
        return self._index_buffer

    @property
    def index_count(self) -> int:
        """Number of indices in the index buffer."""
        return self._index_count

    @override
    def close(self) -> None:
        """Release the GPU resources owned by this mesh."""
        self._gpu_objects.close()
