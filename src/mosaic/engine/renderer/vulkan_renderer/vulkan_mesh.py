"""Vulkan GPU resources for API-agnostic meshes."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, override

import numpy as np
import vulkan_py as vk

from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.memory import create_and_fill_gpu_buffer

if TYPE_CHECKING:
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.renderer.assets.mesh import Mesh

# Vertex input descriptions matching the layout _pack_vertices packs below
# (12 floats per vertex: position, normal, uv, tangent; stride 48 bytes).
# Locations are pos=0, normal=1, uv=2, tangent=3 (w = handedness sign) —
# the vertex shader's VSInput must declare the same. Passes that draw a
# VulkanMesh pass these to create_graphics_pipeline so the pipeline
# description and the vertex packing stay in sync.
MESH_VERTEX_BINDINGS: tuple[vk.VkVertexInputBindingDescription, ...] = (
    vk.VkVertexInputBindingDescription(
        binding=0,
        stride=48,  # ((3 + 3 + 2 + 4) floats) * 4 bytes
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
    # the tangent's w component is the UV handedness sign (PBR_PLAN.md §4):
    # the fragment stage needs it to keep the frame correct on mirrored UVs
    vk.VkVertexInputAttributeDescription(
        location=3, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32B32A32_SFLOAT, offset=36
    ),
)


# epsilon gates in the tangent math: below these, a UV area or a tangent
# length counts as degenerate (a triangle maps to no UV area / a frame that
# cannot be normalized)
_UV_AREA_EPS = 1e-12
_TANGENT_LENGTH_EPS = 1e-6


def _compute_tangents(
    pos: np.ndarray, normal: np.ndarray, uv: np.ndarray, tri: np.ndarray
) -> np.ndarray:
    """
    Area-weighted tangent frame per vertex as float4 (xyz + handedness w).

    The classic accumulation (PBR_PLAN.md §4): every triangle contributes a
    tangent and bitangent scaled by the inverse of its UV-space Jacobian —
    the cross products make that naturally area-weighted — and the
    contributions sum per vertex. The accumulated tangent is then
    orthogonalized against the normal (Gram-Schmidt) and normalized; w is
    the handedness sign of the bitangent side, which is what keeps the
    frame correct on mirrored UVs.

    Degenerate inputs (a triangle with no UV area contributes nothing) fall
    back at the end to any vector orthogonal to the normal, so every vertex
    always gets a usable frame.
    """
    t0, t1, t2 = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    e1 = pos[tri[:, 1]] - pos[tri[:, 0]]
    e2 = pos[tri[:, 2]] - pos[tri[:, 0]]
    du1 = t1 - t0
    du2 = t2 - t0

    # UV-space Jacobian determinant; zero for a triangle that maps to no UV
    # area (degenerate mapping) — those contribute nothing
    uv_area = du1[:, 0] * du2[:, 1] - du2[:, 0] * du1[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_area = np.where(np.abs(uv_area) > _UV_AREA_EPS, 1.0 / uv_area, 0.0)

    # per-triangle tangent/bitangent; the cross products carry the area, so
    # summing per vertex is the area-weighted accumulation
    tri_tangent = (e1 * du2[:, 1, None] - e2 * du1[:, 1, None]) * inv_area[:, None]
    tri_bitangent = (e2 * du1[:, 0, None] - e1 * du2[:, 0, None]) * inv_area[:, None]

    tangent = np.zeros_like(pos)
    bitangent = np.zeros_like(pos)
    for corner in range(3):
        # add.at is the accumulating scatter — repeated indices add up
        np.add.at(tangent, tri[:, corner], tri_tangent)
        np.add.at(bitangent, tri[:, corner], tri_bitangent)

    # Gram-Schmidt: strip the normal component, then normalize. A vertex
    # whose every triangle had degenerate UVs ends up with a zero tangent;
    # it gets the world axis least aligned with its normal, crossed into
    # the normal — any orthogonal direction will do until a normal map
    # actually consumes the frame
    tangent -= normal * np.sum(normal * tangent, axis=1, keepdims=True)
    length = np.linalg.norm(tangent, axis=1)
    degenerate = length < _TANGENT_LENGTH_EPS
    if degenerate.any():
        fallback_axis = np.eye(3, dtype=np.float32)[np.argmin(np.abs(normal[degenerate]), axis=1)]
        tangent[degenerate] = np.cross(normal[degenerate], fallback_axis)
        length[degenerate] = np.linalg.norm(tangent[degenerate], axis=1)
    tangent /= length[:, None]

    # handedness: the side of the surface the UVs wind toward; zero (fully
    # cancelled accumulation) takes the +1 convention
    handedness = np.sign(np.sum(np.cross(normal, tangent) * bitangent, axis=1))
    handedness = np.where(handedness == 0.0, 1.0, handedness)

    return np.hstack((tangent, handedness[:, None]))


def _pack_vertices(mesh: Mesh) -> bytes:
    """
    Pack a Mesh into the interleaved GPU vertex layout (12 floats each).

    One-time CPU cost per unique mesh at upload: positions, normals and UVs
    convert to arrays once, then the tangent frame is computed from them
    (see _compute_tangents) and all four attributes are packed back to back
    — contiguous C order, which on this platform is exactly the little-
    endian "<12f" the old per-vertex struct.pack produced.
    """
    vertices = mesh.vertices
    pos = np.array([[v.pos.x, v.pos.y, v.pos.z] for v in vertices], dtype=np.float32)
    normal = np.array([[v.normal.x, v.normal.y, v.normal.z] for v in vertices], dtype=np.float32)
    uv = np.array([[v.uv.x, v.uv.y] for v in vertices], dtype=np.float32)
    tri = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)

    packed = np.empty((len(vertices), 12), dtype=np.float32)
    packed[:, 0:3] = pos
    packed[:, 3:6] = normal
    packed[:, 6:8] = uv
    packed[:, 8:12] = _compute_tangents(pos, normal, uv, tri)
    return packed.tobytes()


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
        # 12 floats per vertex (position, normal, uv, tangent), matching the
        # vertex input description of the graphics pipeline (stride 48)
        packed_vertices = _pack_vertices(mesh)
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
