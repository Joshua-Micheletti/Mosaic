"""Vulkan pass that owns and draws the starter triangle."""

from __future__ import annotations

import ctypes
import struct
import time
from ctypes import byref, c_int32, c_void_p, cast, pointer
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, override

import pywavefront
import vulkan_py as vk
from pyglm import glm

from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage
from mosaic.engine.utils.media.image.image import load_image
from mosaic.engine.utils.path_utils import important_directories
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.memory import (
    Vertex,
    create_and_fill_gpu_buffer,
    create_buffer,
)
from mosaic.engine.utils.vulkan.shader import load_shader_module
from mosaic.engine.utils.vulkan.texture import (
    ImageData,
    calculate_mip_levels,
    create_texture,
    create_texture_from_image,
)
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

if TYPE_CHECKING:
    from _ctypes import Array

    from PIL.Image import Image
    from pywavefront.material import Material
    from vulkan_py.handles import VkDescriptorSet

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain


@dataclass(slots=True)
class UniformBufferObject:
    """Basic UBO class."""

    model: glm.mat4
    view: glm.mat4
    proj: glm.mat4

    def to_bytes(self) -> bytes:
        """
        Pack the data from the dataclass into GPU readable bytes.

        Returns:
            bytes: Contiguous bytes representing the UBO data.

        """
        values = (
            float(matrix[column][row])
            for matrix in (self.model, self.view, self.proj)
            for column in range(4)
            for row in range(4)
        )
        return struct.pack("<48f", *values)


class TrianglePass(RenderStage):
    """Create the triangle's Vulkan resources and record its draw."""

    _pipeline_layout: vk.VkPipelineLayout
    _pipeline: vk.VkPipeline
    _viewport: vk.VkViewport
    _scissor: vk.VkRect2D
    _command_pool: vk.VkCommandPool
    _uniform_buffers: list[vk.VkBuffer]
    _uniform_buffers_memory: list[vk.VkDeviceMemory]
    _uniform_buffers_mapped: list[Any]
    _start_time: float
    _descriptor_pool: vk.VkDescriptorPool
    _descriptor_set_layout: vk.VkDescriptorSetLayout
    _texture_image: vk.VkImage
    _texture_image_memory: vk.VkDeviceMemory
    _texture_image_view: vk.VkImageView
    _texture_mip_levels: int
    _texture_sampler: vk.VkSampler
    _indices: list[int]
    _depth_image: vk.VkImage
    _depth_image_view: vk.VkImageView
    _depth_image_memory: vk.VkDeviceMemory
    _depth_format: vk.VkFormat

    def __init__(
        self, device: VulkanDevice, swapchain: VulkanSwapchain, command_pool: vk.VkCommandPool
    ) -> None:
        self._start_time = time.perf_counter()

        self._device = device
        self._swapchain = swapchain
        self._command_pool = command_pool
        self._create_depth_resources()
        self._create_descriptor_set_layout()
        self._create_texture_image()
        self._create_texture_sampler()
        self._load_model()
        self._create_graphics_pipeline()
        self._create_uniform_buffers()
        self._create_descriptor_pool()
        self._create_descriptor_sets()

    @override
    def record(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        # Before starting rendering, transition the swapchain image to ColorAttachmentOptimal
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=self._swapchain.swapchain_images[image_index],
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            ),
        )

        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=self._depth_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                | vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                | vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            ),
            image_aspect=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_DEPTH_BIT,
        )

        clear_value = vk.VkClearValue(color=vk.VkClearColorValue(float32=(0.01, 0.01, 0.02, 1.0)))
        clear_depth = vk.VkClearValue(
            depthStencil=vk.VkClearDepthStencilValue(depth=1.0, stencil=0)
        )

        rendering_attachment_info = vk.VkRenderingAttachmentInfo(
            imageView=self._swapchain.swapchain_image_views[image_index],
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            loadOp=vk.VkAttachmentLoadOp.VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp=vk.VkAttachmentStoreOp.VK_ATTACHMENT_STORE_OP_STORE,
            clearValue=clear_value,
        )

        depth_attachment_info = vk.VkRenderingAttachmentInfo(
            imageView=self._depth_image_view,
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            loadOp=vk.VkAttachmentLoadOp.VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp=vk.VkAttachmentStoreOp.VK_ATTACHMENT_STORE_OP_DONT_CARE,
            clearValue=clear_depth,
        )

        rendering_info = vk.VkRenderingInfo(
            renderArea=vk.VkRect2D(
                offset=vk.VkOffset2D(x=0, y=0), extent=self._swapchain.swapchain_extent
            ),
            layerCount=1,
            colorAttachmentCount=1,
            pColorAttachments=pointer(rendering_attachment_info),
            pDepthAttachment=pointer(depth_attachment_info),
        )

        # define the rendering commands
        self._device.device.vkCmdBeginRendering(command_buffer, rendering_info)

        # bind the graphics pipeline to the command buffer
        self._device.device.vkCmdBindPipeline(
            command_buffer,
            vk.VkPipelineBindPoint.VK_PIPELINE_BIND_POINT_GRAPHICS,
            self._pipeline,
        )

        vertex_buffers = (vk.VkBuffer * 1)(self._vertex_buffer)
        offsets = (ctypes.c_uint64 * 1)(0)

        self._device.device.vkCmdBindVertexBuffers(
            command_buffer,
            0,  # first binding
            1,  # number of buffers
            vertex_buffers,
            offsets,
        )

        self._device.device.vkCmdBindIndexBuffer(
            command_buffer, self._index_buffer, 0, vk.VkIndexType.VK_INDEX_TYPE_UINT32
        )

        # set the dynamic states for the pipeline
        self._device.device.vkCmdSetViewport(command_buffer, 0, 1, pointer(self._viewport))
        self._device.device.vkCmdSetScissor(command_buffer, 0, 1, pointer(self._scissor))

        descriptor_sets: Array[VkDescriptorSet] = (vk.VkDescriptorSet * 1)(
            self._descriptor_sets[image_index]
        )

        self._device.device.vkCmdBindDescriptorSets(
            command_buffer,
            vk.VkPipelineBindPoint.VK_PIPELINE_BIND_POINT_GRAPHICS,
            self._pipeline_layout,
            0,  # firstSet
            1,  # descriptorSetCount
            descriptor_sets,
            0,  # dynamicOffsetCount
            None,  # pDynamicOffsets
        )

        # draw the triangle (3 vertices, 1 instance, first vertex = 0, first instance = 0)
        # self._device.device.vkCmdDraw(command_buffer, 3, 1, 0, 0)
        self._device.device.vkCmdDrawIndexed(
            command_buffer,
            len(self._indices),  # index count
            1,  # instance count
            0,  # first index
            0,  # vertex offset
            0,  # first instance
        )
        # finish the rendering commands
        self._device.device.vkCmdEndRendering(command_buffer)

        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=self._swapchain.swapchain_images[image_index],
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            ),
        )

    @override
    def update(self, image_index: int) -> None:
        elapsed_seconds = time.perf_counter() - self._start_time
        elapsed_seconds = 0

        ubo = UniformBufferObject(
            model=glm.rotate(
                glm.mat4(1.0), elapsed_seconds * glm.radians(90.0), glm.vec3(0.0, 0.0, 1.0)
            ),
            view=glm.lookAt(
                glm.vec3(2.0, 2.0, 2.0),
                glm.vec3(0.0, 0.0, 0.0),
                glm.vec3(0.0, 0.0, 1.0),
            ),
            proj=glm.perspectiveRH_ZO(
                glm.radians(45.0),
                # Use the live swapchain extent so the projection matches the
                # viewport on every resize (hardcoding 1280/720 distorts the
                # image whenever the window is not at that aspect ratio).
                self._swapchain.swapchain_extent.width / self._swapchain.swapchain_extent.height,
                0.1,
                10.0,
            ),
        )

        packed_ubo = ubo.to_bytes()

        # The backend hands us the acquired swapchain image index (not a frame
        # counter), and per-image UBOs/descriptor sets are indexed to match.
        ctypes.memmove(self._uniform_buffers_mapped[image_index], packed_ubo, len(packed_ubo))

    @override
    def resize(self, width: int = 0, height: int = 0) -> None:
        """
        Resize the triangle pass.

        Args:
            width (int, optional): Width of the rendering area.
                                   If left at 0, the swapchain extent is used.
            height (int, optional): Height of the rendering area.
                                    If left at 0, the swapchain extent is used.

        """
        # define the viewport, which represents the area of the framebuffer to render to
        # height is flipped to account for glm opengl convention
        self._viewport = vk.VkViewport(
            x=0.0,
            y=float(self._swapchain.swapchain_extent.height if height == 0 else height),
            width=float(self._swapchain.swapchain_extent.width if width == 0 else width),
            height=-float(self._swapchain.swapchain_extent.height if height == 0 else height),
            minDepth=0.0,
            maxDepth=1.0,
        )
        # define the scissor, which represents a filter on the area of the framebuffer to render to
        self._scissor = vk.VkRect2D(
            offset=vk.VkOffset2D(x=0, y=0),
            extent=vk.VkExtent2D(
                width=self._swapchain.swapchain_extent.width if width == 0 else width,
                height=self._swapchain.swapchain_extent.height if height == 0 else height,
            ),
        )

    @override
    def close(self) -> None:
        """Release resources owned by this pass."""
        self._device.device.vkDestroyBuffer(self._vertex_buffer, None)
        self._device.device.vkFreeMemory(self._vertex_buffer_memory, None)
        self._device.device.vkDestroyBuffer(self._index_buffer, None)
        self._device.device.vkFreeMemory(self._index_buffer_memory, None)
        self._device.device.vkDestroyImageView(self._texture_image_view, None)
        self._device.device.vkDestroyImage(self._texture_image, None)
        self._device.device.vkFreeMemory(self._texture_image_memory, None)
        self._device.device.vkDestroySampler(self._texture_sampler, None)
        self._device.device.vkDestroyImageView(self._depth_image_view, None)
        self._device.device.vkDestroyImage(self._depth_image, None)
        self._device.device.vkFreeMemory(self._depth_image_memory, None)
        for i in range(len(self._uniform_buffers_memory)):
            self._device.device.vkDestroyBuffer(self._uniform_buffers[i], None)
            self._device.device.vkFreeMemory(self._uniform_buffers_memory[i], None)
        self._device.device.vkDestroyPipeline(self._pipeline, None)
        self._device.device.vkDestroyPipelineLayout(self._pipeline_layout, None)
        self._device.device.vkDestroyDescriptorPool(self._descriptor_pool, None)
        self._device.device.vkDestroyDescriptorSetLayout(self._descriptor_set_layout, None)

    def _create_depth_resources(self) -> None:
        self._depth_format = self._device.find_supported_format(
            candidates=[
                vk.VkFormat.VK_FORMAT_D32_SFLOAT,
                vk.VkFormat.VK_FORMAT_D24_UNORM_S8_UINT,
                vk.VkFormat.VK_FORMAT_D32_SFLOAT_S8_UINT,
            ],
            tiling=vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
            features=vk.VkFormatFeatureFlagBits.VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
        )

        self._depth_image, self._depth_image_view, self._depth_image_memory = create_texture(
            self._device,
            self._swapchain.swapchain_extent.width,
            self._swapchain.swapchain_extent.height,
            vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
            vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            self._depth_format,
            vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_DEPTH_BIT,
        )

    def _create_descriptor_set_layout(self) -> None:
        ubo_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT,
        )

        texture_sampler_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=1,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        bindings = (vk.VkDescriptorSetLayoutBinding * 2)(
            ubo_layout_binding,
            texture_sampler_layout_binding,
        )

        ubo_layout_info = vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=len(bindings), pBindings=bindings
        )

        descriptor_set_layout = vk.VkDescriptorSetLayout()
        check(
            self._device.device.vkCreateDescriptorSetLayout(
                ubo_layout_info,
                None,
                byref(descriptor_set_layout),
            ),
            "vkCreateDescriptorSetLayout",
        )
        self._descriptor_set_layout = descriptor_set_layout

    def _create_texture_image(self) -> None:
        image: Image = load_image(
            image_path=important_directories["textures"] / "viking_room.png", mode="RGBA"
        )

        image_size: int = image.size[0] * image.size[1] * 4
        image_bytes = image.tobytes()
        image_width = image.size[0]
        image_height = image.size[1]
        image.close()

        mip_levels = calculate_mip_levels(image_width, image_height)
        self._texture_mip_levels = mip_levels

        self._texture_image, self._texture_image_view, self._texture_image_memory = (
            create_texture_from_image(
                device=self._device,
                command_pool=self._command_pool,
                tiling=vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
                usage=vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_SAMPLED_BIT,
                memory_properties=vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                image_format=vk.VkFormat.VK_FORMAT_R8G8B8A8_UNORM,
                image=ImageData(image_bytes, image_size, image_width, image_height),
                mip_levels=mip_levels,
            )
        )

    def _create_texture_sampler(self) -> None:

        sampler_info = vk.VkSamplerCreateInfo(
            magFilter=vk.VkFilter.VK_FILTER_LINEAR,
            minFilter=vk.VkFilter.VK_FILTER_LINEAR,
            mipmapMode=vk.VkSamplerMipmapMode.VK_SAMPLER_MIPMAP_MODE_LINEAR,
            mipLodBias=0.0,
            minLod=0.0,
            maxLod=float(self._texture_mip_levels - 1),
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

    def _load_model(self) -> None:
        scene = pywavefront.Wavefront(
            str(important_directories["models"] / "viking_room.obj"), create_materials=True
        )

        components = {"T2F": 2, "C3F": 3, "N3F": 3, "V3F": 3}

        vertices: list[Vertex] = []
        unique_vertices: dict[Vertex, int] = {}
        self._indices = []

        materials: dict[str, Material] = scene.materials

        for material in materials.values():
            fields = material.vertex_format.split("_")
            stride = sum(components[field] for field in fields)

            for start in range(0, len(material.vertices), stride):
                attributes = {}
                cursor = start

                for field in fields:
                    size = components[field]
                    attributes[field] = material.vertices[cursor : cursor + size]
                    cursor += size

                position = attributes["V3F"]
                color = attributes.get("C3F", (1.0, 1.0, 1.0))
                uv = attributes.get("T2F", (0.0, 0.0))

                vertex = Vertex(
                    glm.vec3(*position),
                    glm.vec3(*color),
                    glm.vec2(x=uv[0], y=1.0 - uv[1]),
                )
                vertex_index = unique_vertices.get(vertex)

                if vertex_index is None:
                    vertex_index = len(vertices)
                    unique_vertices[vertex] = vertex_index
                    vertices.append(vertex)

                self._indices.append(vertex_index)

        # pack the vertices in a byte configuration that is useful by the GPU
        packed_vertices = b"".join(
            struct.pack("<8f", *vertex.pos, *vertex.color, *vertex.uv) for vertex in vertices
        )
        packed_indices = struct.pack(f"<{len(self._indices)}I", *self._indices)

        # create the vertex buffer that is optimized for the GPU and invisible by the CPU
        (self._vertex_buffer, self._vertex_buffer_memory) = create_and_fill_gpu_buffer(
            packed_vertices,
            self._device,
            vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            self._command_pool,
        )

        # create the index buffer that is optimized for the GPU and invisible by the CPU
        (self._index_buffer, self._index_buffer_memory) = create_and_fill_gpu_buffer(
            packed_indices,
            self._device,
            vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            self._command_pool,
        )

    def _create_graphics_pipeline(self) -> None:
        # load the shaders (paths are package-relative, so the engine can be
        # launched from any working directory)
        shader_dir = important_directories["shaders"]
        vert_module = load_shader_module(self._device.device, shader_dir / "triangle.vert.spv")
        frag_module = load_shader_module(self._device.device, shader_dir / "triangle.frag.spv")

        # set the shaders in the pipeline stage
        vert_stage = vk.VkPipelineShaderStageCreateInfo(
            stage=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT,
            module=vert_module,
            pName=b"main",
        )
        frag_stage = vk.VkPipelineShaderStageCreateInfo(
            stage=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
            module=frag_module,
            pName=b"main",
        )

        # store the stages in an array for the pipeline creation info
        stages = (vk.VkPipelineShaderStageCreateInfo * 2)(vert_stage, frag_stage)

        binding = vk.VkVertexInputBindingDescription(
            binding=0,  # define the binding position
            stride=32,  # define the length of the single data ((3 + 3 + 2) * 4)
            # specify if the data should change per vertex or per instance
            inputRate=vk.VkVertexInputRate.VK_VERTEX_INPUT_RATE_VERTEX,
        )

        bindings = (vk.VkVertexInputBindingDescription * 1)(binding)

        attribute_pos = vk.VkVertexInputAttributeDescription(
            location=0, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32B32_SFLOAT, offset=0
        )

        attribute_col = vk.VkVertexInputAttributeDescription(
            location=1, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32B32_SFLOAT, offset=12
        )

        attribute_uv = vk.VkVertexInputAttributeDescription(
            location=2, binding=0, format=vk.VkFormat.VK_FORMAT_R32G32_SFLOAT, offset=24
        )

        attributes = (vk.VkVertexInputAttributeDescription * 3)(
            attribute_pos, attribute_col, attribute_uv
        )

        vertex_input = vk.VkPipelineVertexInputStateCreateInfo(
            vertexBindingDescriptionCount=len(bindings),
            pVertexBindingDescriptions=bindings,
            vertexAttributeDescriptionCount=len(attributes),
            pVertexAttributeDescriptions=attributes,
        )
        # define the metadata of the pipeline,
        # for example the primitive to use to render the vertices
        input_assembly = vk.VkPipelineInputAssemblyStateCreateInfo(
            topology=vk.VkPrimitiveTopology.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
        )
        # define the viewport, which represents the area of the framebuffer to render to
        # height is flipped to account for opengl convention
        self._viewport = vk.VkViewport(
            x=0.0,
            y=float(self._swapchain.swapchain_extent.height),
            width=float(self._swapchain.swapchain_extent.width),
            height=-float(self._swapchain.swapchain_extent.height),
            minDepth=0.0,
            maxDepth=1.0,
        )
        # define the scissor, which represents a filter on the area of the framebuffer to render to
        self._scissor = vk.VkRect2D(
            offset=vk.VkOffset2D(x=0, y=0),
            extent=self._swapchain.swapchain_extent,
        )

        # define the dynamic states for the pipeline
        # allowing the user to change these configurations at runtime
        # without recreating the pipeline
        dynamic_states = (c_int32 * 2)(
            vk.VkDynamicState.VK_DYNAMIC_STATE_VIEWPORT, vk.VkDynamicState.VK_DYNAMIC_STATE_SCISSOR
        )
        dynamic_state = vk.VkPipelineDynamicStateCreateInfo(
            dynamicStateCount=len(dynamic_states), pDynamicStates=dynamic_states
        )

        # create the viewport state (simple here cause of dynamic states)
        viewport_state = vk.VkPipelineViewportStateCreateInfo(viewportCount=1, scissorCount=1)

        # define the rasterizer, which converts the vertices into fragments
        rasterizer = vk.VkPipelineRasterizationStateCreateInfo(
            # define how the fragments are generated from the vertices
            polygonMode=vk.VkPolygonMode.VK_POLYGON_MODE_FILL,
            # clamp the depth values instead of discarding fragments outside the near/far planes
            depthClampEnable=vk.VK_FALSE,
            rasterizerDiscardEnable=vk.VK_FALSE,
            cullMode=vk.VkCullModeFlagBits.VK_CULL_MODE_BACK_BIT,
            frontFace=vk.VkFrontFace.VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depthBiasEnable=vk.VK_FALSE,
            lineWidth=1.0,
        )

        depth_stencil = vk.VkPipelineDepthStencilStateCreateInfo(
            depthTestEnable=vk.VK_TRUE,
            depthWriteEnable=vk.VK_TRUE,
            depthCompareOp=vk.VkCompareOp.VK_COMPARE_OP_LESS,
            depthBoundsTestEnable=vk.VK_FALSE,
            stencilTestEnable=vk.VK_FALSE,
        )

        # configure the pipeline to enable hardware multisampling,
        # which can help reduce aliasing artifacts
        multisample = vk.VkPipelineMultisampleStateCreateInfo(
            rasterizationSamples=vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT
        )

        # define how colors should be blended together when rendering to the framebuffer
        color_blend_attachment = vk.VkPipelineColorBlendAttachmentState(
            blendEnable=0,
            colorWriteMask=vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_R_BIT
            | vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_G_BIT
            | vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_B_BIT
            | vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_A_BIT,
        )
        color_blend = vk.VkPipelineColorBlendStateCreateInfo(
            attachmentCount=1,
            pAttachments=pointer(color_blend_attachment),
        )

        # create the pipeline layout,
        # which defines the interface between the shader stages and the application
        # (uniforms)
        pipeline_layout_info = vk.VkPipelineLayoutCreateInfo(
            setLayoutCount=1,
            pSetLayouts=pointer(self._descriptor_set_layout),
            pushConstantRangeCount=0,
        )

        pipeline_layout = vk.VkPipelineLayout()
        check(
            self._device.device.vkCreatePipelineLayout(
                pipeline_layout_info,
                None,
                byref(pipeline_layout),
            ),
            "vkCreatePipelineLayout",
        )
        self._pipeline_layout = pipeline_layout

        color_formats = (c_int32 * 1)(self._swapchain.swapchain_format)
        # create the metadata for the pipeline for dynamic rendering
        pipeline_rendering_info = vk.VkPipelineRenderingCreateInfo(
            colorAttachmentCount=len(color_formats),
            pColorAttachmentFormats=color_formats,
            depthAttachmentFormat=self._depth_format,
        )

        # create the pipeline with all the provided info
        pipeline_info = vk.VkGraphicsPipelineCreateInfo(
            stageCount=2,
            pStages=stages,
            pVertexInputState=pointer(vertex_input),
            pInputAssemblyState=pointer(input_assembly),
            pViewportState=pointer(viewport_state),
            pRasterizationState=pointer(rasterizer),
            pMultisampleState=pointer(multisample),
            pDepthStencilState=pointer(depth_stencil),
            pColorBlendState=pointer(color_blend),
            pDynamicState=pointer(dynamic_state),
            layout=pipeline_layout,
            renderPass=vk.VkRenderPass(0),  # nullptr
            subpass=0,
            pNext=cast(
                pointer(pipeline_rendering_info), c_void_p
            ),  # link the dynamic rendering info to the pipeline
        )
        pipeline = vk.VkPipeline()
        check(
            self._device.device.vkCreateGraphicsPipelines(
                vk.VkPipelineCache(0), 1, byref(pipeline_info), None, byref(pipeline)
            ),
            "vkCreateGraphicsPipelines",
        )
        self._pipeline = pipeline

        self._device.device.vkDestroyShaderModule(vert_module, None)
        self._device.device.vkDestroyShaderModule(frag_module, None)

    def _create_uniform_buffers(self) -> None:
        sample_ubo = UniformBufferObject(
            model=glm.mat4(1.0),
            view=glm.mat4(1.0),
            proj=glm.mat4(1.0),
        )

        size = len(sample_ubo.to_bytes())

        self._uniform_buffers = []
        self._uniform_buffers_memory = []
        self._uniform_buffers_mapped = []

        for _ in range(len(self._swapchain.swapchain_images)):
            (buffer, buffer_memory) = create_buffer(
                data_length=size,
                device=self._device,
                usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                properties=(
                    vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                ),
            )

            # mapping the memory before hand to not have to do it each cycle
            mapped = ctypes.c_void_p()

            check(
                result=self._device.device.vkMapMemory(
                    buffer_memory,
                    0,
                    size,
                    0,
                    ctypes.byref(mapped),
                ),
                op="vkMapMemory",
            )

            self._uniform_buffers.append(buffer)
            self._uniform_buffers_memory.append(buffer_memory)
            self._uniform_buffers_mapped.append(mapped)

    def _create_descriptor_pool(self) -> None:
        uniform_buffer_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=len(self._swapchain.swapchain_images),
        )

        texture_sampler_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount=len(self._swapchain.swapchain_images),
        )

        pool_size = (vk.VkDescriptorPoolSize * 2)(
            uniform_buffer_pool_size, texture_sampler_pool_size
        )

        pool_info = vk.VkDescriptorPoolCreateInfo(
            flags=vk.VkDescriptorPoolCreateFlagBits.VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets=len(self._swapchain.swapchain_images),
            poolSizeCount=len(pool_size),
            pPoolSizes=pool_size,
        )

        self._descriptor_pool = vk.VkDescriptorPool()
        check(
            self._device.device.vkCreateDescriptorPool(
                pool_info,
                None,
                byref(self._descriptor_pool),
            ),
            "vkCreateDescriptorPool",
        )

    def _create_descriptor_sets(self) -> None:
        layouts: Array[vk.VkDescriptorSetLayout] = (
            vk.VkDescriptorSetLayout * len(self._swapchain.swapchain_images)
        )(*([self._descriptor_set_layout] * len(self._swapchain.swapchain_images)))

        alloc_info = vk.VkDescriptorSetAllocateInfo(
            descriptorPool=self._descriptor_pool,
            descriptorSetCount=len(self._swapchain.swapchain_images),
            pSetLayouts=layouts,
        )

        descriptor_sets: Array[vk.VkDescriptorSet] = (
            vk.VkDescriptorSet * len(self._swapchain.swapchain_images)
        )()
        check(
            result=self._device.device.vkAllocateDescriptorSets(alloc_info, descriptor_sets),
            op="vkAllocateDescriptorSets",
        )

        self._descriptor_sets = list(descriptor_sets)

        for i in range(len(self._swapchain.swapchain_images)):
            buffer_info = vk.VkDescriptorBufferInfo(
                buffer=self._uniform_buffers[i],
                offset=0,
                range=len(
                    UniformBufferObject(glm.mat4(1.0), glm.mat4(1.0), glm.mat4(1.0)).to_bytes()
                ),
            )

            image_info = vk.VkDescriptorImageInfo(
                sampler=self._texture_sampler,
                imageView=self._texture_image_view,
                imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            )

            buffer_descriptor_write = vk.VkWriteDescriptorSet(
                dstSet=self._descriptor_sets[i],
                dstBinding=0,
                dstArrayElement=0,
                descriptorCount=1,
                descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                pBufferInfo=pointer(buffer_info),
            )

            image_descriptor_write = vk.VkWriteDescriptorSet(
                dstSet=self._descriptor_sets[i],
                dstBinding=1,
                dstArrayElement=0,
                descriptorCount=1,
                descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                pImageInfo=pointer(image_info),
            )

            descriptor_writes = (vk.VkWriteDescriptorSet * 2)(
                buffer_descriptor_write, image_descriptor_write
            )

            self._device.device.vkUpdateDescriptorSets(
                len(descriptor_writes),
                descriptor_writes,
                0,
                None,
            )
