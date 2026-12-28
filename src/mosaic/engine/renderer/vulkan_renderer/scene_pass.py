"""Vulkan pass that owns the scene assets and records its draw."""

from __future__ import annotations

import ctypes
import logging
import time
from ctypes import byref, pointer
from typing import TYPE_CHECKING, Any, override

import vulkan_py as vk
from pyglm import glm

from mosaic.engine.renderer.assets.model import Model
from mosaic.engine.renderer.assets.texture import Texture
from mosaic.engine.renderer.vulkan_renderer.ubo import UniformBufferObject
from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import (
    MESH_VERTEX_ATTRIBUTES,
    MESH_VERTEX_BINDINGS,
    VulkanMesh,
)
from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage
from mosaic.engine.renderer.vulkan_renderer.vulkan_texture import VulkanTexture
from mosaic.engine.utils.path_utils import important_directories
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.graphics_pipeline import create_graphics_pipeline
from mosaic.engine.utils.vulkan.memory import create_buffer
from mosaic.engine.utils.vulkan.shader import load_shader_module
from mosaic.engine.utils.vulkan.texture import create_texture
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

if TYPE_CHECKING:
    from _ctypes import Array
    from pathlib import Path

    from vulkan_py.handles import VkDescriptorSet

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain

logger = logging.getLogger(__name__)


class ScenePass(RenderStage):
    """Create the scene's Vulkan resources and record its draw."""

    _pipeline_layout: vk.VkPipelineLayout
    _pipeline: vk.VkPipeline
    _gpu_objects: GpuObjects
    _viewport: vk.VkViewport
    _scissor: vk.VkRect2D
    _command_pool: vk.VkCommandPool
    _uniform_buffers: list[vk.VkBuffer]
    _uniform_buffers_memory: list[vk.VkDeviceMemory]
    _uniform_buffers_mapped: list[Any]
    _start_time: float
    _descriptor_pool: vk.VkDescriptorPool
    _descriptor_set_layout: vk.VkDescriptorSetLayout
    _model: Model
    _texture: Texture
    _gpu_mesh: VulkanMesh
    _gpu_texture: VulkanTexture
    _depth_image: vk.VkImage
    _depth_image_view: vk.VkImageView
    _depth_image_memory: vk.VkDeviceMemory
    _depth_format: vk.VkFormat
    _sample_count: vk.VkSampleCountFlagBits
    _multisampled: bool
    _multisampled_color_images: list[vk.VkImage]
    _multisampled_image_views: list[vk.VkImageView]

    def __init__(
        self,
        device: VulkanDevice,
        swapchain: VulkanSwapchain,
        command_pool: vk.VkCommandPool,
        model_path: Path = important_directories["models"] / "viking_room.obj",
        texture_path: Path = important_directories["textures"] / "viking_room.png",
    ) -> None:
        self._start_time = time.perf_counter()

        self._device = device
        self._swapchain = swapchain
        self._command_pool = command_pool

        # MSAA implementation lives in this pass: the swapchain only picks
        # and exposes the sample count (it needs it to add TRANSFER_DST to
        # the swapchain usage). At 1x the swapchain image is the color
        # attachment; above 1x the scene renders into this pass's own
        # multisampled targets, which are resolved into the swapchain image.
        self._sample_count = swapchain.sample_count
        self._multisampled = self._sample_count != vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT

        # every GPU handle this pass allocates is registered here, so close()
        # can destroy them all in reverse registration order (the safe,
        # creation-inverse order) without a hand-written list
        self._gpu_objects = GpuObjects(device.device)

        # load the CPU-side asset data, then upload it to the GPU
        self._model = Model.from_file(model_path)
        self._texture = Texture.from_file(texture_path)
        self._gpu_mesh = VulkanMesh(device, command_pool, self._model.mesh)
        self._gpu_texture = VulkanTexture(device, command_pool, self._texture)

        self._create_depth_resources()
        self._create_multisampled_targets()
        self._create_descriptor_set_layout()
        self._create_graphics_pipeline()
        self._create_uniform_buffers()
        self._create_descriptor_pool()
        self._create_descriptor_sets()

    @override
    def record(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        if self._multisampled:
            self._record_multisampled(command_buffer, image_index)
            return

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

        self._record_depth_transition(command_buffer)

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

        self._record_draw(command_buffer, image_index)

        # finish the rendering commands
        self._device.device.vkCmdEndRendering(command_buffer)

        # hand the finished image over to the presentation engine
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

    def _record_depth_transition(self, command_buffer: vk.VkCommandBuffer) -> None:
        """
        Transition the depth image to DEPTH_ATTACHMENT_OPTIMAL.

        Shared by both record paths: the rendering instance clears the depth
        attachment, so its previous content does not matter.

        Args:
            command_buffer (VkCommandBuffer): Command buffer being recorded.

        """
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

    def _record_draw(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        """
        Bind the pass state and draw the scene mesh.

        Shared by both record paths (single-sample and multisampled): the
        draw commands are identical, only the attachment they render into
        differs.

        Args:
            command_buffer (VkCommandBuffer): Command buffer being recorded.
            image_index (int): Index of the acquired swapchain image (its
                descriptor set holds this frame's UBO).

        """
        # bind the graphics pipeline to the command buffer
        self._device.device.vkCmdBindPipeline(
            command_buffer,
            vk.VkPipelineBindPoint.VK_PIPELINE_BIND_POINT_GRAPHICS,
            self._pipeline,
        )

        vertex_buffers = (vk.VkBuffer * 1)(self._gpu_mesh.vertex_buffer)
        offsets = (ctypes.c_uint64 * 1)(0)

        self._device.device.vkCmdBindVertexBuffers(
            command_buffer,
            0,  # first binding
            1,  # number of buffers
            vertex_buffers,
            offsets,
        )

        self._device.device.vkCmdBindIndexBuffer(
            command_buffer, self._gpu_mesh.index_buffer, 0, vk.VkIndexType.VK_INDEX_TYPE_UINT32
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

        # draw the scene mesh: every index of the index buffer, drawn once
        self._device.device.vkCmdDrawIndexed(
            command_buffer,
            self._gpu_mesh.index_count,  # index count
            1,  # instance count
            0,  # first index
            0,  # vertex offset
            0,  # first instance
        )

    def _record_multisampled(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        """
        Record the draw into the MSAA target and resolve it into the swapchain image.

        The resolve is recorded in the same command buffer, right before the
        swapchain image is handed to the presentation engine — command-buffer
        order is execution order, so the existing submit and semaphore flow
        covers it without any extra synchronization.

        Args:
            command_buffer (VkCommandBuffer): Command buffer being recorded.
            image_index (int): Index of the acquired swapchain image.

        """
        msaa_image = self._multisampled_color_images[image_index]
        swapchain_image = self._swapchain.swapchain_images[image_index]

        # MSAA target: UNDEFINED -> ColorAttachmentOptimal; the rendering
        # instance clears it, so the previous content does not matter
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=msaa_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            ),
        )

        self._record_depth_transition(command_buffer)

        clear_value = vk.VkClearValue(color=vk.VkClearColorValue(float32=(0.01, 0.01, 0.02, 1.0)))
        clear_depth = vk.VkClearValue(
            depthStencil=vk.VkClearDepthStencilValue(depth=1.0, stencil=0)
        )

        rendering_attachment_info = vk.VkRenderingAttachmentInfo(
            imageView=self._multisampled_image_views[image_index],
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

        self._device.device.vkCmdBeginRendering(command_buffer, rendering_info)
        self._record_draw(command_buffer, image_index)
        self._device.device.vkCmdEndRendering(command_buffer)

        # MSAA target: ColorAttachmentOptimal -> TransferSrcOptimal so the
        # resolve below can read the samples back
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=msaa_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            ),
        )

        # swapchain image: UNDEFINED -> TransferDstOptimal (resolve destination)
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=swapchain_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            ),
        )

        # resolve: average the N samples of the MSAA target into the
        # single-sample swapchain image over the full extent
        subresource = vk.VkImageSubresourceLayers(
            aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
            mipLevel=0,
            baseArrayLayer=0,
            layerCount=1,
        )
        resolve = vk.VkImageResolve(
            srcSubresource=subresource,
            srcOffset=vk.VkOffset3D(x=0, y=0, z=0),
            dstSubresource=subresource,
            dstOffset=vk.VkOffset3D(x=0, y=0, z=0),
            extent=vk.VkExtent3D(
                width=self._swapchain.swapchain_extent.width,
                height=self._swapchain.swapchain_extent.height,
                depth=1,
            ),
        )
        self._device.device.vkCmdResolveImage(
            command_buffer,
            msaa_image,
            vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            swapchain_image,
            vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,  # region count
            pointer(resolve),
        )

        # hand the resolved image over to the presentation engine
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=swapchain_image,
            transition=ImageLayoutTransition(
                old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            ),
        )

    @override
    def update(self, image_index: int) -> None:
        # the rotation is pinned off on purpose: replace the 0 below with the
        # perf_counter difference above to animate the model again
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
        # child objects own their own GPU handles and release them first, so
        # nothing they own outlives the pipeline that draws them
        self._gpu_mesh.close()
        self._gpu_texture.close()
        self._texture.close()

        # everything this pass allocated directly is destroyed in reverse
        # registration order by the bag
        self._gpu_objects.close()

    def _create_depth_resources(self) -> None:
        # depth attachment matching the swapchain size, stored device-local
        # since only the GPU ever reads it. The sample count must match the
        # color attachment's — Vulkan requires equal attachment sample
        # counts unless the (not guaranteed) mixed-attachment-samples
        # feature is enabled, so MSAA drags the depth buffer along with it.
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
            samples=self._sample_count,
        )
        # the bag destroys the view first, then the image, then frees the
        # memory behind it — the order Vulkan requires for the unit
        self._gpu_objects.add_image(
            self._depth_image, self._depth_image_memory, view=self._depth_image_view
        )

    def _create_multisampled_targets(self) -> None:
        """
        Create the per-image MSAA color targets, or nothing when 1x.

        One multisampled image (plus view and device-local memory) per
        swapchain image: each acquired swapchain image resolves out of its
        own MSAA target. At 1x the lists stay empty and the scene renders
        straight into the swapchain images.
        """
        self._multisampled_color_images = []
        self._multisampled_image_views = []
        if not self._multisampled:
            return

        logger.info("MSAA: rendering with %d samples per pixel", int(self._sample_count))

        for _ in self._swapchain.swapchain_images:
            # device-local: only the GPU ever reads or writes these targets.
            # TRANSFER_SRC is required on the resolve *source* image
            # (VUID-vkCmdResolveImage-srcImage-06762)
            (image, image_view, memory) = create_texture(
                self._device,
                self._swapchain.swapchain_extent.width,
                self._swapchain.swapchain_extent.height,
                vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
                vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                self._swapchain.swapchain_format,
                samples=self._sample_count,
            )
            self._multisampled_color_images.append(image)
            self._multisampled_image_views.append(image_view)
            # the bag unwinds each unit view -> image -> memory, the order
            # Vulkan requires; registered after the depth unit, so the
            # targets are destroyed before it (both are independent of the
            # swapchain, and the pass is always closed before the backend
            # tears the swapchain down)
            self._gpu_objects.add_image(image, memory, view=image_view)

    def _create_descriptor_set_layout(self) -> None:
        # the bindings must match the shader's layout declarations:
        # binding 0 = UBO (vertex stage), binding 1 = texture+sampler (fragment stage)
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
        self._gpu_objects.add(
            descriptor_set_layout,
            lambda handle: self._device.device.vkDestroyDescriptorSetLayout(handle, None),
        )

    def _create_graphics_pipeline(self) -> None:
        # load the shaders (paths are package-relative, so the engine can be
        # launched from any working directory)
        shader_dir = important_directories["shaders"]
        vert_module = load_shader_module(self._device.device, shader_dir / "triangle.vert.spv")
        frag_module = load_shader_module(self._device.device, shader_dir / "triangle.frag.spv")

        stages = (
            vk.VkPipelineShaderStageCreateInfo(
                stage=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT,
                module=vert_module,
                pName=b"main",
            ),
            vk.VkPipelineShaderStageCreateInfo(
                stage=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
                module=frag_module,
                pName=b"main",
            ),
        )

        (self._pipeline_layout, self._pipeline) = create_graphics_pipeline(
            self._device,
            stages=stages,
            bindings=MESH_VERTEX_BINDINGS,
            attributes=MESH_VERTEX_ATTRIBUTES,
            descriptor_set_layouts=(self._descriptor_set_layout,),
            color_formats=(self._swapchain.swapchain_format,),
            depth_format=self._depth_format,
            # rasterization samples for MSAA (1 when anti-aliasing is off)
            multisample=self._sample_count,
        )

        # register the layout before the pipeline so the bag destroys the
        # pipeline first (the layout must outlive the pipeline that uses it)
        self._gpu_objects.add(
            self._pipeline_layout,
            lambda handle: self._device.device.vkDestroyPipelineLayout(handle, None),
        )
        self._gpu_objects.add(
            self._pipeline,
            lambda handle: self._device.device.vkDestroyPipeline(handle, None),
        )

        # the shader modules are only needed while the pipeline is created
        self._device.device.vkDestroyShaderModule(vert_module, None)
        self._device.device.vkDestroyShaderModule(frag_module, None)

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

    def _create_uniform_buffers(self) -> None:
        # template UBO used only to learn the packed size in bytes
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

            # register the UBO with the bag; the memory entry unmaps before
            # freeing, since mapped memory must not be freed while mapped
            self._gpu_objects.add(
                buffer, lambda handle: self._device.device.vkDestroyBuffer(handle, None)
            )
            self._gpu_objects.add(buffer_memory, self._unmap_and_free_memory)

    def _unmap_and_free_memory(self, memory: vk.VkDeviceMemory) -> None:
        """Unmap mapped memory, then release it (the order Vulkan requires)."""
        self._device.device.vkUnmapMemory(memory)
        self._device.device.vkFreeMemory(memory, None)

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
            # allows freeing individual descriptor sets later if a pass ever
            # needs to release them before the pool itself goes away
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
        self._gpu_objects.add(
            self._descriptor_pool,
            lambda handle: self._device.device.vkDestroyDescriptorPool(handle, None),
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

        # every image gets its own UBO of the same size, so compute the byte
        # range once instead of rebuilding a template UBO per image
        ubo_range = len(UniformBufferObject(glm.mat4(1.0), glm.mat4(1.0), glm.mat4(1.0)).to_bytes())

        for i in range(len(self._swapchain.swapchain_images)):
            buffer_info = vk.VkDescriptorBufferInfo(
                buffer=self._uniform_buffers[i],
                offset=0,
                range=ubo_range,
            )

            image_info = vk.VkDescriptorImageInfo(
                sampler=self._gpu_texture.sampler,
                imageView=self._gpu_texture.image_view,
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
