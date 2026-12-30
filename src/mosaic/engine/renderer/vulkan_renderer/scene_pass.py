"""
Vulkan pass that records the scene's draws.

The scene's mesh/texture GPU uploads are *not* owned here: the renderer owns
them (``SceneGpuAssets``) so they survive pass recreation and can be shared by
every pass. This pass owns only the per-swapchain rendering state — pipeline,
UBOs, descriptor sets, depth and MSAA targets.
"""

from __future__ import annotations

import ctypes
import logging
from ctypes import byref, pointer
from typing import TYPE_CHECKING, Any, override

import vulkan_py as vk
from pyglm import glm

from mosaic.engine.renderer.vulkan_renderer.ubo import CameraUniformBuffer, ModelUniformBuffer
from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import (
    MESH_VERTEX_ATTRIBUTES,
    MESH_VERTEX_BINDINGS,
)
from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage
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

    from vulkan_py.handles import VkDescriptorSet

    from mosaic.engine.core.camera.camera import Camera
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain
    from mosaic.engine.renderer.vulkan_renderer.scene_gpu_assets import SceneGpuAssets
    from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import VulkanMesh

logger = logging.getLogger(__name__)


class ScenePass(RenderStage):
    """Record the scene's draws against the renderer-owned GPU assets."""

    _pipeline_layout: vk.VkPipelineLayout
    _pipeline: vk.VkPipeline
    _gpu_objects: GpuObjects
    _viewport: vk.VkViewport
    _scissor: vk.VkRect2D
    # UBOs split by update frequency (see ubo.py): one big per-image buffer
    # holding every entity's model matrix at `entity_index * _model_ubo_stride`,
    # plus one small per-image buffer for the camera (view+proj). Buffer
    # handles are kept for the descriptor writes; their memory handles are
    # owned by the bag (registered where created, destroyed in close()).
    _model_ubos: list[vk.VkBuffer]
    _model_ubos_mapped: list[Any]
    _model_ubo_stride: int
    # the packed size of one model UBO (64 bytes) — the stride above can be
    # larger when the driver demands more offset alignment; the packed-copy
    # path needs both to know whether the buffer is dense (_write_model_packed)
    _model_ubo_size: int
    _camera_ubos: list[vk.VkBuffer]
    _camera_ubos_mapped: list[Any]
    _descriptor_pool: vk.VkDescriptorPool
    _descriptor_set_layout: vk.VkDescriptorSetLayout
    _descriptor_sets: list[list[vk.VkDescriptorSet]]
    _store: EntityStore
    # the store's models_version each swapchain image has copied into its
    # model UBO buffer (see update()): per-image tracking is what lets
    # every image eventually receive every published version — no image
    # can be left stale the way a consume-once channel could
    _uploaded_model_versions: list[int]
    _gpu_assets: SceneGpuAssets
    _camera: Camera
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
        store: EntityStore,
        gpu_assets: SceneGpuAssets,
        camera: Camera,
    ) -> None:
        self._device = device
        self._swapchain = swapchain
        # the entity store and its GPU uploads are borrowed from the
        # renderer and outlive this pass (they survive swapchain recreation);
        # the pass only owns the per-swapchain rendering state built below
        self._store = store
        self._gpu_assets = gpu_assets
        # the camera is borrowed from the Engine (via the renderer): it owns
        # the orientation state and the matrices; the pass only reads them
        # each frame in update()
        self._camera = camera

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

        self._create_depth_resources()
        self._create_multisampled_targets()
        self._create_descriptor_set_layout()
        self._create_graphics_pipeline()
        self._create_model_ubos()
        self._create_camera_ubos()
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
        Bind the pass state once and record a draw for every scene entity.

        Shared by both record paths (single-sample and multisampled): the
        draw loop is identical, only the attachment they render into
        differs.

        Args:
            command_buffer (VkCommandBuffer): Command buffer being recorded.
            image_index (int): Index of the acquired swapchain image (its
                descriptor sets hold this frame's UBOs).

        """
        # bind the graphics pipeline to the command buffer
        self._device.device.vkCmdBindPipeline(
            command_buffer,
            vk.VkPipelineBindPoint.VK_PIPELINE_BIND_POINT_GRAPHICS,
            self._pipeline,
        )

        # set the dynamic states for the pipeline
        self._device.device.vkCmdSetViewport(command_buffer, 0, 1, pointer(self._viewport))
        self._device.device.vkCmdSetScissor(command_buffer, 0, 1, pointer(self._scissor))

        # draw loop in the static (mesh, texture) sorted order: the loop
        # only rebinds what actually changes between draws — vertex/index
        # buffers when the mesh changes, the descriptor set every draw
        # (each entity's set points at its own model-UBO slice + the
        # per-image camera UBO + its texture). Pipeline, viewport, scissor
        # and the attachments were bound above and never change in the loop.
        # draw_order and draw_meshes are parallel lists built once with the
        # uploads: the loop is a plain walk — no per-draw array indexing,
        # no hashing of Python objects
        last_mesh: VulkanMesh | None = None
        for entity_index, gpu_mesh in zip(
            self._gpu_assets.draw_order, self._gpu_assets.draw_meshes, strict=True
        ):
            # the mesh object is the dedup key, so identity comparison is
            # enough to know whether the buffers actually changed
            if gpu_mesh is not last_mesh:
                vertex_buffers = (vk.VkBuffer * 1)(gpu_mesh.vertex_buffer)
                offsets = (ctypes.c_uint64 * 1)(0)

                self._device.device.vkCmdBindVertexBuffers(
                    command_buffer,
                    0,  # first binding
                    1,  # number of buffers
                    vertex_buffers,
                    offsets,
                )

                self._device.device.vkCmdBindIndexBuffer(
                    command_buffer,
                    gpu_mesh.index_buffer,
                    0,
                    vk.VkIndexType.VK_INDEX_TYPE_UINT32,
                )
                last_mesh = gpu_mesh

            descriptor_sets: Array[VkDescriptorSet] = (vk.VkDescriptorSet * 1)(
                self._descriptor_sets[image_index][entity_index]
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

            # draw this entity's mesh: every index of the index buffer, once
            self._device.device.vkCmdDrawIndexed(
                command_buffer,
                gpu_mesh.index_count,  # index count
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
        # view/proj come from the camera (its orientation/position state is
        # owned by the Engine and advanced each frame); the aspect ratio is
        # a swapchain property, so the renderer supplies it. Compute once
        # per call, not per entity.
        view = self._camera.view_matrix
        proj = self._camera.projection_matrix(
            # Use the live swapchain extent so the projection matches the
            # viewport on every resize (hardcoding 1280/720 distorts the
            # image whenever the window is not at that aspect ratio).
            self._swapchain.swapchain_extent.width / self._swapchain.swapchain_extent.height,
        )

        # Camera UBO: one pack per frame, into the acquired image's own
        # buffer — the per-image copy is what lets 2-3 frames be in flight
        # without a CPU write racing the GPU's reads (the same ring
        # discipline the old per-(image, entity) UBOs followed).
        packed_camera = CameraUniformBuffer(view=view, proj=proj).to_bytes()
        ctypes.memmove(
            self._camera_ubos_mapped[image_index],
            packed_camera,
            len(packed_camera),
        )

        # Model UBOs — the store publishes a version counter each time it
        # recomposes (core/entity/entity_store.py sync()). This image copies the
        # packed matrix buffer only when it has not seen that version yet:
        # frames that change nothing copy nothing, and every swapchain
        # image eventually receives every version. The write only ever
        # targets the acquired image, so an in-flight frame keeps reading
        # the matrices it was submitted with.
        version = self._store.models_version
        if version != self._uploaded_model_versions[image_index]:
            self._write_model_packed(image_index)
            self._uploaded_model_versions[image_index] = version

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
        """
        Release the resources owned by this pass.

        The store's GPU uploads are *borrowed* from the renderer (which owns
        them via ``SceneGpuAssets`` and outlives this pass) — they are not
        closed here. Only the per-swapchain state this pass allocated is.
        """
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

        # logger.info("MSAA: rendering with %d samples per pixel", int(self._sample_count))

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
        # binding 0 = model UBO (vertex), binding 1 = camera UBO (vertex),
        # binding 2 = texture+sampler (fragment)
        model_ubo_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT,
        )

        camera_ubo_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=1,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT,
        )

        texture_sampler_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=2,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        bindings = (vk.VkDescriptorSetLayoutBinding * 3)(
            model_ubo_layout_binding,
            camera_ubo_layout_binding,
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

    def _create_model_ubos(self) -> None:
        """
        Create the per-image model-UBO big buffers and fill them once.

        All of an image's entity matrices live in a *single* host-visible
        buffer at `entity_index * stride` offsets, so the scene costs one
        allocation + one mapping per swapchain image instead of one per
        entity (10k entities: 10k allocations -> 3). Descriptor writes point
        into it with byte offsets, which Vulkan allows as long as every
        offset is a multiple of `minUniformBufferOffsetAlignment` — hence
        the stride query below.

        The buffers are filled here (not lazily on the first update) because
        a pass recreation on resize must not hand the GPU garbage. The store
        pre-composes every entity's matrix when the grid is placed, so this
        creation-time fill copies valid data into every fresh buffer; from
        there on, each image picks up every version the store publishes on
        its next update (see update() and _uploaded_model_versions).
        """
        model_size = len(ModelUniformBuffer(glm.mat4(1.0)).to_bytes())
        alignment = self._device.physical_device_properties.limits.minUniformBufferOffsetAlignment
        # descriptor offsets must be multiples of the alignment; it is a power
        # of two >= 16, so max(size, alignment) is always a valid stride
        self._model_ubo_stride = max(model_size, alignment)
        self._model_ubo_size = model_size

        entity_count = self._store.entity_count
        # a zero-size VkBuffer is illegal; keep at least one UBO's worth
        buffer_size = max(entity_count * self._model_ubo_stride, model_size)

        image_count = len(self._swapchain.swapchain_images)
        self._model_ubos = []
        self._model_ubos_mapped = []

        for _ in range(image_count):
            (buffer, buffer_memory) = create_buffer(
                data_length=buffer_size,
                device=self._device,
                usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                properties=(
                    vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                ),
            )

            # map once at creation; update() writes through the pointer forever
            mapped = ctypes.c_void_p()
            check(
                result=self._device.device.vkMapMemory(
                    buffer_memory,
                    0,
                    buffer_size,
                    0,
                    ctypes.byref(mapped),
                ),
                op="vkMapMemory",
            )

            self._model_ubos.append(buffer)
            self._model_ubos_mapped.append(mapped)

            # register the buffer with the bag; the memory entry unmaps before
            # freeing, since mapped memory must not be freed while mapped
            self._gpu_objects.add(
                buffer, lambda handle: self._device.device.vkDestroyBuffer(handle, None)
            )
            self._gpu_objects.add(buffer_memory, self._unmap_and_free_memory)

        # initial fill: every image's buffer starts as a copy of the
        # store's packed buffer (one bulk copy per image), and the per-image
        # version trackers start at the current version — the next sync that
        # changes anything bumps it, and every image picks that up
        self._uploaded_model_versions = [self._store.models_version] * image_count
        for image_index in range(image_count):
            self._write_model_packed(image_index)

    def _create_camera_ubos(self) -> None:
        """
        Create the per-image camera-UBO buffers (view + projection).

        One 128-byte buffer per swapchain image: the camera changes every
        frame, so each image gets its own copy (2-3 frames in flight) and
        update() writes only the acquired image's buffer.
        """
        size = len(CameraUniformBuffer(glm.mat4(1.0), glm.mat4(1.0)).to_bytes())

        self._camera_ubos = []
        self._camera_ubos_mapped = []

        for _ in self._swapchain.swapchain_images:
            (buffer, buffer_memory) = create_buffer(
                data_length=size,
                device=self._device,
                usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                properties=(
                    vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                ),
            )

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

            self._camera_ubos.append(buffer)
            self._camera_ubos_mapped.append(mapped)

            self._gpu_objects.add(
                buffer, lambda handle: self._device.device.vkDestroyBuffer(handle, None)
            )
            self._gpu_objects.add(buffer_memory, self._unmap_and_free_memory)

    def _write_model_packed(self, image_index: int) -> None:
        """
        Copy the store's packed matrix buffer into one image's UBO buffer.

        The store keeps every entity's matrix back to back as 16
        column-major float32s (64 bytes each — the layout the model UBO
        packs). When the stride equals the matrix size the buffer is dense
        and a single memmove covers it; otherwise copy slice by slice
        around the alignment padding (the fallback — drivers that demand
        more than 64 bytes of offset alignment rarely do).
        """
        packed = self._store.models_packed
        mapped = self._model_ubos_mapped[image_index]
        if self._model_ubo_stride == self._model_ubo_size:
            # dense: the packed buffer IS the buffer layout, one memmove
            ctypes.memmove(mapped, packed.ctypes.data, packed.nbytes)
            return

        # padded: copy each matrix to the start of its stride slot
        size = self._model_ubo_size
        stride = self._model_ubo_stride
        for entity_index in range(packed.shape[0]):
            ctypes.memmove(
                mapped.value + entity_index * stride,
                packed[entity_index].ctypes.data,
                size,
            )

    def _unmap_and_free_memory(self, memory: vk.VkDeviceMemory) -> None:
        """Unmap mapped memory, then release it (the order Vulkan requires)."""
        self._device.device.vkUnmapMemory(memory)
        self._device.device.vkFreeMemory(memory, None)

    def _create_descriptor_pool(self) -> None:
        # two UBOs (model + camera) + one texture sampler per
        # (swapchain image, entity) pair
        set_count = len(self._swapchain.swapchain_images) * self._store.entity_count

        uniform_buffer_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            # every set carries both a model and a camera UBO write
            descriptorCount=2 * set_count,
        )

        texture_sampler_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount=set_count,
        )

        pool_size = (vk.VkDescriptorPoolSize * 2)(
            uniform_buffer_pool_size, texture_sampler_pool_size
        )

        pool_info = vk.VkDescriptorPoolCreateInfo(
            # allows freeing individual descriptor sets later if a pass ever
            # needs to release them before the pool itself goes away
            flags=vk.VkDescriptorPoolCreateFlagBits.VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets=set_count,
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
        image_count = len(self._swapchain.swapchain_images)
        entity_count = self._store.entity_count
        set_count = image_count * entity_count

        layouts: Array[vk.VkDescriptorSetLayout] = (vk.VkDescriptorSetLayout * set_count)(
            *([self._descriptor_set_layout] * set_count)
        )

        alloc_info = vk.VkDescriptorSetAllocateInfo(
            descriptorPool=self._descriptor_pool,
            descriptorSetCount=set_count,
            pSetLayouts=layouts,
        )

        descriptor_sets: Array[vk.VkDescriptorSet] = (vk.VkDescriptorSet * set_count)()
        check(
            result=self._device.device.vkAllocateDescriptorSets(alloc_info, descriptor_sets),
            op="vkAllocateDescriptorSets",
        )

        # index convention: [image_index][entity_index] — matches the UBO
        # arrays so the record and update paths agree
        self._descriptor_sets = [
            list(descriptor_sets[image * entity_count : (image + 1) * entity_count])
            for image in range(image_count)
        ]

        # the byte ranges of the two UBO kinds, computed once from template
        # instances instead of rebuilding them per set
        model_range = len(ModelUniformBuffer(glm.mat4(1.0)).to_bytes())
        camera_range = len(CameraUniformBuffer(glm.mat4(1.0), glm.mat4(1.0)).to_bytes())

        # Batched writes: instead of one vkUpdateDescriptorSets call per
        # entity (300k calls for a 100k-entity grid), one contiguous write
        # array per image — [model, camera, texture] per entity, in entity
        # order — submitted in a single call. The driver copies the struct
        # contents at call time, so everything the writes point into only
        # needs to outlive the call.
        #
        # The writes point into three small tables (all locals here, so
        # they stay alive until each call returns):
        #   * one VkDescriptorBufferInfo per entity — its offset into the
        #     image's big model buffer varies (alignment-safe by
        #     construction: the stride was chosen for that in
        #     _create_model_ubos),
        #   * one VkDescriptorBufferInfo per image — the camera UBO, the
        #     same for every entity of that image,
        #   * one VkDescriptorImageInfo per *unique* texture ID — a scene
        #     shares a handful of textures across its entities, so nearly
        #     every texture write points at the same struct.
        # Pointers into the per-entity model table are built by casting
        # the table's base address plus the element stride; a cast pointer
        # does NOT keep its target alive, which is why the owning structs
        # are stored alongside the pointers.
        texture_structs: dict[int, vk.VkDescriptorImageInfo] = {}
        texture_ptrs: dict[int, Any] = {}

        for image_index in range(image_count):
            # the model slice table for this image, filled once
            model_infos = (vk.VkDescriptorBufferInfo * entity_count)()
            for entity_index in range(entity_count):
                model_infos[entity_index] = vk.VkDescriptorBufferInfo(
                    buffer=self._model_ubos[image_index],
                    offset=entity_index * self._model_ubo_stride,
                    range=model_range,
                )
            model_base = ctypes.addressof(model_infos)
            model_step = ctypes.sizeof(vk.VkDescriptorBufferInfo)

            # the camera write points at the whole per-image buffer; one
            # struct and one pointer object shared by all its writes
            camera_info = vk.VkDescriptorBufferInfo(
                buffer=self._camera_ubos[image_index],
                offset=0,
                range=camera_range,
            )
            camera_ptr = ctypes.cast(
                ctypes.addressof(camera_info),
                ctypes.POINTER(vk.VkDescriptorBufferInfo),
            )

            writes = (vk.VkWriteDescriptorSet * (entity_count * 3))()
            for entity_index in range(entity_count):
                # the texture write is static: set once here, only the UBO
                # contents change per frame. The store's int32 texture IDs
                # key into the renderer-owned uploads (no per-entity Python
                # objects on the hot path)
                texture_id = int(self._store.texture_ids[entity_index])
                texture_ptr = texture_ptrs.get(texture_id)
                if texture_ptr is None:
                    gpu_texture = self._gpu_assets.texture_for(texture_id)
                    texture_structs[texture_id] = vk.VkDescriptorImageInfo(
                        sampler=gpu_texture.sampler,
                        imageView=gpu_texture.image_view,
                        imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    )
                    texture_ptr = ctypes.cast(
                        ctypes.addressof(texture_structs[texture_id]),
                        ctypes.POINTER(vk.VkDescriptorImageInfo),
                    )
                    texture_ptrs[texture_id] = texture_ptr

                dst_set = self._descriptor_sets[image_index][entity_index]
                base = entity_index * 3
                writes[base] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=0,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    pBufferInfo=ctypes.cast(
                        model_base + entity_index * model_step,
                        ctypes.POINTER(vk.VkDescriptorBufferInfo),
                    ),
                )
                writes[base + 1] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=1,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    pBufferInfo=camera_ptr,
                )
                writes[base + 2] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=2,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo=texture_ptr,
                )

            # one call for the whole image's writes. Not wrapped in
            # check(): vkUpdateDescriptorSets returns void, so there is no
            # result to compare — genuine failures surface through the
            # validation layer / debug messenger instead.
            self._device.device.vkUpdateDescriptorSets(
                len(writes),
                writes,
                0,
                None,
            )
