"""
Vulkan pass that records the scene's draws.

The scene's mesh/texture GPU uploads are *not* owned here: the renderer owns
them (``SceneGpuAssets``) so they survive pass recreation and can be shared by
every pass. The frame's depth image and MSAA color targets are not owned here
either: ``RenderTargets`` (renderer-owned) hands them to this pass and to the
sibling passes (SkyPass, PresentTargets) that record against the same
attachments. This pass owns only its own per-swapchain rendering state —
pipeline, UBOs and descriptor sets.
"""

from __future__ import annotations

import ctypes
import logging
import struct
from ctypes import byref, pointer
from typing import TYPE_CHECKING, Any, override

import numpy as np
import vulkan_py as vk

from mosaic.engine.renderer.assets.texture import TexturePurpose
from mosaic.engine.renderer.vulkan_renderer.ubo import (
    MATERIAL_PUSH_FORMAT,
    CameraUniformBuffer,
    LightsUniformBuffer,
    MaterialPush,
)
from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import (
    MESH_VERTEX_ATTRIBUTES,
    MESH_VERTEX_BINDINGS,
)
from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.descriptors import allocate_descriptor_sets, create_descriptor_pool
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.graphics_pipeline import (
    load_pipeline,
    make_viewport_scissor,
)
from mosaic.engine.utils.vulkan.memory import create_mapped_ubo_ring
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

if TYPE_CHECKING:
    from _ctypes import Array
    from collections.abc import Sequence

    from vulkan_py.handles import VkDescriptorSet

    from mosaic.engine.core.camera.camera import Camera
    from mosaic.engine.core.entity.entity_store import EntityStore
    from mosaic.engine.core.entity.registry import AssetRegistry
    from mosaic.engine.core.light import Light
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain
    from mosaic.engine.renderer.vulkan_renderer.render_targets import RenderTargets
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
    # UBOs split by update frequency (see ubo.py): one small per-image buffer
    # for the camera (view+proj), one for the scene's lights. Buffer handles
    # are kept for the descriptor writes; their memory handles are owned by
    # the bag (registered where created, destroyed in close()). Per-entity
    # material data is NOT a UBO — it rides in push constants (see
    # _entity_push_rows). The mapped pointers stay `Any`: ctypes' typed
    # pointer (c_void_p.value) widens to `int | None`, which the check()
    # wrapper's cast() would reject even though the pointers are always
    # non-None here
    _camera_ubos: list[vk.VkBuffer]
    _camera_ubos_mapped: list[Any]
    _lights_ubos: list[vk.VkBuffer]
    _lights_ubos_mapped: list[Any]
    # every entity's push-constant block (MaterialPush layout, 28 float32s)
    # as one row per entity: floats 0-15 are the model matrix (refreshed
    # from the store every update()), 16-27 the static material parameters
    # (base_color+roughness, metallic+emissive, flags+reserved) resolved
    # once through the registry. _record_draw packs one row per draw
    _entity_push_rows: np.ndarray
    _descriptor_pool: vk.VkDescriptorPool
    _descriptor_set_layout: vk.VkDescriptorSetLayout
    _descriptor_sets: list[list[vk.VkDescriptorSet]]
    _store: EntityStore
    # the registry the store's IDs resolve through (materials for the
    # descriptor texture picks, entity parameters at creation) — borrowed,
    # like the store and the GPU uploads
    _registry: AssetRegistry
    # the scene's declared lights — borrowed list; the renderer repacks it
    # into every image's lights UBO each frame (lights may move any frame)
    _lights: Sequence[Light]
    _gpu_assets: SceneGpuAssets
    _camera: Camera
    # the frame's depth image and MSAA color targets — borrowed from the
    # renderer's RenderTargets, shared with the sibling passes (SkyPass
    # loads them, PresentTargets resolves/hands them over)
    _targets: RenderTargets

    def __init__(
        self,
        device: VulkanDevice,
        swapchain: VulkanSwapchain,
        targets: RenderTargets,
        store: EntityStore,
        registry: AssetRegistry,
        gpu_assets: SceneGpuAssets,
        camera: Camera,
        lights: Sequence[Light],
    ) -> None:
        self._device = device
        self._swapchain = swapchain
        # the attachments are borrowed, not created here: the renderer owns
        # them (RenderTargets) and hands the same set to every pass that
        # records into them — the sky pass in particular must render into
        # the exact images this pass fills (see render_targets.py)
        self._targets = targets
        # the entity store, the registry its IDs resolve through, and its GPU
        # uploads are borrowed from the renderer and outlive this pass (they
        # survive swapchain recreation); the pass only owns the
        # per-swapchain rendering state built below
        self._store = store
        self._registry = registry
        self._gpu_assets = gpu_assets
        # the camera is borrowed from the Engine (via the renderer): it owns
        # the orientation state and the matrices; the pass only reads them
        # each frame in update()
        self._camera = camera
        self._lights = lights

        # every GPU handle this pass allocates is registered here, so close()
        # can destroy them all in reverse registration order (the safe,
        # creation-inverse order) without a hand-written list
        self._gpu_objects = GpuObjects(device.device)

        self._create_descriptor_set_layout()
        self._create_graphics_pipeline()
        self._create_entity_push_rows()
        self._create_camera_ubos()
        self._create_lights_ubos()
        self._create_descriptor_pool()
        self._create_descriptor_sets()

    @override
    def record(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        # Both record paths draw the same geometry with the same attachment
        # state; they differ only in which color image receives it: the 1x
        # path draws into the swapchain image itself, the MSAA path into
        # this image's multisampled color target.
        color_image = (
            self._targets.multisampled_color_images[image_index]
            if self._targets.multisampled
            else self._swapchain.swapchain_images[image_index]
        )
        self._record_rendering_instance(command_buffer, image_index, color_image)

    def _record_rendering_instance(
        self,
        command_buffer: vk.VkCommandBuffer,
        image_index: int,
        color_image: vk.VkImage,
    ) -> None:
        """
        Record one rendering instance (transitions, attachments, begin/draw/end).

        Shared by both record paths — they differ only in the color image
        (chosen in ``record()``).

        The resolve (MSAA) and the presentation transition are *not* here:
        they belong to PresentTargets, recorded after the sky pass (which
        draws into the same attachments).

        Args:
            command_buffer (VkCommandBuffer): Command buffer being recorded.
            image_index (int): Index of the acquired swapchain image (its
                descriptor sets hold this frame's UBOs).
            color_image (VkImage): The color attachment this draw renders
                into — the swapchain image (1x) or the image's MSAA target.

        """
        # the color target: UNDEFINED -> ColorAttachmentOptimal; the
        # rendering instance clears it, so the previous content does not
        # matter
        transition_image_layout(
            device=self._device.device,
            command_buffer=command_buffer,
            image=color_image,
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
            imageView=self._targets.color_image_view(image_index),
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            loadOp=vk.VkAttachmentLoadOp.VK_ATTACHMENT_LOAD_OP_CLEAR,
            storeOp=vk.VkAttachmentStoreOp.VK_ATTACHMENT_STORE_OP_STORE,
            clearValue=clear_value,
        )

        depth_attachment_info = vk.VkRenderingAttachmentInfo(
            imageView=self._targets.depth_image_view,
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            loadOp=vk.VkAttachmentLoadOp.VK_ATTACHMENT_LOAD_OP_CLEAR,
            # STORE, not DONT_CARE: the sky pass records a second rendering
            # instance that LOADs this depth buffer (its depth test against
            # the scene). DONT_CARE would license the driver to discard the
            # depth at vkCmdEndRendering, leaving the sky reading garbage
            storeOp=vk.VkAttachmentStoreOp.VK_ATTACHMENT_STORE_OP_STORE,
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

        # the color target is *not* handed to the presentation engine here:
        # the sky pass records after this pass into the same attachments,
        # and only once the frame is truly done can PresentTargets do the
        # resolve (MSAA) and the PRESENT_SRC transition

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
            image=self._targets.depth_image,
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
        # (each entity's set points at the per-image camera UBO, its four
        # texture slots and the lights), and the push constants every draw
        # (the entity's own material block). Pipeline, viewport, scissor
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

            # this entity's material block: pack its row (MaterialPush
            # layout) and push it to both stages. The bytes are copied into
            # the command buffer right here at record time — unlike a UBO,
            # push constants are never read back from device memory, so
            # there is no ring, no staging and no version tracking
            packed_material = struct.pack(
                MATERIAL_PUSH_FORMAT, *self._entity_push_rows[entity_index]
            )
            self._device.device.vkCmdPushConstants(
                command_buffer,
                self._pipeline_layout,
                vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT
                | vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
                0,  # offset
                MaterialPush.SIZE,
                packed_material,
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
        packed_camera = CameraUniformBuffer(
            view=view,
            proj=proj,
            # world-space camera position — the fragment stage's view
            # direction for the PBR shading model (PBR_PLAN.md §5)
            eye=self._camera.position,
        ).to_bytes()
        ctypes.memmove(
            self._camera_ubos_mapped[image_index],
            packed_camera,
            len(packed_camera),
        )

        # Lights UBO: packed from the scene's lights every frame — lights
        # may move any frame and the pack is tiny (MAX_LIGHTS fixed-size
        # slots), so there is no version gate. Same per-image ring as the
        # camera: only the acquired image's buffer is ever written.
        packed_lights = LightsUniformBuffer(self._lights).to_bytes()
        ctypes.memmove(
            self._lights_ubos_mapped[image_index],
            packed_lights,
            len(packed_lights),
        )

        # Entity push rows: refresh the matrix half from the store's packed
        # buffer (which it recomposes only for entities that moved). There
        # is no version gate like the old entity UBO ring had: the rows are
        # packed into the command buffer at record time, and the renderer
        # re-records every image's command buffer after update() each frame
        # (see VulkanRenderer._record_render_stages) — so a CPU-side row
        # never races the GPU's reads, the bytes live in the command buffer
        # itself, not in device memory.
        np.copyto(self._entity_push_rows[:, :16], self._store.models_packed)

    @override
    def retarget(self, swapchain: VulkanSwapchain, targets: RenderTargets) -> None:
        """
        Re-point the pass at a new swapchain and render targets on resize.

        Everything extent-independent survives the resize untouched: the
        pipeline, the descriptor set layout/pool/sets and every UBO buffer
        (they are sized by entity count, not by extent). Only the two
        borrowed references move, plus the viewport/scissor — the pass's
        sole extent-derived state — which is refreshed below.

        Args:
            swapchain (VulkanSwapchain): The new swapchain to record against.
            targets (RenderTargets): The new render targets to record into.

        """
        self._swapchain = swapchain
        self._targets = targets
        self._update_viewport_scissor()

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

    def _create_descriptor_set_layout(self) -> None:
        # the bindings must match the shader's layout declarations:
        # binding 0 = camera UBO (view+proj+eye — vertex stage reads the
        # matrices, the fragment stage the eye position), binding 1 =
        # albedo texture+sampler, binding 2 = lights UBO, bindings 3-5 =
        # the optional map slots (normal, ORM, emissive — real upload or
        # engine-wide placeholder, PBR_PLAN.md §3/§6). The per-entity
        # material data has no binding at all — it rides in push constants
        # (see the pipeline layout's push-constant range)
        camera_ubo_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT
            | vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        albedo_sampler_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=1,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        lights_ubo_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=2,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        # the three optional map slots share one shape — built from the
        # same template so the three rows can never drift apart
        def map_slot_binding(binding: int) -> vk.VkDescriptorSetLayoutBinding:
            return vk.VkDescriptorSetLayoutBinding(
                binding=binding,
                descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                descriptorCount=1,
                stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
            )

        bindings = (vk.VkDescriptorSetLayoutBinding * 6)(
            camera_ubo_layout_binding,
            albedo_sampler_layout_binding,
            lights_ubo_layout_binding,
            map_slot_binding(3),  # normal map
            map_slot_binding(4),  # ORM map
            map_slot_binding(5),  # emissive map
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
        # the per-draw material block (MaterialPush layout, 112 bytes): one
        # push-constant range covering both stages — the vertex stage reads
        # the model matrix, the fragment stage the material scalars. Under
        # dynamic rendering push constants need no barriers: command order
        # defines visibility and updating them never invalidates the
        # pipeline
        material_push_range = (
            vk.VkPushConstantRange(
                offset=0,
                size=MaterialPush.SIZE,
                stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT
                | vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
            ),
        )

        (self._pipeline_layout, self._pipeline) = load_pipeline(
            self._device,
            self._gpu_objects,
            vertex_shader="triangle.vert.spv",
            fragment_shader="triangle.frag.spv",
            bindings=MESH_VERTEX_BINDINGS,
            attributes=MESH_VERTEX_ATTRIBUTES,
            descriptor_set_layout=self._descriptor_set_layout,
            push_constant_ranges=material_push_range,
            color_format=self._swapchain.swapchain_format,
            depth_format=self._targets.depth_format,
            # rasterization samples for MSAA (1 when anti-aliasing is off)
            multisample=self._targets.sample_count,
            cull_mode=vk.VkCullModeFlagBits.VK_CULL_MODE_BACK_BIT,
        )

        # the pass's only extent-derived state; same refresh on resize
        self._update_viewport_scissor()

    def _update_viewport_scissor(self) -> None:
        """
        Refresh the viewport/scissor from the live swapchain extent.

        The height is flipped to account for the GL-style convention the
        pipelines were built with. Called at construction and on every
        retarget() — nothing else in the pass depends on the extent.
        """
        extent = self._swapchain.swapchain_extent
        # the viewport: the area of the framebuffer to render to, the
        # scissor: a filter on the same area (shared construction, see
        # make_viewport_scissor)
        self._viewport, self._scissor = make_viewport_scissor(extent)

    def _create_entity_push_rows(self) -> None:
        """
        Allocate the per-entity push-constant row table (MaterialPush layout).

        One 28-float row per entity, in the block's byte order: the model
        matrix (floats 0-15) is refreshed from the store every update();
        the material parameters (16-27) are static per entity — resolved
        once through the registry here, since a material is fixed at
        placement. There is no ring buffer and no version tracking: the
        rows are packed into the command buffer at record time (see
        _record_draw), so they never live in device memory the GPU reads
        back later.
        """
        material_ids = self._store.material_ids
        rows = np.zeros((material_ids.shape[0], 28), dtype=np.float32)
        for row, material_id in enumerate(material_ids):
            material = self._registry.material_at(int(material_id))
            rows[row, 16:19] = material.base_color
            rows[row, 19] = material.roughness
            rows[row, 20] = material.metallic
            rows[row, 21:24] = material.emissive
            # flags bitmask (MaterialPush.material.x): which texture slots
            # this material binds — 1 = normal map, 2 = ORM map, 8 =
            # emissive map (bits 3-7 reserved for future map types,
            # PBR_PLAN.md §6). The shader branches on these bits to decide
            # whether to sample the slot at all
            flags = 0
            if material.normal_map_id is not None:
                flags |= 1
            if material.orm_map_id is not None:
                flags |= 2
            if material.emissive_map_id is not None:
                flags |= 8
            rows[row, 24] = float(flags)
        self._entity_push_rows = rows

    def _create_camera_ubos(self) -> None:
        """
        Create the per-image camera-UBO buffers (view + projection).

        One buffer per swapchain image: the camera changes every frame, so
        each image gets its own copy (2-3 frames in flight) and update()
        writes only the acquired image's buffer.
        """
        self._camera_ubos, self._camera_ubos_mapped = create_mapped_ubo_ring(
            self._device,
            self._gpu_objects,
            CameraUniformBuffer.SIZE,
            len(self._swapchain.swapchain_images),
        )

    def _create_lights_ubos(self) -> None:
        """
        Create the per-image lights-UBO buffers.

        One buffer per swapchain image (same in-flight reasoning as the
        camera buffers), sized from ``LightsUniformBuffer.SIZE``. Contents
        are packed every frame in update() — lights may move any frame, and
        the pack is small (MAX_LIGHTS slots + a count), so there is no
        version gate like the entity matrices'.
        """
        self._lights_ubos, self._lights_ubos_mapped = create_mapped_ubo_ring(
            self._device,
            self._gpu_objects,
            LightsUniformBuffer.SIZE,
            len(self._swapchain.swapchain_images),
        )

    def _create_descriptor_pool(self) -> None:
        # two UBOs (camera + lights) + four texture samplers (albedo + the
        # three optional map slots, real or placeholder — every set binds
        # all four) per (swapchain image, entity) pair. The per-entity
        # material data rides in push constants and needs no descriptor
        set_count = len(self._swapchain.swapchain_images) * self._store.entity_count

        self._descriptor_pool = create_descriptor_pool(
            self._device,
            self._gpu_objects,
            set_count,
            (
                # every set carries camera + lights UBO writes
                (vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 * set_count),
                (vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * set_count),
            ),
        )

    def _create_descriptor_sets(self) -> None:
        image_count = len(self._swapchain.swapchain_images)
        entity_count = self._store.entity_count

        # index convention: [image_index][entity_index] — matches the UBO
        # arrays so the record and update paths agree
        allocated = allocate_descriptor_sets(
            self._device,
            self._descriptor_pool,
            self._descriptor_set_layout,
            image_count * entity_count,
        )
        self._descriptor_sets = [
            allocated[image * entity_count : (image + 1) * entity_count]
            for image in range(image_count)
        ]

        # the byte ranges of the two UBO kinds — taken from the UBO
        # classes' SIZE constants (the same contract to_bytes() packs by)
        camera_range = CameraUniformBuffer.SIZE
        lights_range = LightsUniformBuffer.SIZE

        # Batched writes: instead of one vkUpdateDescriptorSets call per
        # entity (300k calls for a 100k-entity grid), one contiguous write
        # array per image — [camera, albedo, lights, normal, ORM, emissive]
        # per entity, in entity order — submitted in a single call. The
        # driver copies the struct contents at call time, so everything the
        # writes point into only needs to outlive the call. (The per-entity
        # material data has no write at all: it rides in push constants,
        # packed at record time.)
        #
        # The writes point into three small tables (all locals here, so
        # they stay alive until each call returns):
        #   * one VkDescriptorBufferInfo per image for the camera and one
        #     for the lights — each the same for every entity of that image,
        #   * one VkDescriptorImageInfo per *unique* (texture ID, purpose)
        #     pair — a scene shares a handful of textures across its
        #     entities, so nearly every texture write points at the same
        #     struct. An absent optional slot resolves to its engine-wide
        #     placeholder, so every binding is always written.
        # A cast pointer does NOT keep its target alive, which is why the
        # owning structs are stored alongside the pointers.
        texture_structs: dict[tuple[int, TexturePurpose], vk.VkDescriptorImageInfo] = {}
        # the pointers stay `Any`: ctypes' pointer type (POINTER(X)) cannot
        # be spelled as a type expression (the type checker rejects the
        # subscript), so no concrete annotation exists for these
        texture_ptrs: dict[tuple[int, TexturePurpose], Any] = {}

        def texture_ptr_for(entity_index: int, purpose: TexturePurpose) -> Any:  # noqa: ANN401 —
            # the returned ctypes pointer type (POINTER(X)) cannot be spelled
            # as a type expression — the same reason the dict above is Any
            """The cached descriptor-image pointer for this entity's (ID, purpose) texture."""
            texture_id = int(self._gpu_assets.map_ids(purpose)[entity_index])
            key = (texture_id, purpose)
            ptr = texture_ptrs.get(key)
            if ptr is None:
                gpu_texture = self._gpu_assets.texture_for(texture_id, purpose)
                texture_structs[key] = vk.VkDescriptorImageInfo(
                    sampler=gpu_texture.sampler,
                    imageView=gpu_texture.image_view,
                    imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                )
                ptr = ctypes.cast(
                    ctypes.addressof(texture_structs[key]),
                    ctypes.POINTER(vk.VkDescriptorImageInfo),
                )
                texture_ptrs[key] = ptr
            return ptr

        for image_index in range(image_count):
            # the camera and lights writes each point at the whole per-image
            # buffer; one struct and one pointer object per kind, shared by
            # all of that image's writes
            camera_info = vk.VkDescriptorBufferInfo(
                buffer=self._camera_ubos[image_index],
                offset=0,
                range=camera_range,
            )
            camera_ptr = ctypes.cast(
                ctypes.addressof(camera_info),
                ctypes.POINTER(vk.VkDescriptorBufferInfo),
            )
            lights_info = vk.VkDescriptorBufferInfo(
                buffer=self._lights_ubos[image_index],
                offset=0,
                range=lights_range,
            )
            lights_ptr = ctypes.cast(
                ctypes.addressof(lights_info),
                ctypes.POINTER(vk.VkDescriptorBufferInfo),
            )

            writes = (vk.VkWriteDescriptorSet * (entity_count * 6))()
            for entity_index in range(entity_count):
                # every texture write is static: set once here, only the UBO
                # contents change per frame. The material -> texture ID
                # resolution was done once in the GPU-assets layer (which
                # keys its uploads the same way, and resolves an absent
                # optional slot to its placeholder), so this only reads the
                # ID columns — no per-entity Python objects on the hot path
                albedo_ptr = texture_ptr_for(entity_index, TexturePurpose.ALBEDO)
                normal_ptr = texture_ptr_for(entity_index, TexturePurpose.NORMAL)
                orm_ptr = texture_ptr_for(entity_index, TexturePurpose.ORM)
                emissive_ptr = texture_ptr_for(entity_index, TexturePurpose.EMISSIVE)

                dst_set = self._descriptor_sets[image_index][entity_index]
                base = entity_index * 6
                writes[base] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=0,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    pBufferInfo=camera_ptr,
                )
                writes[base + 1] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=1,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo=albedo_ptr,
                )
                writes[base + 2] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=2,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    pBufferInfo=lights_ptr,
                )
                writes[base + 3] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=3,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo=normal_ptr,
                )
                writes[base + 4] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=4,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo=orm_ptr,
                )
                writes[base + 5] = vk.VkWriteDescriptorSet(
                    dstSet=dst_set,
                    dstBinding=5,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    pImageInfo=emissive_ptr,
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
