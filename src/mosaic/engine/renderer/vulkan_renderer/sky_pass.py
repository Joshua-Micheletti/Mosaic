"""
Vulkan pass that records the skybox draw.

The sky is a cube drawn *after* the scene, at the far plane, with the depth
test on (LEQUAL) and depth writes off — the standard "draw it late" recipe,
and the cheaper one: every fragment covered by scene geometry is rejected by
the early depth test, so the cubemap sampling and blending never run for the
(usually large) part of the screen the world fills. Drawing the sky first
instead would pay full shading everywhere and then overwrite most of it.

Mechanics:

* the cube lands at depth exactly 1.0 regardless of the projection's
  near/far — the vertex shader forces z = w (sky.vert.slang), so LEQUAL
  passes it only where *nothing* drew (the scene cleared depth to 1.0);
* the view matrix is the camera's with its translation column zeroed: the
  cube rotates with the camera but never translates with it, so the sky
  stays at "infinity" while the camera flies (see SkyUniformBuffer);
* this pass records a *second* rendering instance into the same attachments
  the scene pass used (RenderTargets, borrowed): color LOAD/STORE, depth
  LOAD/DONT_CARE. Rendering instances have no implicit synchronization
  between them, so the pass opens with an ordering-only pipeline barrier
  (stage/access masks, zero resource barriers — the layouts are already
  COLOR_/DEPTH_ATTACHMENT_OPTIMAL and never change).
"""

from __future__ import annotations

import ctypes
import logging
import math
import struct
from ctypes import byref, pointer
from typing import TYPE_CHECKING, override

import vulkan_py as vk
from pyglm import glm

from mosaic.engine.renderer.assets.mesh import cube_mesh
from mosaic.engine.renderer.vulkan_renderer.ubo import SkyUniformBuffer
from mosaic.engine.renderer.vulkan_renderer.vulkan_mesh import (
    MESH_VERTEX_ATTRIBUTES,
    MESH_VERTEX_BINDINGS,
    VulkanMesh,
)
from mosaic.engine.renderer.vulkan_renderer.vulkan_render_stage import RenderStage
from mosaic.engine.utils.path_utils import important_directories
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects
from mosaic.engine.utils.vulkan.graphics_pipeline import create_graphics_pipeline
from mosaic.engine.utils.vulkan.memory import create_buffer
from mosaic.engine.utils.vulkan.shader import load_shader_module
from mosaic.engine.utils.vulkan.texture import create_image
from mosaic.engine.utils.vulkan.transition_image_layout import (
    ImageLayoutTransition,
    transition_image_layout,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from _ctypes import Array

    from mosaic.engine.core.camera.camera import Camera
    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.platform.backend.vulkan.vulkan_swapchain import VulkanSwapchain
    from mosaic.engine.renderer.vulkan_renderer.render_targets import RenderTargets
    from mosaic.engine.renderer.vulkan_renderer.vulkan_cubemap import VulkanCubemap


class SkyPass(RenderStage):
    """Record the skybox cube over the scene's depth buffer."""

    _device: VulkanDevice
    _swapchain: VulkanSwapchain
    _targets: RenderTargets
    _camera: Camera
    # the cubemap upload is borrowed, not owned: SceneGpuAssets uploads it
    # once per registry ID and it outlives pass recreation
    _cubemap: VulkanCubemap
    _gpu_objects: GpuObjects
    # the sky's own geometry: a unit cube around the origin (the vertex
    # shader ignores its position beyond the rotation), uploaded once here
    _mesh: VulkanMesh
    _pipeline_layout: vk.VkPipelineLayout
    _pipeline: vk.VkPipeline
    _viewport: vk.VkViewport
    _scissor: vk.VkRect2D
    _sky_ubos: list[vk.VkBuffer]
    _sky_ubos_mapped: list[ctypes.c_void_p]
    # TEMP DEBUG (frozen-view diagnosis): staging mirrors of the UBOs — all
    # debug state is removed once the bug is found
    _sky_debug_readback: list[vk.VkBuffer]
    _sky_debug_readback_mapped: list[ctypes.c_void_p]
    # TEMP DEBUG (frozen-view diagnosis): per-image staging buffers holding
    # a small pixel block copied out of the MSAA color target after the sky
    # draw — update() averages them to see whether the *rendered image*
    # responds to camera motion at all. Only created when the frame renders
    # into MSAA targets (the 1x path's swapchain images lack TRANSFER_SRC).
    _debug_pixel_copy: bool
    _debug_pixel_images: list[vk.VkImage]
    _debug_pixels_pristine: list[bool]
    _debug_pixels: list[vk.VkBuffer]
    _debug_pixels_mapped: list[ctypes.c_void_p]
    _descriptor_pool: vk.VkDescriptorPool
    _descriptor_set_layout: vk.VkDescriptorSetLayout
    _descriptor_sets: list[vk.VkDescriptorSet]

    def __init__(
        self,
        device: VulkanDevice,
        swapchain: VulkanSwapchain,
        targets: RenderTargets,
        camera: Camera,
        command_pool: vk.VkCommandPool,
        cubemap: VulkanCubemap,
    ) -> None:
        self._device = device
        self._swapchain = swapchain
        self._targets = targets
        self._camera = camera
        self._cubemap = cubemap

        # TEMP DEBUG (frozen-view diagnosis): frame counter + spin angle for
        # the synthetic view injected in update()
        self._debug_frame = 0
        self._debug_time = 0.0

        # every GPU handle this pass allocates is registered here, so close()
        # can destroy them all in reverse registration order without a
        # hand-written list
        self._gpu_objects = GpuObjects(device.device)

        # the sky cube mesh: pass-owned, so it is re-uploaded on resize with
        # the pass (a 36-index cube makes that a non-event; unlike the scene
        # meshes it is renderer state, not scene content)
        self._mesh = VulkanMesh(device, command_pool, cube_mesh())

        self._create_descriptor_set_layout()
        self._create_graphics_pipeline()
        self._create_sky_ubos()
        self._create_descriptor_pool()
        self._create_descriptor_sets()
        self._create_debug_pixel_readback()

    @override
    def record(self, command_buffer: vk.VkCommandBuffer, image_index: int) -> None:
        # ordering-only barrier against the scene's rendering instance: the
        # two instances touch the same attachments and rendering instances
        # carry no implicit synchronization between them — without this the
        # GPU may run the sky concurrently with the scene's writes. Zero
        # resource barriers: no layout changes (both attachments are already
        # COLOR_/DEPTH_ATTACHMENT_OPTIMAL), the dependency itself is what
        # orders the sky's reads/writes after the scene's writes.
        dependency_info = vk.VkDependencyInfo(
            srcStageMask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
            | vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            dstStageMask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
            | vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            # the scene wrote color and depth; the sky loads (reads) color,
            # tests depth (reads) and writes color (the sky pixels)
            srcAccessMask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
            | vk.VkAccessFlagBits2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            dstAccessMask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
            | vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
            | vk.VkAccessFlagBits2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        )
        self._device.device.vkCmdPipelineBarrier2(command_buffer, byref(dependency_info))

        # TEMP DEBUG (frozen-view diagnosis): mirror this image's sky UBO
        # into its host-visible staging buffer; update() reads it back after
        # a queue idle to see what the GPU side actually holds. Buffer copies
        # are not allowed inside a render pass, so this sits before
        # BeginRendering
        debug_copy_region = vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=128)
        self._device.device.vkCmdCopyBuffer(
            command_buffer,
            self._sky_ubos[image_index],
            self._sky_debug_readback[image_index],
            1,
            pointer(debug_copy_region),
        )

        rendering_attachment_info = vk.VkRenderingAttachmentInfo(
            imageView=self._targets.color_image_view(image_index),
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            # LOAD, not CLEAR: the scene's image is already there — the sky
            # draws over it, keeping every scene pixel
            loadOp=vk.VkAttachmentLoadOp.VK_ATTACHMENT_LOAD_OP_LOAD,
            storeOp=vk.VkAttachmentStoreOp.VK_ATTACHMENT_STORE_OP_STORE,
        )

        depth_attachment_info = vk.VkRenderingAttachmentInfo(
            imageView=self._targets.depth_image_view,
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            # LOAD: the depth test needs the scene's depth buffer (the scene
            # pass stores it, not DONT_CARE, for exactly this reason)
            loadOp=vk.VkAttachmentLoadOp.VK_ATTACHMENT_LOAD_OP_LOAD,
            # DONT_CARE: nothing reads depth after the sky — PresentTargets
            # and the presentation engine only care about color
            storeOp=vk.VkAttachmentStoreOp.VK_ATTACHMENT_STORE_OP_DONT_CARE,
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

        self._device.device.vkCmdBindPipeline(
            command_buffer,
            vk.VkPipelineBindPoint.VK_PIPELINE_BIND_POINT_GRAPHICS,
            self._pipeline,
        )

        self._device.device.vkCmdSetViewport(command_buffer, 0, 1, pointer(self._viewport))
        self._device.device.vkCmdSetScissor(command_buffer, 0, 1, pointer(self._scissor))

        # the sky cube is a single mesh: bind its buffers once, no draw loop
        vertex_buffers = (vk.VkBuffer * 1)(self._mesh.vertex_buffer)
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
            self._mesh.index_buffer,
            0,
            vk.VkIndexType.VK_INDEX_TYPE_UINT32,
        )

        descriptor_sets: Array[vk.VkDescriptorSet] = (vk.VkDescriptorSet * 1)(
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

        self._device.device.vkCmdDrawIndexed(
            command_buffer,
            self._mesh.index_count,  # index count
            1,  # instance count
            0,  # first index
            0,  # vertex offset
            0,  # first instance
        )

        self._device.device.vkCmdEndRendering(command_buffer)

        # TEMP DEBUG (frozen-view diagnosis): copy a small block of pixels
        # out of this image's color target so update() can log the average
        # color of the *rendered* frame — the ground truth for "does the
        # picture respond to the camera at all". vkCmdCopyImageToBuffer
        # rejects multisampled sources (VUID-vkCmdCopyImageToBuffer-srcImage-
        # 07973), so the MSAA target is first *resolved* into a single-sample
        # debug image, and the block is copied from that. Only meaningful
        # with MSAA targets (the 1x swapchain images lack TRANSFER_SRC),
        # hence the flag. Layouts are restored around the sequence: the MSAA
        # image goes back to COLOR_ATTACHMENT_OPTIMAL because PresentTargets'
        # resolve expects that, and the debug image ends in UNDEFINED so the
        # next frame's transition starts from a matching layout.
        if self._debug_pixel_copy:
            msaa_image = self._targets.multisampled_color_images[image_index]
            debug_image = self._debug_pixel_images[image_index]
            extent = self._swapchain.swapchain_extent
            pixel_subresource = vk.VkImageSubresourceLayers(
                aspectMask=vk.VkImageAspectFlagBits.VK_IMAGE_ASPECT_COLOR_BIT,
                mipLevel=0,
                baseArrayLayer=0,
                layerCount=1,
            )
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
            if self._debug_pixels_pristine[image_index]:
                # first frame for this image only: the image starts in
                # UNDEFINED (its creation layout), and newLayout must never
                # be UNDEFINED (VUID-VkImageMemoryBarrier2-newLayout-01198),
                # so the UNDEFINED side always stays in oldLayout
                transition_image_layout(
                    device=self._device.device,
                    command_buffer=command_buffer,
                    image=debug_image,
                    transition=ImageLayoutTransition(
                        old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_UNDEFINED,
                        new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                        dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                        dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    ),
                )
                self._debug_pixels_pristine[image_index] = False
            resolve = vk.VkImageResolve(
                srcSubresource=pixel_subresource,
                srcOffset=vk.VkOffset3D(x=0, y=0, z=0),
                dstSubresource=pixel_subresource,
                dstOffset=vk.VkOffset3D(x=0, y=0, z=0),
                extent=vk.VkExtent3D(width=extent.width, height=extent.height, depth=1),
            )
            self._device.device.vkCmdResolveImage(
                command_buffer,
                msaa_image,
                vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                debug_image,
                vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1,
                pointer(resolve),
            )
            transition_image_layout(
                device=self._device.device,
                command_buffer=command_buffer,
                image=debug_image,
                transition=ImageLayoutTransition(
                    old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
                    src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                ),
            )
            pixel_copy = vk.VkBufferImageCopy(
                bufferOffset=0,
                bufferRowLength=0,
                bufferImageHeight=0,
                imageSubresource=pixel_subresource,
                imageOffset=vk.VkOffset3D(x=8, y=8, z=0),
                imageExtent=vk.VkExtent3D(width=8, height=8, depth=1),
            )
            self._device.device.vkCmdCopyImageToBuffer(
                command_buffer,
                debug_image,
                vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                self._debug_pixels[image_index],
                1,
                pointer(pixel_copy),
            )
            # leave the debug image in TRANSFER_DST_OPTIMAL — the layout the
            # next frame's resolve wants as its destination (transitioning
            # *to* UNDEFINED is illegal, VUID-...newLayout-01198)
            transition_image_layout(
                device=self._device.device,
                command_buffer=command_buffer,
                image=debug_image,
                transition=ImageLayoutTransition(
                    old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
                    dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_NONE,
                    src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                ),
            )
            transition_image_layout(
                device=self._device.device,
                command_buffer=command_buffer,
                image=msaa_image,
                transition=ImageLayoutTransition(
                    old_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    new_layout=vk.VkImageLayout.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    src_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_TRANSFER_READ_BIT,
                    dst_access_mask=vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
                    | vk.VkAccessFlagBits2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                    src_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    dst_stage_mask=vk.VkPipelineStageFlagBits2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                ),
            )

    @override
    def update(self, image_index: int) -> None:
        # rotation-only view: the camera's matrix with the translation
        # column zeroed — the sky must rotate with the camera but never
        # translate with it (column 3 of a column-major mat4 is the
        # translation)
        view = glm.mat4(self._camera.view_matrix)
        view[3] = glm.vec4(0.0, 0.0, 0.0, 1.0)
        proj = self._camera.projection_matrix(
            # same live-aspect reasoning as the scene pass's camera UBO
            self._swapchain.swapchain_extent.width / self._swapchain.swapchain_extent.height,
        )

        packed_sky = SkyUniformBuffer(view=view, proj=proj).to_bytes()
        ctypes.memmove(
            self._sky_ubos_mapped[image_index],
            packed_sky,
            len(packed_sky),
        )

        # TEMP DEBUG: (1) did the memmove land in the mapped memory at all?
        cpu_readback = ctypes.string_at(self._sky_ubos_mapped[image_index], len(packed_sky))
        cpu_write_ok = cpu_readback == packed_sky
        # TEMP DEBUG: (2) what does the GPU side hold? The staging copy for
        # this image was recorded in an earlier frame's command buffer; the
        # queue idle guarantees it has executed before the mirror is read.
        # The mirror lags the current pack by the in-flight frames, so the
        # signal is whether gpu_angle *advances* between log lines (fresh)
        # or stays put (stale). The camera's yaw/pitch ride along so the
        # logs also show whether the camera itself is turning.
        self._debug_frame += 1
        if self._debug_frame % 30 == 0:
            self._device.device.vkQueueWaitIdle(self._device.graphics_queue)
            gpu_bytes = ctypes.string_at(
                self._sky_debug_readback_mapped[image_index], len(packed_sky)
            )
            gpu_col0 = struct.unpack("<4f", gpu_bytes[0:16])
            packed_col0 = struct.unpack("<4f", packed_sky[0:16])
            # TEMP DEBUG: average color of the 8x8 pixel block copied out of
            # the rendered image (all samples averaged together — the mean is
            # layout-invariant). If this moves while yaw/pitch move, the
            # rendered picture responds to the camera; if it is frozen while
            # the UBO is fresh, the draw ignores the UBO.
            pixel_avg = "n/a"
            if self._debug_pixel_copy:
                pixel_bytes = ctypes.string_at(self._debug_pixels_mapped[image_index])
                avg_r = sum(pixel_bytes[0::4]) / max(1, len(pixel_bytes[0::4]))
                avg_g = sum(pixel_bytes[1::4]) / max(1, len(pixel_bytes[1::4]))
                avg_b = sum(pixel_bytes[2::4]) / max(1, len(pixel_bytes[2::4]))
                pixel_avg = f"({avg_r:.1f}, {avg_g:.1f}, {avg_b:.1f})"
            logger.info(
                "[SKYDBG] img=%d frame=%d yaw=%.2f pitch=%.2f cpu_write_ok=%s "
                "gpu_angle=%.3f packed_angle=%.3f pixels=%s",
                image_index,
                self._debug_frame,
                self._camera.yaw,
                self._camera.pitch,
                cpu_write_ok,
                math.atan2(gpu_col0[1], gpu_col0[0]),
                math.atan2(packed_col0[1], packed_col0[0]),
                pixel_avg,
            )

    @override
    def resize(self, width: int = 0, height: int = 0) -> None:
        """
        Resize the sky pass.

        Args:
            width (int, optional): Width of the rendering area.
                                   If left at 0, the swapchain extent is used.
            height (int, optional): Height of the rendering area.
                                    If left at 0, the swapchain extent is used.

        """
        # same viewport/scissor pattern as the scene pass (height flipped
        # for the GL-style convention)
        self._viewport = vk.VkViewport(
            x=0.0,
            y=float(self._swapchain.swapchain_extent.height if height == 0 else height),
            width=float(self._swapchain.swapchain_extent.width if width == 0 else width),
            height=-float(self._swapchain.swapchain_extent.height if height == 0 else height),
            minDepth=0.0,
            maxDepth=1.0,
        )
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

        The cubemap is *borrowed* from the renderer (SceneGpuAssets) and the
        attachments from RenderTargets — neither is closed here. Only the
        sky cube mesh, the pipeline and the UBO/descriptor state are.
        """
        self._mesh.close()
        self._gpu_objects.close()

    def _create_descriptor_set_layout(self) -> None:
        # the bindings must match the shader's layout declarations
        # (sky.vert.slang / sky.frag.slang): binding 0 = sky UBO (rotation
        # view + projection, vertex stage only), binding 1 = the cubemap,
        # binding 2 = its sampler (fragment stage)
        sky_ubo_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_VERTEX_BIT,
        )

        cubemap_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=1,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        sampler_layout_binding = vk.VkDescriptorSetLayoutBinding(
            binding=2,
            descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptorCount=1,
            stageFlags=vk.VkShaderStageFlagBits.VK_SHADER_STAGE_FRAGMENT_BIT,
        )

        bindings = (vk.VkDescriptorSetLayoutBinding * 3)(
            sky_ubo_layout_binding,
            cubemap_layout_binding,
            sampler_layout_binding,
        )

        layout_info = vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=len(bindings), pBindings=bindings
        )

        descriptor_set_layout = vk.VkDescriptorSetLayout()
        check(
            self._device.device.vkCreateDescriptorSetLayout(
                layout_info,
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
        vert_module = load_shader_module(self._device.device, shader_dir / "sky.vert.spv")
        frag_module = load_shader_module(self._device.device, shader_dir / "sky.frag.spv")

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
            # the full vertex binding (stride 32: position, normal, uv — the
            # cube_mesh layout), but only the position *attribute*: sky.vert
            # consumes location 0 alone, and declaring the unused ones would
            # trip the "attribute not consumed by vertex shader" validation
            # warning
            bindings=MESH_VERTEX_BINDINGS,
            attributes=(MESH_VERTEX_ATTRIBUTES[0],),
            descriptor_set_layouts=(self._descriptor_set_layout,),
            color_formats=(self._swapchain.swapchain_format,),
            depth_format=self._targets.depth_format,
            # the sky is drawn *after* the scene: the depth test keeps it
            # out of every pixel the world already filled, and the sky never
            # writes depth (nothing behind it needs testing)
            depth_test_enable=True,
            depth_write_enable=False,
            # LEQUAL: the cube sits at depth exactly 1.0 (z = w in the
            # vertex shader) and the scene cleared depth to 1.0 — LESS
            # would reject the sky everywhere
            depth_compare_op=vk.VkCompareOp.VK_COMPARE_OP_LESS_OR_EQUAL,
            # the camera sits *inside* the cube: the faces we see are its
            # back faces, so the default back-face culling would cull
            # everything — draw both sides instead (the front faces land at
            # the same depth 1.0 and are simply overwritten)
            cull_mode=vk.VkCullModeFlagBits.VK_CULL_MODE_NONE,
            # the sample count must match the attachments this pass renders
            # into (RenderTargets owns them, the scene pass drew with this
            # same count)
            multisample=self._targets.sample_count,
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

        # viewport/scissor: same construction as resize() (the initial values
        # come from the current swapchain extent)
        self.resize()

    def _create_sky_ubos(self) -> None:
        """
        Create the per-image sky-UBO buffers (rotation view + projection).

        One buffer per swapchain image — the same in-flight reasoning as the
        scene pass's camera buffers: each image gets its own copy (2-3
        frames in flight) and update() writes only the acquired image's.
        """
        size = len(SkyUniformBuffer(glm.mat4(1.0), glm.mat4(1.0)).to_bytes())

        self._sky_ubos = []
        self._sky_ubos_mapped = []
        # TEMP DEBUG (frozen-view diagnosis): per-image staging buffers that
        # mirror the sky UBO via vkCmdCopyBuffer; update() reads them back to
        # see what the GPU side actually holds
        self._sky_debug_readback = []
        self._sky_debug_readback_mapped = []

        for _ in self._swapchain.swapchain_images:
            (buffer, buffer_memory) = create_buffer(
                data_length=size,
                device=self._device,
                usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                # TEMP DEBUG: TRANSFER_SRC lets record() copy the UBO into
                # the staging buffer below (diagnosis only)
                | vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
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

            self._sky_ubos.append(buffer)
            self._sky_ubos_mapped.append(mapped)

            self._gpu_objects.add(
                buffer, lambda handle: self._device.device.vkDestroyBuffer(handle, None)
            )
            self._gpu_objects.add(buffer_memory, self._unmap_and_free_memory)

            # TEMP DEBUG: host-visible staging mirror of this image's UBO
            (debug_buffer, debug_memory) = create_buffer(
                data_length=size,
                device=self._device,
                usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                properties=(
                    vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                ),
            )
            debug_mapped = ctypes.c_void_p()
            check(
                result=self._device.device.vkMapMemory(
                    debug_memory,
                    0,
                    size,
                    0,
                    ctypes.byref(debug_mapped),
                ),
                op="vkMapMemory",
            )
            self._sky_debug_readback.append(debug_buffer)
            self._sky_debug_readback_mapped.append(debug_mapped)
            self._gpu_objects.add(
                debug_buffer, lambda handle: self._device.device.vkDestroyBuffer(handle, None)
            )
            self._gpu_objects.add(debug_memory, self._unmap_and_free_memory)

    def _create_debug_pixel_readback(self) -> None:
        """
        TEMP DEBUG (frozen-view diagnosis): per-image staging buffers.

        They receive an 8x8 pixel block copied out of a single-sample debug
        image that the MSAA color target is resolved into after the sky draw
        (see record()) — vkCmdCopyImageToBuffer rejects multisampled sources,
        so the resolve is the only valid way to read the picture back. Only
        meaningful when the frame renders into MSAA targets: at 1x the color
        attachment is the swapchain image itself, which lacks TRANSFER_SRC.
        """
        self._debug_pixel_copy = self._targets.multisampled
        self._debug_pixel_images = []
        # per image: True until its first debug sequence has run (the image
        # then stays in TRANSFER_DST_OPTIMAL, ready for the next resolve)
        self._debug_pixels_pristine = [True] * len(self._swapchain.swapchain_images)
        self._debug_pixels = []
        self._debug_pixels_mapped = []
        if not self._debug_pixel_copy:
            logger.warning(
                "[SKYDBG] pixel readback disabled: frame renders at 1x "
                "(launch with --samples 4 to enable it)"
            )
            return

        # one 8x8 RGBA block per swapchain image (the copy source is the
        # single-sample resolve target, so no per-sample expansion)
        size = 8 * 8 * 4
        extent = self._swapchain.swapchain_extent

        for _ in self._swapchain.swapchain_images:
            # a bare image is enough — resolve/copy work on the image itself,
            # no view needed
            (debug_image, debug_memory) = create_image(
                self._device,
                extent.width,
                extent.height,
                vk.VkImageTiling.VK_IMAGE_TILING_OPTIMAL,
                vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | vk.VkImageUsageFlagBits.VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                vk.VkMemoryPropertyFlagBits.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                self._swapchain.swapchain_format,
            )
            (buffer, buffer_memory) = create_buffer(
                data_length=size,
                device=self._device,
                usage=vk.VkBufferUsageFlagBits.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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
            self._debug_pixel_images.append(debug_image)
            self._debug_pixels.append(buffer)
            self._debug_pixels_mapped.append(mapped)
            # the bag unwinds image -> memory in the safe order; the buffer
            # keeps the file's existing map/unmap-aware registration
            self._gpu_objects.add_image(debug_image, debug_memory)
            self._gpu_objects.add(
                buffer, lambda handle: self._device.device.vkDestroyBuffer(handle, None)
            )
            self._gpu_objects.add(buffer_memory, self._unmap_and_free_memory)

    def _create_descriptor_pool(self) -> None:
        # one set per swapchain image: one sky UBO, one cubemap view and one
        # sampler per set
        set_count = len(self._swapchain.swapchain_images)

        uniform_buffer_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            descriptorCount=set_count,
        )
        sampled_image_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            descriptorCount=set_count,
        )
        sampler_pool_size = vk.VkDescriptorPoolSize(
            type=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_SAMPLER,
            descriptorCount=set_count,
        )

        pool_size = (vk.VkDescriptorPoolSize * 3)(
            uniform_buffer_pool_size,
            sampled_image_pool_size,
            sampler_pool_size,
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

        layouts: Array[vk.VkDescriptorSetLayout] = (vk.VkDescriptorSetLayout * image_count)(
            *([self._descriptor_set_layout] * image_count)
        )

        alloc_info = vk.VkDescriptorSetAllocateInfo(
            descriptorPool=self._descriptor_pool,
            descriptorSetCount=image_count,
            pSetLayouts=layouts,
        )

        descriptor_sets: Array[vk.VkDescriptorSet] = (vk.VkDescriptorSet * image_count)()
        check(
            result=self._device.device.vkAllocateDescriptorSets(alloc_info, descriptor_sets),
            op="vkAllocateDescriptorSets",
        )
        self._descriptor_sets = list(descriptor_sets)

        # one write per binding per image: the sky UBO (this image's own
        # buffer), the cubemap view (SHADER_READ_ONLY — the upload left it
        # there) and its sampler
        cubemap_image_info = vk.VkDescriptorImageInfo(
            sampler=self._cubemap.sampler,
            imageView=self._cubemap.image_view,
            imageLayout=vk.VkImageLayout.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        )
        # the size of one sky UBO, from a template pack (the same pattern
        # the scene pass uses for its camera/lights ranges)
        sky_range = len(SkyUniformBuffer(glm.mat4(1.0), glm.mat4(1.0)).to_bytes())

        write_list = []
        for image_index in range(image_count):
            sky_buffer_info = vk.VkDescriptorBufferInfo(
                buffer=self._sky_ubos[image_index],
                offset=0,
                range=sky_range,
            )
            write_list.append(
                vk.VkWriteDescriptorSet(
                    dstSet=self._descriptor_sets[image_index],
                    dstBinding=0,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    pBufferInfo=pointer(sky_buffer_info),
                )
            )
            write_list.append(
                vk.VkWriteDescriptorSet(
                    dstSet=self._descriptor_sets[image_index],
                    dstBinding=1,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    pImageInfo=pointer(cubemap_image_info),
                )
            )
            write_list.append(
                vk.VkWriteDescriptorSet(
                    dstSet=self._descriptor_sets[image_index],
                    dstBinding=2,
                    dstArrayElement=0,
                    descriptorCount=1,
                    descriptorType=vk.VkDescriptorType.VK_DESCRIPTOR_TYPE_SAMPLER,
                    pImageInfo=pointer(cubemap_image_info),
                )
            )

        # one batched update: the driver copies the struct contents at call
        # time, so everything the writes point into only needs to outlive
        # the call (vkUpdateDescriptorSets returns void — nothing to check)
        writes = (vk.VkWriteDescriptorSet * len(write_list))(*write_list)
        self._device.device.vkUpdateDescriptorSets(
            len(write_list),
            writes,
            0,
            None,
        )

    def _unmap_and_free_memory(self, memory: vk.VkDeviceMemory) -> None:
        """Unmap mapped memory, then release it (the order Vulkan requires)."""
        self._device.device.vkUnmapMemory(memory)
        self._device.device.vkFreeMemory(memory, None)
