"""Graphics pipeline builder."""

from __future__ import annotations

from ctypes import byref, c_int32, c_void_p, cast, pointer
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.path_utils import important_directories
from mosaic.engine.utils.vulkan.debug import check
from mosaic.engine.utils.vulkan.shader import load_shader_module

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice
    from mosaic.engine.utils.vulkan.gpu_objects import GpuObjects


def create_graphics_pipeline(
    device: VulkanDevice,
    *,
    stages: Sequence[vk.VkPipelineShaderStageCreateInfo],
    color_formats: Sequence[vk.VkFormat],
    bindings: Sequence[vk.VkVertexInputBindingDescription] = (),
    attributes: Sequence[vk.VkVertexInputAttributeDescription] = (),
    descriptor_set_layouts: Sequence[vk.VkDescriptorSetLayout] = (),
    push_constant_ranges: Sequence[vk.VkPushConstantRange] = (),
    topology: vk.VkPrimitiveTopology = vk.VkPrimitiveTopology.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    polygon_mode: vk.VkPolygonMode = vk.VkPolygonMode.VK_POLYGON_MODE_FILL,
    cull_mode: vk.VkCullModeFlagBits = vk.VkCullModeFlagBits.VK_CULL_MODE_BACK_BIT,
    front_face: vk.VkFrontFace = vk.VkFrontFace.VK_FRONT_FACE_COUNTER_CLOCKWISE,
    line_width: float = 1.0,
    depth_test_enable: bool = True,
    depth_write_enable: bool = True,
    depth_compare_op: vk.VkCompareOp = vk.VkCompareOp.VK_COMPARE_OP_LESS,
    blend_attachments: Sequence[vk.VkPipelineColorBlendAttachmentState] | None = None,
    multisample: vk.VkSampleCountFlagBits = vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
    dynamic_states: Sequence[vk.VkDynamicState] = (
        vk.VkDynamicState.VK_DYNAMIC_STATE_VIEWPORT,
        vk.VkDynamicState.VK_DYNAMIC_STATE_SCISSOR,
    ),
    depth_format: vk.VkFormat | None = None,
) -> tuple[vk.VkPipelineLayout, vk.VkPipeline]:
    """
    Create a graphics pipeline layout and graphics pipeline.

    Generalized builder shared by render passes: every parameter defaults to
    the opaque, depth-tested, back-face-culled triangle pipeline the engine
    started with, so a pass only overrides what its content needs. Vertex
    input is fully caller-supplied — passes drawing a VulkanMesh should pass
    MESH_VERTEX_BINDINGS/MESH_VERTEX_ATTRIBUTES (from vulkan_mesh.py) so the
    pipeline description and the vertex packing stay in sync.

    The pipeline always uses dynamic rendering (no render pass or framebuffer
    object). The caller owns the returned layout and pipeline and must
    destroy them (pipeline first), and owns the shader modules inside
    `stages`, which must be destroyed after this call.

    Args:
        device: The Vulkan device.
        stages: Shader stages (vertex, fragment, ...) as
            VkPipelineShaderStageCreateInfo structs.
        color_formats: Color attachment formats for dynamic rendering;
            empty for depth-only pipelines.
        bindings: Vertex input binding descriptions; empty for pipelines
            without vertex input.
        attributes: Vertex input attribute descriptions.
        descriptor_set_layouts: Set layouts for the pipeline layout, in
            binding order.
        push_constant_ranges: Push constant ranges for the pipeline layout.
        topology: Primitive topology to assemble.
        polygon_mode: Rasterization polygon mode.
        cull_mode: Faces to cull (VK_CULL_MODE_NONE disables culling).
        front_face: Front-face winding order.
        line_width: Line width used for line primitives.
        depth_test_enable: Enable the depth test.
        depth_write_enable: Enable depth writes.
        depth_compare_op: Depth comparison operation.
        blend_attachments: Per-attachment color blend state; None uses one
            opaque attachment writing all color channels.
        multisample: Rasterization sample count.
        dynamic_states: Pipeline dynamic states; defaults to viewport and
            scissor, which passes set per frame.
        depth_format: Depth attachment format for dynamic rendering; None
            means no depth attachment.

    Returns:
        tuple: The created (pipeline layout, pipeline).

    """
    # store the stages in an array for the pipeline creation info
    stage_array = (vk.VkPipelineShaderStageCreateInfo * len(stages))(*stages)

    # vertex input: zero-length arrays are fine for pipelines without vertex
    # input — the counts tell the driver which entries are read
    binding_array = (vk.VkVertexInputBindingDescription * len(bindings))(*bindings)
    attribute_array = (vk.VkVertexInputAttributeDescription * len(attributes))(*attributes)

    vertex_input = vk.VkPipelineVertexInputStateCreateInfo(
        vertexBindingDescriptionCount=len(bindings),
        pVertexBindingDescriptions=binding_array,
        vertexAttributeDescriptionCount=len(attributes),
        pVertexAttributeDescriptions=attribute_array,
    )

    # define the metadata of the pipeline,
    # for example the primitive to use to render the vertices
    input_assembly = vk.VkPipelineInputAssemblyStateCreateInfo(
        topology=topology,
    )

    # define the dynamic states for the pipeline
    # allowing the user to change these configurations at runtime
    # without recreating the pipeline
    dynamic_state_array = (c_int32 * len(dynamic_states))(*dynamic_states)
    dynamic_state = vk.VkPipelineDynamicStateCreateInfo(
        dynamicStateCount=len(dynamic_states), pDynamicStates=dynamic_state_array
    )

    # create the viewport state (simple here cause of dynamic states)
    viewport_state = vk.VkPipelineViewportStateCreateInfo(viewportCount=1, scissorCount=1)

    # define the rasterizer, which converts the vertices into fragments
    rasterizer = vk.VkPipelineRasterizationStateCreateInfo(
        # define how the fragments are generated from the vertices
        polygonMode=polygon_mode,
        # clamp the depth values instead of discarding fragments outside the near/far planes
        depthClampEnable=vk.VK_FALSE,
        rasterizerDiscardEnable=vk.VK_FALSE,
        cullMode=cull_mode,
        frontFace=front_face,
        depthBiasEnable=vk.VK_FALSE,
        lineWidth=line_width,
    )

    depth_stencil = vk.VkPipelineDepthStencilStateCreateInfo(
        depthTestEnable=vk.VK_TRUE if depth_test_enable else vk.VK_FALSE,
        depthWriteEnable=vk.VK_TRUE if depth_write_enable else vk.VK_FALSE,
        depthCompareOp=depth_compare_op,
        depthBoundsTestEnable=vk.VK_FALSE,
        stencilTestEnable=vk.VK_FALSE,
    )

    # configure the pipeline to enable hardware multisampling,
    # which can help reduce aliasing artifacts
    multisample_state = vk.VkPipelineMultisampleStateCreateInfo(
        rasterizationSamples=multisample,
    )

    if blend_attachments is None:
        # define how colors should be blended together when rendering:
        # one opaque attachment writing all color channels
        blend_attachments = (
            vk.VkPipelineColorBlendAttachmentState(
                blendEnable=0,
                colorWriteMask=vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_R_BIT
                | vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_G_BIT
                | vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_B_BIT
                | vk.VkColorComponentFlagBits.VK_COLOR_COMPONENT_A_BIT,
            ),
        )

    blend_attachment_array = (vk.VkPipelineColorBlendAttachmentState * len(blend_attachments))(
        *blend_attachments
    )
    color_blend = vk.VkPipelineColorBlendStateCreateInfo(
        attachmentCount=len(blend_attachments),
        pAttachments=blend_attachment_array,
    )

    # create the pipeline layout,
    # which defines the interface between the shader stages and the application
    # (uniforms)
    layout_array = (vk.VkDescriptorSetLayout * len(descriptor_set_layouts))(*descriptor_set_layouts)
    push_constant_array = (vk.VkPushConstantRange * len(push_constant_ranges))(
        *push_constant_ranges
    )

    pipeline_layout_info = vk.VkPipelineLayoutCreateInfo(
        setLayoutCount=len(descriptor_set_layouts),
        pSetLayouts=layout_array,
        pushConstantRangeCount=len(push_constant_ranges),
        pPushConstantRanges=push_constant_array,
    )

    pipeline_layout = vk.VkPipelineLayout()
    check(
        device.device.vkCreatePipelineLayout(
            pipeline_layout_info,
            None,
            byref(pipeline_layout),
        ),
        "vkCreatePipelineLayout",
    )

    # create the metadata for the pipeline for dynamic rendering
    color_format_array = (c_int32 * len(color_formats))(*color_formats)
    pipeline_rendering_info = vk.VkPipelineRenderingCreateInfo(
        colorAttachmentCount=len(color_formats),
        pColorAttachmentFormats=color_format_array,
        depthAttachmentFormat=(
            vk.VkFormat.VK_FORMAT_UNDEFINED if depth_format is None else depth_format
        ),
    )

    # create the pipeline with all the provided info
    pipeline_info = vk.VkGraphicsPipelineCreateInfo(
        stageCount=len(stages),
        pStages=stage_array,
        pVertexInputState=pointer(vertex_input),
        pInputAssemblyState=pointer(input_assembly),
        pViewportState=pointer(viewport_state),
        pRasterizationState=pointer(rasterizer),
        pMultisampleState=pointer(multisample_state),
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
        device.device.vkCreateGraphicsPipelines(
            vk.VkPipelineCache(0), 1, byref(pipeline_info), None, byref(pipeline)
        ),
        "vkCreateGraphicsPipelines",
    )

    return pipeline_layout, pipeline


def load_pipeline(
    device: VulkanDevice,
    gpu_objects: GpuObjects,
    *,
    vertex_shader: str,
    fragment_shader: str,
    descriptor_set_layout: vk.VkDescriptorSetLayout,
    color_format: vk.VkFormat,
    depth_format: vk.VkFormat | None = None,
    bindings: Sequence[vk.VkVertexInputBindingDescription] = (),
    attributes: Sequence[vk.VkVertexInputAttributeDescription] = (),
    multisample: vk.VkSampleCountFlagBits = vk.VkSampleCountFlagBits.VK_SAMPLE_COUNT_1_BIT,
    push_constant_ranges: Sequence[vk.VkPushConstantRange] = (),
    topology: vk.VkPrimitiveTopology = vk.VkPrimitiveTopology.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    polygon_mode: vk.VkPolygonMode = vk.VkPolygonMode.VK_POLYGON_MODE_FILL,
    cull_mode: vk.VkCullModeFlagBits = vk.VkCullModeFlagBits.VK_CULL_MODE_BACK_BIT,
    front_face: vk.VkFrontFace = vk.VkFrontFace.VK_FRONT_FACE_COUNTER_CLOCKWISE,
    line_width: float = 1.0,
    depth_test_enable: bool = True,
    depth_write_enable: bool = True,
    depth_compare_op: vk.VkCompareOp = vk.VkCompareOp.VK_COMPARE_OP_LESS,
    blend_attachments: Sequence[vk.VkPipelineColorBlendAttachmentState] | None = None,
    dynamic_states: Sequence[vk.VkDynamicState] = (
        vk.VkDynamicState.VK_DYNAMIC_STATE_VIEWPORT,
        vk.VkDynamicState.VK_DYNAMIC_STATE_SCISSOR,
    ),
) -> tuple[vk.VkPipelineLayout, vk.VkPipeline]:
    """
    Load two SPIR-V shaders and build a graphics pipeline from them.

    The whole shader-to-pipeline sequence that every pass repeats, in one
    place: resolve the shader files, load the modules, assemble the vertex
    and fragment stages, call `create_graphics_pipeline`, register the
    resulting handles for destruction, and free the shader modules (the
    driver copies what it needs from them at creation time). New pipeline
    options belong on `create_graphics_pipeline` and are forwarded here.

    Ownership: the layout and pipeline are registered with `gpu_objects`
    (layout first, so the bag destroys the pipeline before its layout) and
    must not be destroyed by the caller.

    Args:
        device: The Vulkan device.
        gpu_objects: The caller's handle bag; the handles are registered here.
        vertex_shader: SPIR-V file name of the vertex shader, relative to
            the package's shader directory.
        fragment_shader: SPIR-V file name of the fragment shader.
        descriptor_set_layout: The pass's single set layout.
        color_format: Color attachment format for dynamic rendering.
        depth_format: Depth attachment format; None means no depth.
        bindings: Vertex input binding descriptions (MESH_VERTEX_BINDINGS
            for VulkanMesh geometry).
        attributes: Vertex input attribute descriptions (pass only the
            attributes the shaders consume).
        multisample: Rasterization sample count.
        push_constant_ranges: Push constant ranges for the pipeline layout.
        topology: Primitive topology to assemble.
        polygon_mode: Rasterization polygon mode.
        cull_mode: Faces to cull (VK_CULL_MODE_NONE disables culling).
        front_face: Front-face winding order.
        line_width: Line width used for line primitives.
        depth_test_enable: Enable the depth test.
        depth_write_enable: Enable depth writes.
        depth_compare_op: Depth comparison operation.
        blend_attachments: Per-attachment color blend state; None uses one
            opaque attachment writing all color channels.
        dynamic_states: Pipeline dynamic states; defaults to viewport and
            scissor, which passes set per frame.

    Returns:
        tuple: The created (pipeline layout, pipeline).

    """
    # load the shaders (paths are package-relative, so the engine can be
    # launched from any working directory)
    shader_dir = important_directories["shaders"]
    vert_module = load_shader_module(device.device, shader_dir / vertex_shader)
    frag_module = load_shader_module(device.device, shader_dir / fragment_shader)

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

    (pipeline_layout, pipeline) = create_graphics_pipeline(
        device,
        stages=stages,
        color_formats=(color_format,),
        bindings=bindings,
        attributes=attributes,
        descriptor_set_layouts=(descriptor_set_layout,),
        push_constant_ranges=push_constant_ranges,
        topology=topology,
        polygon_mode=polygon_mode,
        cull_mode=cull_mode,
        front_face=front_face,
        line_width=line_width,
        depth_test_enable=depth_test_enable,
        depth_write_enable=depth_write_enable,
        depth_compare_op=depth_compare_op,
        blend_attachments=blend_attachments,
        multisample=multisample,
        dynamic_states=dynamic_states,
        depth_format=depth_format,
    )

    # register the layout before the pipeline so the bag destroys the
    # pipeline first (the layout must outlive the pipeline that uses it)
    gpu_objects.add(
        pipeline_layout,
        lambda handle: device.device.vkDestroyPipelineLayout(handle, None),
    )
    gpu_objects.add(
        pipeline,
        lambda handle: device.device.vkDestroyPipeline(handle, None),
    )

    # the shader modules are only needed while the pipeline is created
    device.device.vkDestroyShaderModule(vert_module, None)
    device.device.vkDestroyShaderModule(frag_module, None)

    return pipeline_layout, pipeline


def make_viewport_scissor(extent: vk.VkExtent2D) -> tuple[vk.VkViewport, vk.VkRect2D]:
    """
    Build the viewport/scissor pair covering an extent-sized framebuffer.

    Passes are built with dynamic viewport/scissor state, so they hold the
    pair as their extent-derived state and refresh it on resize; this is
    the shared construction. The viewport's height is negative (flipped)
    for the GL-style convention the engine renders with, while the scissor
    stays at the full extent.

    Args:
        extent: The framebuffer (swapchain) extent to cover.

    Returns:
        tuple: The (viewport, scissor) pair.

    """
    viewport = vk.VkViewport(
        x=0.0,
        y=float(extent.height),
        width=float(extent.width),
        height=-float(extent.height),
        minDepth=0.0,
        maxDepth=1.0,
    )
    scissor = vk.VkRect2D(
        offset=vk.VkOffset2D(x=0, y=0),
        extent=extent,
    )
    return viewport, scissor
