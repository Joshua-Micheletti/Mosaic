"""Graphics pipeline builder."""

from __future__ import annotations

from ctypes import byref, c_int32, c_void_p, cast, pointer
from typing import TYPE_CHECKING

import vulkan_py as vk

from mosaic.engine.utils.vulkan.debug import check

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mosaic.engine.platform.backend.vulkan.vulkan_device import VulkanDevice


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
        # define how colors should be blended together when rendering to the
        # framebuffer: one opaque attachment writing all color channels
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
