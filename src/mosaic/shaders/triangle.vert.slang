// Vertex layout locations are fixed by MESH_VERTEX_ATTRIBUTES (vulkan_mesh.py):
// pos = 0, normal = 1, uv = 2.
struct VSInput {
    [[vk::location(0)]] float3 inPosition;
    [[vk::location(1)]] float3 inNormal;
    [[vk::location(2)]] float2 inUV;
};

// Per-entity UBO (binding 0): model matrix + the material's surface
// parameters. The vec3s share each 16-byte vec4 with a scalar parameter
// (base_color+roughness, metallic+emissive), so there is no padding and
// the layout is identical under any struct-packing rule (std140 or
// std430) — the Python packer in ubo.py mirrors this byte for byte
// (96 bytes). The vertex stage reads only `model`; the fragment stage
// decodes the parameter vec4s (same binding, same bytes).
struct EntityUbo {
    float4x4 model;
    float4 base_color_rough;   // rgb = base color, a = roughness
    float4 metallic_emissive;  // x = metallic, yzw = emissive
};

// Per-image camera UBO (binding 1): vertex stage only — the flat shading
// model needs no eye position.
struct CameraUbo {
    float4x4 view;
    float4x4 proj;
};

// binding 0: per-entity model matrix + material parameters (ubo.py / ScenePass)
[[vk::binding(0, 0)]]
ConstantBuffer<EntityUbo> entity_ubo;

// binding 1: per-swapchain-image camera (view + projection, bundled since
// they always change together)
[[vk::binding(1, 0)]]
ConstantBuffer<CameraUbo> camera_ubo;

struct VertexOutput {
    float4 pos : SV_Position;
    float3 world_pos;
    float3 world_normal;
    float2 uv;
};

[shader("vertex")]
VertexOutput main(VSInput input) {
    VertexOutput output;
    float4 world_pos = mul(entity_ubo.model, float4(input.inPosition, 1.0));
    output.world_pos = world_pos.xyz;
    float4 view_pos = mul(camera_ubo.view, world_pos);
    output.pos = mul(camera_ubo.proj, view_pos);

    // world-space normal: the upper-left 3x3 of the model matrix is the
    // correct transform only for rotation + *uniform* scale, which is all
    // EntityStore composes today. Non-uniform scale would need the
    // inverse-transpose ("normal matrix") — the documented upgrade path.
    // mul() rather than `*`: Slang defines no mat*vec overload.
    output.world_normal = normalize(
        mul(
            float3x3(
                entity_ubo.model[0].xyz,
                entity_ubo.model[1].xyz,
                entity_ubo.model[2].xyz
            ),
            input.inNormal
        )
    );

    output.uv = input.inUV;
    return output;
}