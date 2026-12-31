// Vertex layout locations are fixed by MESH_VERTEX_ATTRIBUTES (vulkan_mesh.py):
// pos = 0, normal = 1, uv = 2, tangent = 3 (w = handedness sign).
struct VSInput {
    [[vk::location(0)]] float3 inPosition;
    [[vk::location(1)]] float3 inNormal;
    [[vk::location(2)]] float2 inUV;
    // xyz = tangent, w = UV handedness — the tangent-space frame the
    // fragment stage builds its normal mapping from (PBR_PLAN.md §4)
    [[vk::location(3)]] float4 inTangent;
};

// Per-draw material data as a push constant (112 bytes) — the per-entity
// half of what used to be the entity UBO (PBR_PLAN.md §6). The vec3s share
// each 16-byte vec4 with a scalar parameter, so there is no padding and
// the layout is identical under any struct-packing rule — the Python packer
// in ubo.py (MaterialPush) mirrors this byte for byte. The vertex stage
// reads only `model`; the fragment stage decodes the parameter vec4s (same
// block, same bytes).
struct EntityParams {
    float4x4 model;
    float4 base_color_rough;   // rgb = base color, a = roughness
    float4 metallic_emissive;  // x = metallic, yzw = emissive
    float4 material;           // x = flags bitmask, yzw = reserved
};

// Per-image camera UBO (binding 0): view + projection + eye position. The
// vertex stage reads only the matrices; the fragment stage declares the
// same struct and reads `eye` (view direction for PBR). The eye vec3 is
// padded to a vec4 (w reserved, zero) so the block is 144 bytes — a
// multiple of 16 under any packing rule.
struct CameraUbo {
    float4x4 view;
    float4x4 proj;
    float4 eye;  // xyz = world-space camera position
};

// push constants (no binding): per-entity model matrix + material
// parameters, packed per draw by ScenePass. Slang lays this out under
// std430, which is exactly what MaterialPush packs
[[vk::push_constant]]
EntityParams entity;

// binding 0: per-swapchain-image camera (view + projection, bundled since
// they always change together)
[[vk::binding(0, 0)]]
ConstantBuffer<CameraUbo> camera_ubo;

struct VertexOutput {
    float4 pos : SV_Position;
    float3 world_pos;
    float3 world_normal;
    float2 uv;
    // xyz = world-space tangent, w = handedness — the tangent-space frame
    // the fragment stage builds its normal-mapping TBN from
    float4 world_tangent;
};

[shader("vertex")]
VertexOutput main(VSInput input) {
    VertexOutput output;
    float4 world_pos = mul(entity.model, float4(input.inPosition, 1.0));
    output.world_pos = world_pos.xyz;
    float4 view_pos = mul(camera_ubo.view, world_pos);
    output.pos = mul(camera_ubo.proj, view_pos);

    // world-space normal/tangent: the upper-left 3x3 of the model matrix is
    // the correct transform only for rotation + *uniform* scale, which is
    // all EntityStore composes today. Non-uniform scale would need the
    // inverse-transpose ("normal matrix") — the documented upgrade path.
    // mul() rather than `*`: Slang defines no mat*vec overload.
    float3x3 world_3x3 = float3x3(
        entity.model[0].xyz,
        entity.model[1].xyz,
        entity.model[2].xyz
    );
    output.world_normal = normalize(mul(world_3x3, input.inNormal));

    output.uv = input.inUV;

    // world-space tangent: the same 3x3 caveat as the normal above. The
    // handedness sign rides in w, untouched — it is a per-attribute
    // constant, not a direction
    output.world_tangent = float4(normalize(mul(world_3x3, input.inTangent.xyz)), input.inTangent.w);
    return output;
}