// Vertex layout location is fixed by MESH_VERTEX_ATTRIBUTES (vulkan_mesh.py):
// pos = 0. The sky pass only draws position — normals and UVs are unused.
struct VSInput {
    [[vk::location(0)]] float3 inPosition;
};

// Per-image sky UBO (binding 0): the camera's view matrix with its
// translation column zeroed + the projection + the eye position. Same
// 144-byte layout as the camera UBO in ubo.py (CameraUniformBuffer — the
// sky reuses it), mirrored byte for byte. The eye is passed through but
// never read: the sky sits "at infinity" and has no view direction.
struct SkyUbo {
    float4x4 view;
    float4x4 proj;
    float4 eye;  // xyz = world-space camera position (unused here)
};

[[vk::binding(0, 0)]]
ConstantBuffer<SkyUbo> sky_ubo;

struct VertexOutput {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 dir;
};

[shader("vertex")]
VertexOutput main(VSInput input) {
    VertexOutput output;

    // The skybox cube is drawn at the far plane with depth writes off and
    // depth test LEQUAL, so it fills exactly the pixels nothing else drew.
    // The z = w trick puts the cube exactly ON the far plane in clip space:
    // after perspective divide, z/w = 1.0 for every fragment regardless of
    // the near/far values, so LEQUAL (<= 1.0) passes everywhere the depth
    // buffer still holds the clear value (1.0) and fails wherever scene
    // geometry wrote anything closer.
    float4 clip = mul(sky_ubo.proj, mul(sky_ubo.view, float4(input.inPosition, 1.0)));
    output.pos = float4(clip.xy, clip.w, clip.w);

    // The rotation-only view turns the cube position into the world-space
    // direction from the camera to that vertex — exactly what the cubemap
    // sampler expects. (No translation: the sky sits "at infinity".)
    //
    // The direction is the object-space position itself, with NO matrix:
    // the vertex is drawn at view-space position view*p, so the pixel showing
    // view-space direction s hits the vertex with p = view^-1 * s — and the
    // world-space direction of that pixel is exactly view^-1 * s (view maps
    // world -> view). The two cancel: world direction == p. Multiplying by
    // view (or its transpose) would apply one extra rotation and sample the
    // wrong cubemap face. This is the classic skybox identity, and it holds
    // because cube_mesh() is an axis-aligned cube centered on the origin.
    output.dir = input.inPosition;
    return output;
}