struct VSInput {
    [[vk::location(0)]] float3 inPosition;
    [[vk::location(1)]] float3 inColor;
    [[vk::location(2)]] float2 inUV;
};

struct ModelUbo {
    float4x4 model;
};

struct CameraUbo {
    float4x4 view;
    float4x4 proj;
};

// binding 0: per-entity model matrix (see ubo.py / ScenePass)
[[vk::binding(0, 0)]]
ConstantBuffer<ModelUbo> model_ubo;

// binding 1: per-swapchain-image camera (view + projection bundled, since
// they always change together)
[[vk::binding(1, 0)]]
ConstantBuffer<CameraUbo> camera_ubo;

struct VertexOutput {
    float4 pos : SV_Position;
    float3 color;
    float2 uv;
};

[shader("vertex")]
VertexOutput main(VSInput input) {
    VertexOutput output;
    float4 world_pos = mul(model_ubo.model, float4(input.inPosition, 1.0));
    float4 view_pos = mul(camera_ubo.view, world_pos);
    output.pos = mul(camera_ubo.proj, view_pos);
    output.color = input.inColor;
    output.uv = input.inUV;
    return output;
}