struct VertexOutput {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 dir;
};

// binding 1: the cubemap image (the sampler is a separate binding — Slang's
// combined SamplerCube alias is not part of the documented core module, so
// the texture and sampler are declared apart, the standard pattern)
[[vk::binding(1, 0)]]
TextureCube<float4> skybox;

// binding 2: the sampler for the cubemap above
[[vk::binding(2, 0)]]
SamplerState sky_sampler;

[shader("fragment")]
float4 main(VertexOutput inVert) : SV_Target
{
    // sample the cubemap along the interpolated world direction — the sky
    // is infinitely far away, so the direction alone picks the texel
    return skybox.Sample(sky_sampler, normalize(inVert.dir));
}