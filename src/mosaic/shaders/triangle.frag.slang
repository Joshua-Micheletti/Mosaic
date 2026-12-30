struct VertexOutput {
    float4 pos : SV_Position;
    float3 world_pos;
    float3 world_normal;
    float2 uv;
};

// Same structs the vertex stage declares — identical bytes, shared bindings
// (entity_ubo binding 0). The fragment stage reads the material's parameter
// vec4s from the entity UBO; the vec3s share each vec4 with a scalar
// (base_color+roughness, metallic+emissive), so there is no padding and
// the layout is identical under any packing rule. Only base_color and
// emissive are read by the flat shading model; roughness/metallic ride
// along for the PBR future.
struct EntityUbo {
    float4x4 model;
    float4 base_color_rough;   // rgb = base color, a = roughness
    float4 metallic_emissive;  // x = metallic, yzw = emissive
};

// binding 2: texture + sampler (bindings 0/1 are the entity/camera UBOs)
[[vk::binding(2, 0)]]
Sampler2D texture;

// One point light. Each vec3+float pair fills exactly 16 bytes, so the
// layout is identical under std140/std430 — the Python packer in ubo.py
// mirrors it byte for byte (32 bytes per light).
struct LightUbo {
    float3 position;
    float intensity;
    float3 color;
    float cutoff;
};

// binding 3: per-image lights UBO. A fixed-size array keeps the loop
// branchless; unused slots are packed with zero intensity (and a harmless
// cutoff of 1) so every slot contributes exactly zero without a branch.
// MAX_LIGHTS must stay in sync with ubo.py (16).
struct LightsUbo {
    LightUbo lights[16];
    int light_count;
    int _tail[3];
};

[[vk::binding(3, 0)]]
ConstantBuffer<LightsUbo> lights_ubo;

[[vk::binding(0, 0)]]
ConstantBuffer<EntityUbo> entity_ubo;

// Placeholder ambient — stands in for the eventual IBL/indirect term
// (lighting-and-materials.md §4); without it, unlit faces go pure black.
static const float3 AMBIENT = 0.03;

[shader("fragment")]
float4 main(VertexOutput inVert) : SV_Target
{
    float3 base_color = entity_ubo.base_color_rough.rgb;
    float3 emissive = entity_ubo.metallic_emissive.yzw;
    float3 albedo = texture.Sample(inVert.uv).rgb * base_color;

    float3 N = normalize(inVert.world_normal);

    float3 color = albedo * AMBIENT;

    for (int i = 0; i < 16; i++) {
        LightUbo light = lights_ubo.lights[i];

        // Guard the division so a zero-length direction can never produce a
        // NaN that would poison the accumulation even at zero intensity.
        float3 to_light = light.position - inVert.world_pos;
        float dist = max(length(to_light), 1e-4);
        float3 L = to_light / dist;

        // Smooth cutoff at the light's range (no hard edge), times an
        // inverse-square falloff with +1 so d=0 can't divide by zero.
        float falloff = clamp(1.0 - pow(dist / light.cutoff, 4.0), 0.0, 1.0);
        float attenuation = falloff * falloff / (dist * dist + 1.0);
        float3 radiance = light.color * light.intensity * attenuation;

        // Flat shading: plain Lambert diffuse, no specular term. Zero-
        // intensity padding slots multiply everything by exactly zero.
        float ndotl = max(dot(N, L), 0.0);
        color += albedo * ndotl * radiance;
    }

    // Self-illuminating surfaces. Additive only — emissive lights nothing
    // else (no GI), which is exactly what the plan promises.
    color += emissive;

    return float4(color, 1.0);
}