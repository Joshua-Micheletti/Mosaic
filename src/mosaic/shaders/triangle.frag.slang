struct VertexOutput {
    float4 pos : SV_Position;
    float3 world_pos;
    float3 world_normal;
    float2 uv;
    // xyz = world-space tangent, w = UV handedness — the tangent-space
    // frame the normal mapping builds its TBN from (PBR_PLAN.md §4)
    float4 world_tangent;
};

// Per-draw material data as a push constant (112 bytes) — the fragment
// stage's half of what used to be the entity UBO (PBR_PLAN.md §6). Same
// struct and same bytes as triangle.vert.slang; the Python packer in ubo.py
// (MaterialPush) mirrors this layout, so there is no padding and the layout
// is identical under any struct-packing rule. The fragment stage reads the
// material's scalars and flags; the vertex stage reads only `model`.
struct EntityParams {
    float4x4 model;
    float4 base_color_rough;   // rgb = base color, a = roughness
    float4 metallic_emissive;  // x = metallic, yzw = emissive
    float4 material;           // x = flags bitmask, yzw = reserved
};

[[vk::push_constant]]
EntityParams entity;

// Per-image camera UBO — same 144-byte layout as triangle.vert.slang's
// CameraUbo and ubo.py's CameraUniformBuffer (binding 0, shared with the
// vertex stage). The fragment stage reads only `eye`: the world-space view
// direction per fragment (PBR_PLAN.md §5).
struct CameraUbo {
    float4x4 view;
    float4x4 proj;
    float4 eye;  // xyz = world-space camera position
};

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUbo> camera_ubo;

// binding 1: albedo texture + sampler (SRGB — the hardware decodes it for
// free during sampling, see vulkan_texture.py)
[[vk::binding(1, 0)]]
Sampler2D texture;

// bindings 3-5: the optional map slots (normal / ORM / emissive). Every
// set binds all three — a material without a map points at the engine-wide
// neutral placeholder, and the flag branches below keep that placeholder
// from ever being sampled in practice (PBR_PLAN.md §3).
[[vk::binding(3, 0)]]
Sampler2D normal_texture;

[[vk::binding(4, 0)]]
Sampler2D orm_texture;

[[vk::binding(5, 0)]]
Sampler2D emissive_texture;

// One point light. Each vec3+float pair fills exactly 16 bytes, so the
// layout is identical under std140/std430 — the Python packer in ubo.py
// mirrors it byte for byte (32 bytes per light).
struct LightUbo {
    float3 position;
    float intensity;
    float3 color;
    float cutoff;
};

// binding 2: per-image lights UBO. A fixed-size array keeps the loop
// branchless; unused slots are packed with zero intensity (and a harmless
// cutoff of 1) so every slot contributes exactly zero without a branch.
// MAX_LIGHTS must stay in sync with ubo.py (16).
struct LightsUbo {
    LightUbo lights[16];
    int light_count;
    int _tail[3];
};

[[vk::binding(2, 0)]]
ConstantBuffer<LightsUbo> lights_ubo;

// Placeholder ambient — stands in for the eventual IBL/indirect term
// (lighting-and-materials.md §4); without it, unlit faces go pure black.
// Scaled by the ORM map's occlusion channel when one is bound: occlusion
// touches ambient only, the textbook rule (PBR_PLAN.md §5).
static const float3 AMBIENT = 0.03;

static const float PI = 3.141592653589793;

// GGX divides by roughness squared: a zero factor makes the NDF 0/0 at the
// highlight peak (NaN), so every roughness is clamped to this floor
static const float ROUGHNESS_MIN = 1e-3;

// guard for every vector that feeds a division (length, normalize) — a
// zero-length direction can never poison the accumulation with NaN
static const float DIR_EPS = 1e-4;

// dielectric base reflectance — the F0 of a non-metal (Schlick's 4%)
static const float3 DIELECTRIC_F0 = 0.04;

// Material flags bitmask (MaterialPush.material.x — mirrors ubo.py and
// PBR_PLAN.md §6): which texture slots hold a real upload instead of the
// placeholder. Uniform across every lane of a warp, so the branches below
// are cheap and never diverge.
static const int FLAG_NORMAL = 1;
static const int FLAG_ORM = 2;
static const int FLAG_EMISSIVE = 8;

[shader("fragment")]
float4 main(VertexOutput inVert) : SV_Target
{
    float3 albedo = texture.Sample(inVert.uv).rgb * entity.base_color_rough.rgb;
    float3 emissive = entity.metallic_emissive.yzw;
    float roughness = entity.base_color_rough.a;
    float metallic = entity.metallic_emissive.x;
    float occlusion = 1.0;
    int flags = int(entity.material.x);

    // World-space normal: the interpolated vertex normal, replaced by the
    // normal map's tangent-space normal through the TBN basis when the
    // material has one (flag bit 0).
    float3 N = normalize(inVert.world_normal);
    if ((flags & FLAG_NORMAL) != 0) {
        // tangent -> bitangent Gram-Schmidt: interpolation drifts the
        // tangent slightly off-plane, and the NDF is sensitive to a
        // non-orthonormal basis. w carries the UV handedness (+-1) — the
        // mirrored-UV case must flip B or the normals come out inverted
        float3 T = normalize(inVert.world_tangent.xyz);
        T = normalize(T - N * dot(N, T));
        float3 B = cross(N, T) * inVert.world_tangent.w;
        // tangent-space normal through the TBN basis (Slang has no
        // matrix x vector operator, so the columns sum by hand)
        float3 normal_texel = normal_texture.Sample(inVert.uv).rgb * 2.0 - 1.0;
        N = normalize(T * normal_texel.x + B * normal_texel.y + N * normal_texel.z);
    }

    // ORM map (glTF packing): R = occlusion, G = roughness factor,
    // B = metallic factor. Factors multiply the material's scalars, so a
    // white (neutral) map passes them through unchanged
    if ((flags & FLAG_ORM) != 0) {
        float3 orm = orm_texture.Sample(inVert.uv).rgb;
        occlusion = orm.r;
        roughness *= orm.g;
        metallic *= orm.b;
    }

    // emissive map multiplies the material's emissive color (flag bit 3);
    // without it the color alone is the emitted light
    if ((flags & FLAG_EMISSIVE) != 0) {
        emissive *= emissive_texture.Sample(inVert.uv).rgb;
    }

    // the world-space view direction (PBR_PLAN.md §5) and the shared GGX
    // quantities — a = roughness squared, a2 = a squared = roughness to
    // the fourth, the alpha the NDF and visibility terms both need
    float3 V = normalize(camera_ubo.eye.xyz - inVert.world_pos);
    float noV = max(dot(N, V), DIR_EPS);
    roughness = max(roughness, ROUGHNESS_MIN);
    float a = roughness * roughness;
    float a2 = a * a;

    // ambient: the flat placeholder, scaled by occlusion (the ORM R
    // channel) — the future IBL irradiance slot
    float3 color = albedo * AMBIENT * occlusion;

    for (int i = 0; i < 16; i++) {
        LightUbo light = lights_ubo.lights[i];

        // Guard the division so a zero-length direction can never produce a
        // NaN that would poison the accumulation even at zero intensity.
        float3 to_light = light.position - inVert.world_pos;
        float dist = max(length(to_light), DIR_EPS);
        float3 L = to_light / dist;

        // Smooth cutoff at the light's range (no hard edge), times an
        // inverse-square falloff with +1 so d=0 can't divide by zero.
        float falloff = clamp(1.0 - pow(dist / light.cutoff, 4.0), 0.0, 1.0);
        float attenuation = falloff * falloff / (dist * dist + 1.0);
        float3 radiance = light.color * light.intensity * attenuation;

        float noL = max(dot(N, L), 0.0);

        // Half vector — the epsilon keeps the sum off zero (L exactly
        // opposite V also forces noL to 0, so the bias never shows)
        float3 H = normalize(V + L + DIR_EPS);
        float noH = max(dot(N, H), 0.0);
        float vdh = max(dot(V, H), 0.0);

        // D — GGX / Trowbridge-Reitz normal distribution
        float d = noH * noH * (a2 - 1.0) + 1.0;
        float D = a2 / (PI * d * d);

        // V — Smith height-correlated visibility, combined with the
        // geometry term (the 0.5/(lL+lV) form already folds in the
        // 1/(4 noL noV) denominator, so the NDF result needs no further
        // division)
        float lambdaV = noL * sqrt((noV - a2 * noV) * noV + a2);
        float lambdaL = noV * sqrt((noL - a2 * noL) * noL + a2);
        float Vis = 0.5 / max(lambdaV + lambdaL, DIR_EPS);

        // F — Schlick Fresnel with F0 = lerp(0.04, albedo, metallic):
        // dielectrics reflect 4%, metals reflect their tint
        float3 f0 = lerp(DIELECTRIC_F0, albedo, metallic);
        float3 F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);

        // Diffuse — Lambert albedo/pi; metals lose the term entirely (the
        // energy now appears in the specular lobe — the point of the
        // metallic workflow). The plan keeps this as (1 - metallic) and
        // does not subtract F from it
        float3 diffuse = albedo / PI * (1.0 - metallic);

        color += (diffuse + D * Vis * F) * noL * radiance;
    }

    // Self-illuminating surfaces. Additive only — emissive lights nothing
    // else (no GI), which is exactly what the plan promises.
    color += emissive;

    return float4(color, 1.0);
}