# PBR_PLAN.md — physically based rendering plan

Date: 2026-12-31, revised the same day (ORM-only occlusion; material data
moves to Vulkan push constants, §6). Status: **implemented** — all phases
done 2026-12-31; as-built deltas from the plan text are listed in §12.

Goal: upgrade the lighting model from flat Lambert to a metallic/roughness
PBR surface model. Materials gain albedo (texture + color), normal maps, and
a single ORM texture (Occlusion, Roughness, Metallic — one R/G/B-packed
map) plus scalar factors for roughness and metallic — with emissive maps
and further map types deliberately left open, not blocked. Every resource
the plan touches is tracked in §9.

The engine stays general purpose: no mechanism in this plan may later prevent
a user from building arbitrary material/lighting setups. Where a choice is
made, it is made for the widest future optionality at the lowest current
cost.

---

## 1. Current state (what exists today)

- `Material` (renderer/assets/material.py) already reserves the PBR shape:
  `albedo_id` (required), `base_color` tint, `normal_map_id` / `orm_map_id`
  (declared, unbound), `roughness` / `metallic` factors, `emissive` vec3.
- One texture binding per entity (set layout binding 2), uploaded through
  `VulkanTexture` as `R8G8B8A8_UNORM` with LINEAR/REPEAT/aniso filtering and
  full mipmaps. **No sRGB anywhere yet** — colors are treated as linear.
- `EntityUbo` (binding 0, 96 B): model matrix + two packed vec4s
  (`base_color+roughness`, `metallic+emissive`). Mirrored byte-for-byte by
  `EntityUniformBuffer` in ubo.py and by the Slang `EntityUbo` struct.
- Shading (triangle.frag.slang): point lights only, fixed 16-slot loop,
  Lambert diffuse, constant `AMBIENT = 0.03`, additive emissive. No
  specular, no normal mapping.
- Vertex layout: pos (0), normal (1), uv (2). Models come from OBJ files —
  **no tangents in the source data**.
- Descriptors: 4 bindings per (swapchain image × entity) set — entity UBO,
  camera UBO, texture+sampler, lights UBO.
- `SceneGpuAssets` uploads each referenced texture exactly once, keyed by
  registry texture ID.

---

## 2. Material model

`Material` stays a flat dataclass of named optional texture IDs plus scalar
factors — no "texture set" wrapper, no map-type registry. Rationale: the GPU
side needs statically known slots (descriptor bindings are fixed at layout
creation), a flat list of well-named slots is the industry-standard shape
(glTF, Filament, bgdf all converge on it), and a new map type in the future
is a new optional field + new binding — purely additive, nothing breaks.

Fields (final shape):

```python
albedo_id: int  # required (unchanged)
base_color: vec3  # tint multiplied into the albedo sample (unchanged)
normal_map_id: int | None  # declared today — first slot to actually bind
orm_map_id: int | None  # declared today, gets meaning in phase 1:
# R = occlusion, G = roughness, B = metallic
# (the glTF ORM packing — one map, three roles)
emissive_map_id: int | None  # NEW (phase 7): multiplied by emissive vec3
roughness: float = 0.5  # factor — multiplies the ORM G channel (glTF
metallic: float = 0.0  # semantics: texel × factor; factor 1.0 alone
emissive: vec3  # reproduces today's behavior when no ORM map)
```

Semantics rule (documented in the class, enforced in the shader): **a scalar
factor and its texture channel multiply**. A material with no ORM map uses
the factors alone; with a map, `roughness × orm.g`, `metallic × orm.b`. This
is the glTF rule and it composes with every future map type the same way.

The same file may legitimately be used as albedo in one material and as a
normal map in another — texture uploads are therefore keyed by
**(texture ID, purpose)**, not by ID alone (§3).

---

## 3. Texture purposes and upload settings

A `TexturePurpose` enum (API-agnostic, `renderer/assets/texture.py` or a
sibling module) declares *how* a texture is used; `VulkanTexture` maps each
purpose to image format + sampler settings. One enum covers the whole family
of future maps — adding a purpose is one enum member + one settings row.

| Purpose | Format | sRGB decode | Mips | Filtering | Notes |
|---|---|---|---|---|---|
| ALBEDO | `R8G8B8A8_SRGB` | hardware | yes | LINEAR + aniso | the one current path that changes behavior (see §10) |
| NORMAL | `R8G8B8A8_UNORM` | none | yes | LINEAR + aniso | data map; mips soften distant detail, standard |
| ORM | `R8G8B8A8_UNORM` | none | yes | LINEAR + aniso | R = occlusion, G/B read; mip-blurred roughness is standard |
| EMISSIVE | `R8G8B8A8_SRGB` | hardware | yes | LINEAR + aniso | future, same shape as ALBEDO |

- **sRGB via the format, not the shader**: the hardware decode is free and
  correct; `UNORM` stays for data maps. This is the "make the packing
  optimal" answer for color: no `pow(2.2)` per fetch, no gamma bookkeeping
  in Python.
- `create_sampler` already takes keyword-only filter/address/mip parameters
  (second-pass refactor) — purposes plug into it without new helpers.
- Upload path: `SceneGpuAssets` changes its dedup key from `texture_id` to
  `(texture_id, purpose)`; a texture used as albedo by one material and
  normal by another uploads twice, correctly.

## 4. Normal mapping: tangents

Normal maps need a tangent frame (TBN). OBJ files carry no tangents, so:

- `VulkanMesh` computes **area-weighted tangents** on the CPU at upload time
  (one-time cost per unique mesh; the classic per-triangle
  `tangent = normalize(cross(edge1, edge2)) × barycentric` accumulation with
  UV-space projection and Gram-Schmidt orthogonalization against the normal).
- Tangents upload as a fourth vertex attribute, `float4` at location 3
  (xyz = tangent, **w = handedness sign** for mirrored UVs) — the standard
  layout; the w component is what makes the frame correct on flipped UVs.
- `MESH_VERTEX_BINDINGS` (stride 32 → 48 bytes) and `MESH_VERTEX_ATTRIBUTES`
  gain the slot; the vertex shader takes a `[[vk::location(3)]]` input and
  builds a TBN matrix per vertex, transforming it to world space with the
  same 3x3 model matrix already used for normals (uniform-scale caveat
  documented in the shader today — unchanged).
- The fragment shader transforms the sampled tangent-space normal by the
  interpolated TBN and normalizes.

This keeps the engine general purpose: any mesh format that *does* carry
tangents later can upload its own; the computed path is the fallback, not a
replacement.

---

## 5. Shading model (fragment shader)

Cook-Torrance microfacet BRDF with the standard split-sum-free approximation
(no IBL yet — the ambient placeholder survives, now scaled by occlusion):

- **D**: GGX / Trowbridge-Reitz normal distribution.
- **V**: Smith height-correlated visibility (combined with G — one function,
  fewer terms, same result).
- **F**: Schlick Fresnel with F0 = `lerp(0.04, albedo, metallic)`; dielectric
  base reflectance 0.04.
- **Diffuse**: `albedo / π × (1 − metallic) × NdotL` — metals lose their
  diffuse term, the energy that used to go there now appears in the
  specular lobe (the whole point of the metallic workflow).
- **Roughness clamp**: `max(roughness, epsilon)` — GGX divides by it; a
  zero-roughness factor would NaN.
- Per light: existing falloff/cutoff code unchanged, `L`, `V = normalize(eye
  − world_pos)` added, radiance as today. Point lights keep their arbitrary
  units — a physically scaled light unit system is a separate, later decision
  (it would change every authored intensity).
- **Occlusion** (the ORM R channel, when an ORM map is bound) scales the
  indirect/ambient term only (standard): `ambient × ao`, and — while there
  is no IBL — also attenuating the diffuse term mildly is *not* done; keep
  it to ambient, the textbook rule.
- **Emissive** becomes `emissive_color × emissive_texel` when the map exists
  (phase 7), additive as today.
- Ambient stays a constant placeholder (documented as the future IBL
  irradiance slot). No fake specular ambient yet.

All map-presence tests are **uniform branches on material flags** (§6) —
same value for every lane of a warp, so the branches are cheap and there is
no divergence.

## 6. Material push constants, flags, descriptor bindings

### Material data → push constants (128 B)

The per-entity half of the entity UBO — model matrix + material scalars — is
per-draw dynamic data, which is exactly what Vulkan push constants exist
for. They replace it: the entity UBO ring, the stride/alignment math and the
per-entity UBO descriptor writes all go away.

```
float4 model;              // 64 B
float4 base_color_rough;   // rgb = tint, a = roughness factor
float4 metallic_emissive;  // x = metallic factor, yzw = emissive color
float4 material;           // x = flags bitmask, yzw = reserved
```

- Written per draw with `vkCmdPushConstants` (one call per entity draw —
  dozens per frame, negligible); no ring buffer, no descriptor writes for
  material data. Under dynamic rendering, push constants need no barriers —
  command order defines visibility, and updating them never invalidates the
  pipeline.
- One push-constant range in the pipeline layout, stage flags
  `VERTEX | FRAGMENT` (matrix read by the vertex stage, material by the
  fragment stage).
- Packing stays optimal: three fully-packed vec4s, zero padding floats —
  push constants follow the same struct layout rules as std430.
- Slang: the `EntityUbo` constant buffer becomes `PushConstants<EntityParams>`
  (a Slang built-in); the Python side keeps the byte layout as a small pack
  helper in `ubo.py` (single source of truth, `struct.pack` of 32 floats) —
  the *ring* dies, the layout knowledge doesn't.
- **Size ceiling**: Vulkan guarantees a minimum `maxPushConstantSize` of
  only 128 bytes; the block is exactly 128 B — fits the guarantee with zero
  headroom. Query and log the device limit at startup (platform layer;
  modern GPUs typically expose 256+, but it is not contractual). If future
  scalar factors ever overflow, the escape hatch is a small per-material UBO
  for the rare material that needs it — not a redesign.

- **Flags** (shader mirrors the bit values): `1 = normal map`,
  `2 = ORM map` (its R channel *is* the occlusion term — one texture, three
  roles), `8 = emissive map`. Bits 3–7 stay free
  for the next map types (sheen, clearcoat, anisotropy, height/parallax);
  `yzw` of `material` is reserved for scalars that follow (alpha cutoff,
  sheen strength, ...).
- Why flags at all, when placeholder textures could cover absence: ORM
  semantics require the *factors* to pass through when the map is missing
  (`metallic × 0` from a default map would erase the factor). One packed
  float answers every future "is this map present" question without a
  texture fetch or a branch-per-map design.

### Camera UBO — 128 B → 144 B

Add `float4 eye` (xyz = world-space camera position; specular BRDF needs
the view direction per fragment). 144 B is still 16-aligned under any rule.
`CameraUniformBuffer` gains the field; the Python packer widens
`_CAMERA_FORMAT` to 36 floats. **SkyPass reuses this exact layout** — its
pack must add the eye value too (rotation-only view → eye is the same camera
position; its shader simply never reads the field).

### Descriptor set layout (set 0)

Material data no longer occupies a binding. Camera and lights stay UBOs —
they are per-image and shared by every draw in the pass; push constants are
per-draw-call, so sharing *them* would mean re-pushing the same block for
every entity. Per-(image × entity) sets survive only because textures differ
per entity; each set shrinks to 6 descriptors:

| Binding | Content | Stage |
|---|---|---|
| 0 | Camera UBO | vert |
| 1 | Albedo texture + sampler | frag |
| 2 | Lights UBO | frag |
| 3 | Normal map texture + sampler | frag |
| 4 | ORM texture + sampler | frag |
| 5 | Emissive texture + sampler (phase 7, reserved number now) | frag |

Binding numbers 3–5 are reserved in the layout *from phase 1* even while
some are placeholder-bound, so the layout — and every descriptor pool size —
stabilizes once.

### Placeholder textures

Each of bindings 3–5 gets an engine-wide 1×1 neutral placeholder
(`VulkanTexture`-style upload, registered once in `SceneGpuAssets`, shared by
every entity set):

- normal: `(0.5, 0.5, 1.0)`
- ORM: `(1.0, 1.0, 1.0)` — R=AO 1, G=rough 1 (factor passes through),
  B=metal 1; never actually sampled (flag off), the exact values are
  irrelevant; white is simply the neutral choice
- emissive: `(0.0, 0.0, 0.0)`

Every entity set writes all six bindings (absent maps → placeholder), so
no descriptor is ever left unbound. The shader samples a placeholder only
behind a false flag branch — never in practice.

---

## 7. Lighting scope

This plan upgrades the **surface response**, not the light roster: existing
point lights keep their type, cutoff falloff and arbitrary units. Directional
lights, spot lights, shadow maps and IBL are each separate future plans; the
BRDF is written so each drops in without rework (the GGX functions take
arbitrary `L`/`V`/radiance).

---

## 8. Implementation phases

Each phase is one reviewable change, gates after every step (ruff +
ty + engine launch), shader phases also `uv run compile-shaders`.

1. **Material + registry + purpose-keyed uploads.**
   Bind the declared `orm_map_id` (it finally gets meaning), add
   `emissive_map_id`; add
   `TexturePurpose`; key `SceneGpuAssets` uploads by `(id, purpose)` and
   upload only the maps the scene's materials actually reference;
   `VulkanTexture` takes a purpose (format + sampler settings from §3).
   *Behavior change*: albedo becomes SRGB-decoded (§10) — user confirms
   visuals here.
2. **Tangents.** CPU tangent computation in `VulkanMesh`, vertex attribute
   location 3, bindings/attributes tables, vertex shader input. No shading
   change yet — verify with the existing flat model that nothing regressed.
3. **Push constants for material data.** Replace the entity UBO with the
   128 B push-constant block (model + scalars + flags vec4): one pipeline
   layout range (`VERTEX | FRAGMENT`), Slang `PushConstants<EntityParams>`,
   per-draw `vkCmdPushConstants` in `ScenePass`; delete the entity UBO ring,
   `_entity_param_rows` and the stride math; renumber the descriptor
   bindings (camera → 0, albedo → 1, lights → 2); query and log
   `maxPushConstantSize` at startup. No visual change — the flat model must
   render identically.
4. **Camera eye.** `CameraUniformBuffer` 144 B with the eye field; both
   Slang camera structs; SkyPass pack updated.
5. **Descriptor textures 3–5 + placeholders.** Set layout gains three
   sampler bindings, pool sizes recalculated, placeholder textures created,
   per-entity descriptor writes extended (present maps → real upload,
   absent → placeholder).
6. **GGX fragment shader.** TBN normal transform, D/V/F + Lambert diffuse,
   factor × texel multiplication, AO on ambient, flag branches. User
   confirms the new look.
7. **Emissive map** (the reserved binding 5 + flag bit 8 + purpose) — the
   first consumer of the reserved machinery, proving the extension path.

---

## 9. Resource tracking (complete inventory)

Everything this plan needs, by owner:

**CPU-side assets (API-agnostic, `renderer/assets/`)**
- `Material` — final field list §2 (one new optional ID; the already-declared
  `orm_map_id` finally gets bound).
- `TexturePurpose` enum — new; the single place purpose → settings mapping
  lives for the Vulkan side (settings table itself lives with the Vulkan
  wrapper, the enum stays backend-free).
- `Texture` / `TextureCache` — unchanged (PNGs already load RGBA).
- `AssetRegistry` — unchanged: textures are already interned by ID; materials
  reference them by ID; the new slots reuse the same scheme.

**GPU-side (Vulkan, owned as today)**
- `VulkanTexture` per `(texture ID, purpose)` upload — image + view + memory
  + sampler, all in its own `GpuObjects` bag (destruction order unchanged).
- 3 placeholder 1×1 textures (normal / ORM / emissive), owned by
  `SceneGpuAssets`, uploaded once for the whole run.
- `VulkanMesh` — one extra vertex buffer (tangents, float4 per vertex); the
  mesh's `GpuObjects` bag grows by one buffer + one memory.
- UBOs — the entity ring is **deleted** (material data rides in push
  constants: no memory, no descriptors for it); the camera ring grows 16 B
  per image; the lights ring is unchanged.
- Pipeline layout — one push-constant range (128 B, `VERTEX | FRAGMENT`);
  `maxPushConstantSize` queried and logged against the device limit at
  startup (platform layer, where limits are already read).
- Descriptor pool — sets shrink from 4 to 6 descriptors (camera + lights +
  4 texture bindings); pool sizes and the per-entity descriptor writes in
  `ScenePass` updated; the per-entity UBO descriptor writes disappear.

**Shaders (`src/mosaic/shaders/`, recompiled with `uv run compile-shaders`)**
- `triangle.vert.slang` — the `EntityUbo` constant buffer becomes
  `PushConstants<EntityParams>` (128 B), `CameraUbo` 144 B, tangent input,
  TBN matrix in `VertexOutput` (or the TBN basis packed as three outputs —
  decided at implementation, same bytes either way).
- `triangle.frag.slang` — the same push-constant mirror + `CameraUbo`, three
  new sampler bindings, GGX core, flag branches.
- `sky.vert/frag.slang` — camera UBO size change only (its shader never
  reads the new field).

**Python mirrors that must stay byte-exact**
- `ubo.py`: `EntityUniformBuffer` + `_ENTITY_FORMAT` **deleted**; the layout
  survives as a small `MaterialPush` pack helper (32 floats, single source
  of truth for the block); `_CAMERA_FORMAT` 32f → 36f,
  `CameraUniformBuffer.eye` added.
- `entity_store.py` / `ScenePass`: `_entity_param_rows` and the ring stride
  math die; the store still feeds per-entity model matrices, `ScenePass`
  pushes each one via `vkCmdPushConstants` at draw time. `MODEL_MATRIX_BYTES`
  survives only as the 64 B packing constant.
- `SceneGpuAssets`: upload key `(id, purpose)`, albedo-ID column for draw
  sort becomes purpose-aware (sort key may stay albedo-only — batching win
  is unchanged; a deliberate simplification).

**Scenes / content**
- `TestScene`/`DemoScene` materials may start setting `normal_map_id` etc.
  once assets exist; no scene API changes required before that.

---

## 10. Risks and behavior changes

- **sRGB albedo decode is a visual change** (phase 1): existing textures are
  today sampled as raw UNORM; making albedo SRGB makes them render darker /
  more saturated — physically correct, but the *look changes*. User confirms
  at that phase boundary; the placeholder sky stays as-is until it opts in.
- Roughness values authored against the flat model may need re-tuning once
  specular appears (expected, not a defect).
- Tangent computation adds CPU time at mesh upload (one-time per mesh) and
  16 B/vertex — the standard cost of normal mapping without imported
  tangents.
- Mip-blurred ORM slightly smooths roughness at distance — standard,
  accepted; a no-mips ORM variant is a one-line purpose tweak if it ever
  bothers.
- The push-constant block is exactly 128 B — the Vulkan-*guaranteed*
  minimum, zero headroom. The device's actual `maxPushConstantSize` is
  queried and logged at startup (typically 256+ on modern hardware, but not
  contractual); if future scalars ever overflow it, the per-material UBO
  escape hatch (§6) keeps the design safe.

## 11. Explicitly out of scope (future plans, kept open)

IBL / prefiltered irradiance + BRDF LUT (replaces the ambient constant),
shadow maps, directional/spot lights and a physical light-unit system,
sheen / clearcoat / anisotropy / parallax maps (each = new flag bit +
binding + purpose, the extension path this plan proves with the emissive
map), deferred pipeline / G-buffer (SceneGpuAssets was built with that
future in mind).

## 12. As-built notes (2026-12-31)

Deltas between the plan text and what shipped — the implementation is
faithful to the plan's *normative* layouts; these are places where the
plan's prose disagreed with its own tables or needed a decision:

- **Push block size: 112 bytes / 28 floats, not 128 B / 32 floats.** §6's
  headline says 128 B, but its normative layout (float4x4 model + three
  packed float4s) is exactly 28 floats = 112 B. The implementation follows
  the layout (`MaterialPush.SIZE = 112`, `MATERIAL_PUSH_FORMAT = "<28f"`).
  §10's "zero headroom against the 128 B guaranteed minimum" concern is
  therefore moot: the block fits with 16 B to spare, and the device in use
  exposes `maxPushConstantSize: 256` (queried and logged at startup).
- **Camera UBO binding stage: VERTEX | FRAGMENT**, though the §6 table
  lists "vert" only. §5/§9 require the fragment stage to read `eye` for
  the view direction, so the binding must be visible to both stages; the
  layout, the descriptor writes and both shader structs agree.
- **Per-frame command-buffer re-record.** §6 assumed push constants "need
  no barriers — command order defines visibility", true, but the renderer
  recorded command buffers once at startup. Since push-constant bytes are
  baked in at record time, per-frame push data (entity matrices) required
  a per-frame re-record: `VulkanRenderer._record_render_stages` re-records
  the acquired image's buffer after `update()` (the command pool's
  `RESET_COMMAND_BUFFER` flag existed for exactly this). Without it every
  entity drew with a zero model matrix — the "invisible models" bug found
  in phase 6.
- **Slang: no matrix × vector operator** (`TBN * n` fails to compile), so
  the fragment shader expands the TBN transform to a column sum. Slang
  lays out push-constant structs std430 (verified by disassembly: model at
  offset 0, the three vec4s at 64/80/96 — RowMajor, stride 16), matching
  the Python packer byte for byte.
- **Known follow-up (deferred by user):** the demo scene renders dark —
  physically scaled diffuse (albedo/π) against a 0.03 ambient placeholder
  with no ORM/emissive maps authored yet. §10 already predicted roughness/
  intensity re-tuning; a light-unit pass or brighter demo materials is the
  follow-up, not a defect in the BRDF.