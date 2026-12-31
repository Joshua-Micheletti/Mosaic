# Mosaic Engine — Review Notes

Review of the Vulkan rendering engine in `src/mosaic`, dated 2026-12-28.
The sections before "Completed" are the live backlog; everything already
implemented is condensed into the history at the bottom.

> 2026-12-29: a full codebase cleanup pass landed — see `REFACTORING.md`
> for what was applied and the ranked backlog of further refactor
> candidates. Item 2 below (dead resize plumbing) is detailed there too.

## What it is

A well-structured learning-grade Vulkan engine: GLFW window → Vulkan
instance/surface/device/swapchain → a renderer that keeps one command
buffer per swapchain image and re-records it each frame after the
per-frame CPU updates (push constants and UBOs), with depth buffer, dynamic
rendering (Vulkan 1.3), synchronization2, mipmapped anisotropic textures, and
a Slang → SPIR-V shader pipeline. The layering
(`platform / backend / renderer / render stages / utils`) is clean and the
code is heavily commented. Good foundations.

## Design changes

1. **Simplify the abstraction stack.** `Application` → `Engine` → `Renderer` →
   `RenderDriver` → `VulkanRenderer` is five layers, but:
   - `Application` and `Engine` are near-identical,
   - `RenderDriver` declares no abstract methods,
   - `Renderer` exists only to attach one `@measure` decorator.

   Collapse to one or two classes — the indirection isn't buying anything yet.
2. **`RenderStage.resize()` is dead code** — `VulkanRenderer.resize()` never
   calls it (passes get fully recreated instead), and the `resize(width,
   height)` parameters are ignored everywhere. Either wire it up (much cheaper
   than recreating passes) or delete it.
3. **Add a pipeline cache** — the pipeline is created with `VkPipelineCache(0)`;
   shader recompilation on every launch will be slow once there are more
   pipelines.
4. **GPU-driven rendering (deferred, decided 2026-12-29)** — the eventual
   plan is to switch to `vkCmdDrawIndexedIndirect` + `vkCmdDrawIndexedIndirectCount`
   with a compute pass doing culling, so command buffers stay static and
   culling happens on the GPU. Prerequisite framework first: compute shader
   support and a camera abstraction — the camera abstraction is done
   (`core/camera.py`, 2026-12-29); compute shader support is still pending.
   Do not start before those exist; the simple re-record approach covers
   culling in the meantime.
5. **`id()`-keyed dedup requires CPU assets to stay alive** — **resolved
   2026-12-30** by the scene-ownership rework (`scene-ownership.md`):
   `AssetRegistry` (`core/entity/registry.py`) interns string IDs into
   dense int32 ids once at registration, and `SceneGpuAssets` keys its
   uploads by those int ids — identity no longer rides on object
   addresses, so address reuse cannot silently bind the wrong GPU
   resource. A future dynamic-asset system adds eviction to the registry
   (the int id stays stable; only the loaded resource behind it changes).
6. **Runtime entity add/remove + data-driven scenes (future)** — entity
   data now lives in `EntityStore` (`core/entity/entity_store.py`, 2026-12-30),
   which can already *grow* CPU-side (`_grow` reallocates every parallel
   array; `place()` uses it for any row count, one row included — a
   per-entity `create_entity` was removed as dead code in the same
   rework). What remains is the GPU side and removal: the renderer sizes
   UBOs and descriptor sets from the entity count when the pass is
   created, so runtime add needs buffer/descriptor growth (or a capacity
   cap with a free list), and runtime removal needs handle invalidation
   (generation counter or swap-remove bookkeeping) — plus growing the
   scene's motion parameters in lockstep, which is why authoring entry
   points for single entities will live with the scene. The scene-file
   loader arrives with the same work — `EntityStore.place()`'s arguments
   (string resource ids + batched positions/rotation/scale) are exactly
   what a scene file would carry.

## Smaller polish

- `.spv` files are committed; consider generating them at build time and
  gitignoring them.
- No tests and no test scaffolding; even smoke tests for `find_memory_type`,
  `calculate_mip_levels`, and UBO packing would be cheap wins.
- `Vertex` dedup uses exact float equality as hash keys — works today, fragile
  tomorrow; quantize or use a tolerance-based key if models get more complex.
- OBJ loader ignores `s` (smooth shading group) statements — observed 2026-12-31
  loading `viking_room.obj` ("Unimplemented OBJ format statement 's'"). The
  parser warns and continues, so meshes still load; only a real concern if an
  asset ever needs smooth-group-driven normals.
- `Model.from_file` parse floor on huge meshes (measured 2026-12-30 on the
  1.77M-triangle blade): the per-corner dedup was vectorized with numpy
  (12.5 s → ~3 s; identical output up to vertex renumbering), so the
  remaining ~5 s is pywavefront's pure-Python OBJ parser — the floor for any
  OBJ path. Only a custom vectorized OBJ reader (or pre-converting assets to
  a numpy-friendly binary format) goes faster; revisit if load time becomes
  a real problem at larger scales.
- `requires-python >= 3.14` is very bleeding-edge; consider lowering to 3.12+
  unless a 3.14 feature is actually needed.
- MSAA targets and depth live inside `ScenePass`, with per-pass attachments
  and the swapchain resolve handled by `PresentTargets`/`render_targets.py`
  (extracted 2026-12-31 with the sky pass; the swapchain keeps only the
  sample-count choice and the `TRANSFER_DST` usage bit).
  **Trigger still standing: the deferred-rendering project** (planned —
  multiple passes are expected). Shape target ownership further *as part of*
  that work, driven by its real requirements, not before:
  - extract render-target ownership into a dedicated owner once more than
    one pass needs attachments (a dedicated owner is the right shape when
    G-buffer passes and the lighting pass share targets across pass
    boundaries);
  - the G-buffer is a *set* of color attachments plus depth, and the
    lighting pass reads them as sampled images (SAMPLED usage, readable
    layouts) — a different contract than today's color+depth+MSAA.
  - deferred rendering breaks transparent MSAA: pick per-project between
    resolving the G-buffer each frame, sample-rate shading, or a hybrid
    (e.g. depth-mask MSAA). The current MSAA target → resolve → present
    machinery survives as the composition end either way.

## Priority

Next biggest bang for the buck: simplify the abstraction stack (item 1)
before adding new rendering features. What remains are design changes and
polish — all quick-fix bugs and the pass split are done.

## Completed

Verified with ruff + ty (+ engine launch for runtime changes); most on
2026-12-28:

- **PBR lighting (2026-12-31):** implemented per `PBR_PLAN.md` (all 7
  phases) — metallic/roughness GGX surface model. Cook-Torrance fragment
  shading (GGX D + Smith height-correlated V + Schlick F, Lambert
  albedo/π diffuse, AO on ambient only), tangent-space normal maps with
  CPU area-weighted tangents (float4 loc 3, w = handedness), ORM texture
  (R = occlusion, G = roughness, B = metallic; factor × texel), emissive
  maps, and per-purpose texture formats (`TexturePurpose` enum; ALBEDO/
  EMISSIVE → SRGB, NORMAL/ORM → UNORM). Material data moved from the
  per-entity UBO ring to Vulkan **push constants** (112 B = float4x4
  model + three packed float4s, incl. a flags bitmask driving uniform
  map-presence branches); the entity UBO, its ring and its descriptor
  writes are deleted. Camera UBO grew to 144 B with the world-space eye.
  Descriptor set: camera(0), albedo(1), lights(2), normal(3), ORM(4),
  emissive(5) with engine-wide 1×1 placeholders for absent maps; uploads
  keyed `(texture id, purpose)`.
  **Per-frame re-record (found via the invisible-models bug):** push
  constants are baked into the command buffer at record time, and the
  renderer only recorded once at startup — every entity drew with a
  zero model matrix. `VulkanRenderer` now re-records the acquired
  image's command buffer after `update()` each frame
  (`_record_render_stages` → shared `_record_command_buffer`), which the
  command pool's `RESET_COMMAND_BUFFER` flag was designed for all along.
  Known follow-up (user deferred): the demo scene renders dark — the
  diffuse is physically scaled (albedo/π) with only a 0.03 ambient
  placeholder, and the demo materials lack ORM/emissive maps; light
  intensities need re-authoring for PBR (expected per PBR_PLAN.md §10).
- **Per-pass CPU + GPU profiling (2026-12-31):** with
  `--performance-metrics`, every render pass is timed on both sides. CPU:
  `measure_call(label, func, ...)` in `utils/telemetry/performance.py`
  wraps each pass's `update()`/`record()` at the renderer's chokepoints,
  so current and future passes are covered automatically (the existing
  `@measure` decorator is untouched). GPU: new `TimestampProfiler`
  (`utils/vulkan/timestamps.py`) owns a `VK_QUERY_TYPE_TIMESTAMP` query
  pool; `VulkanRenderer` brackets every pass in the command buffers with
  `vkCmdWriteTimestamp` (TOP_OF_PIPE/BOTTOM_OF_PIPE) into per-image,
  per-pass slots (`[image][pass][begin, end]`, reset by
  `vkCmdResetQueryPool` recorded at the head of each command buffer) and
  logs ms per pass per image from a non-blocking
  `vkGetQueryPoolResults` read (tolerates `VK_NOT_READY`; values lag a
  frame or two — documented in the module). Two spec-level gotchas were
  fixed along the way: the pool is host-reset once at creation
  (`vkResetQueryPool`, needs the `hostQueryReset` feature), and the
  feature now lives in `VkPhysicalDeviceVulkan12Features` in the current
  headers — the 1.1 struct was trimmed during the 1.4 revision, and
  vulkan-py's `VkPhysicalDeviceVulkan11Features` predates the trim, so
  setting `hostQueryReset` on it silently set a Python attribute the
  driver never saw (ctypes allows arbitrary attributes). The pNext chain
  in `vulkan_device.py` now runs 1.2 → 1.1 → 1.3 with support checks in
  the same style as the rest. Verified: ruff + ty clean; launch with
  `--samples 4 --performance-metrics` logs
  `GPU img=N: ScenePass=0.09 ms, SkyPass=0.10 ms, PresentTargets=0.14 ms`
  with **zero** validation ERROR/WARNING lines.
- **Sky pass + render targets (2026-12-31):** `SkyPass` (cubemap skybox;
  `assets/cubemap.py` + `vulkan_renderer/vulkan_cubemap.py`),
  `PresentTargets` (MSAA resolve to swapchain), and shared attachment
  ownership extracted into `render_targets.py`; the renderer records the
  pass list generically. Debug instrumentation added while chasing the
  gradient artifact was removed after the user confirmed the visuals;
  the gradient change itself was reverted.

- **Scene-ownership rework (2026-12-30):** implemented per
  `scene-ownership.md` (approved plan) — the scene/renderer boundary was
  reorganized into three roles. `AssetRegistry` (`core/entity/registry.py`)
  owns loading and interns string IDs into dense int32 ids once (resolves
  the `id()`-dedup hazard, item 5; duplicate ids and typo'd lookups fail
  loudly at registration/placement). `EntityStore` (`core/entity/entity_store.py`,
  replacing `TransformSync`) is the single owner of all entity data —
  position/rotation/scale plus rest anchors plus int32 mesh/texture ids —
  and composes them directly into a packed (N, 16) column-major buffer
  whose version counter *is* the publication: `ScenePass` bulk-copies it
  per swapchain image only when the version changed (per-image version
  tracking replaces the consume-once blob channel and fixes its latent
  staleness bug). `DemoScene` is now lean — registration plus one
  `place()` for the starting situation, and `update(dt)` writing absolute
  state; the store diffs, composes only dirty rows, and publishes.
  `EntityHandle` retargeted at the store (handle writes move state and
  rest anchor together). Deleted: `renderer/assets/scene.py` and
  `core/transform_sync.py`. Verified: ruff + ty clean; 24 CPU-side checks
  against independent references (composition math, diff→sync
  propagation, dirty-row-only recompose, anchor invariants, bounds and
  ID error paths, `place()` growth); engine launch at 100k entities
  logging "Scene: 100000 entities, 1 unique meshes, 1 unique textures".
  (A per-entity `DemoScene.create_entity` that shipped with the rework
  was later removed as dead code — nothing called it; single-entity
  creation is `place()` with one row, and per-entity authoring with
  motion parameters returns with item 6.)

- **Multi-mesh rendering (2026-12-29):** implemented per
  `multi-mesh-rendering.md` (since removed) — `ScenePass` now draws a list of entities from
  an API-agnostic `Scene` (`renderer/assets/scene.py`) instead of one
  hardcoded mesh. A path-keyed asset cache (`renderer/assets/cache.py`)
  guarantees object identity and the pass deduplicates GPU uploads by
  `id(mesh)`/`id(texture)` — entities sharing one `Mesh` share one
  vertex/index buffer pair. UBOs/descriptor sets are now per
  (swapchain image, entity) pair, indexed `[image][entity]`; `_record_draw`
  is a draw loop that rebinds vertex/index buffers only when the mesh
  changes (static `(mesh, texture)` sort order); `update()` memmoves the
  per-entity UBOs. The scene and caches are owned by the composition layer
  (`Engine`, which survives pass recreation and closes the texture cache
  after the renderer) and passed to `VulkanRenderer`, which borrows it; the
  pass no longer closes borrowed CPU assets. GPU uploads moved out of the
  pass the same day (2026-12-29): `SceneGpuAssets` (`scene_gpu_assets.py`),
  owned by `VulkanRenderer`, deduplicates and uploads each unique
  mesh/texture once; the uploads survive pass recreation, so `resize()` no
  longer re-uploads anything, and future passes can share them. The pass
  closes only its own per-swapchain state. Demo scene: 2 entities sharing
  1 mesh on 2 textures.
  Verified: ruff + ty clean; launches at 1x and `--samples 4` with the
  validation layer active, no VUIDs; log confirms "Scene: 2 entities,
  1 unique meshes, 2 unique textures". Visual placement of the second
  entity (scaled 0.5, offset +1 x) is for the user to eyeball.

- **Quick-fix bugs:** hardcoded projection aspect (now derived from the live
  swapchain extent), CWD-relative shader paths (now resolved via
  `important_directories`), misleading `frame_index` name (now `image_index`
  through the whole update path), startup leak (`Platform.__init__` is atomic
  with try/except unwind), stale pyproject config. The "dead animation" was
  not a bug — `elapsed_seconds = 0` is intentional.
- **TrianglePass split:** the ~840-line tutorial monolith became
  `ScenePass` (`passes/scene_pass.py`). API-agnostic asset data
  (`Vertex`/`Mesh`/`Model`/`Texture` in `renderer/assets/`), Vulkan GPU
  wrappers (`VulkanMesh`/`VulkanTexture` in `vulkan_renderer/`),
  `UniformBufferObject` in its own module, asset paths as constructor
  parameters, and the graphics pipeline builder generalized (parameterized,
  defaults preserve the original behavior) and moved to
  `utils/vulkan/graphics_pipeline.py` for reuse across future passes.
  Standard mesh vertex input lives in `vulkan_mesh.py` as
  `MESH_VERTEX_BINDINGS`/`MESH_VERTEX_ATTRIBUTES`. Optional stage 4 (UBO
  suballocation) is still open.
- **Readability pass:** codebase-wide scan per the "readability first"
  convention — corrected wrong/stale comments, removed dead commented-out
  code, added why-comments at the Vulkan-spec level where the API is subtle.
- **Tooling:** pdoc API documentation (`uv run pdoc --output-dir docs mosaic`,
  output gitignored) and a `--no-vsync` flag (IMMEDIATE present mode).
- **RAII-style GPU handles:** new `GpuObjects` bag
  (`utils/vulkan/gpu_objects.py`) owns Vulkan handles registered at creation
  time and destroys them in reverse registration order on `close()`
  (idempotent). `add_buffer`/`add_image` encode Vulkan's required order
  inside buffer+memory / view+image+memory units. `VulkanMesh`,
  `VulkanTexture`, `VulkanCommandPool`, `VulkanSwapchain`, `VulkanFrameSync`
  and `ScenePass` now register handles as they create them instead of
  hand-maintaining destroy lists; `ScenePass` additionally unmaps UBO memory
  before freeing it (it was freed while mapped). `VulkanDevice`/
  `VulkanSurface` keep explicit `close()` (single handle / no `VkDevice` to
  inject). Verified with ruff + ty + engine launch + a full construction →
  `Application.close()` teardown run (`agent-temp/teardown_check.py`).
- **`print()` → `logging`:** engine logs go through the `logging` module
  under the `mosaic` root (`utils/logging_setup.py`, configured once in
  `main()`, output to stderr). GPU name and perf metrics are INFO; the
  instance-retry message and mip-level clamps are WARNING; the validation
  callback maps severity bits to log levels with info-level chatter at
  DEBUG — hidden unless `-v`/`--verbose` is passed (new `Config.verbose`
  flag). Fixed the two malformed mip-level messages along the way, and the
  validation callback now tests severity bits properly instead of comparing
  magnitudes. `shaders/compile.py` keeps `print` (build-tool progress).
- **MSAA (`--samples N`):** new flag (default 1 = off). `VulkanSwapchain`
  picks the sample count once (clamped to
  `framebufferColorSampleCounts` via `utils/vulkan/sample_count.py`,
  WARNING on clamp) as the single source of truth; `ScenePass` owns one
  multisampled color target per swapchain image (`COLOR_ATTACHMENT |
  TRANSFER_SRC`, in the pass's `GpuObjects` bag, created next to the depth
  resources); with MSAA on the swapchain images gain `TRANSFER_DST`
  (resolve destination). `ScenePass` renders into the MSAA target and
  resolves with `vkCmdResolveImage` **inside the same command buffer**, so
  the backend's submit/semaphore/present flow is untouched; the depth image
  follows the color sample count (spec requires matching attachment
  counts). The graphics pipeline builder's existing `multisample` parameter
  is now wired up. Design + three VUID corrections caught by the validation
  layer on first launch are documented in `multisampling.md`. Verified:
  ruff + ty clean; launches at 1/4/8 clean, 16→8 and 3→2 clamp with
  warnings, `--samples 4 -v` validation-silent, MSAA teardown check passes.
- **MSAA ownership moved to `ScenePass` (2026-12-28):** the multisampled
  images/views and their creation code moved out of `VulkanSwapchain` into
  the pass that records the resolve (a pass already owns depth, UBOs, and
  the pipeline, and the depth sample count must match its color target —
  the old split had one object reaching into another for that number).
  `VulkanSwapchain` keeps the `sample_count` property (its only remaining
  MSAA role) and no longer allocates or exposes any images for it.
  Lifecycle is safe: the renderer always closes all passes before
  `recreate_swapchain()`/`close()` tear the swapchain down. Verified: ruff +
  ty clean; engine launched at 1x and 4x clean.
- **Config design — decided, do not re-litigate:** the global mutable
  `CONFIG` module state (`config.CONFIG` + `get_config()`, read by the
  `@measure` decorator and the swapchain's present-mode choice) is
  **intentional**. Passing the config object explicitly through the
  constructor chain was implemented, tried, and reverted: the plumbing
  hurt readability far more than the singleton wart did. Do not propose
  or implement constructor threading of the config again.
- **Input layer + fly camera (2026-12-29):** `platform/input/` — a
  backend-agnostic `Input` façade (keyboard + mouse subsystems: logical
  `Key`/`MouseButton` enums, down/pressed/released edges, cursor position
  normalized to 0..1, per-frame motion deltas) fed by a GLFW callback
  adapter; pixels and GLFW input codes never cross the boundary, so a
  future backend swaps in by writing a new adapter. `core/camera.py` —
  fly camera: yaw/pitch orientation with no roll by construction (up is
  derived, never stored), pitch clamped to ±89°, Z-up to match the assets.
  `update(input, dt, mouse_look)` applies mouse deltas directly (already
  integrated displacements — dt-scaling would make rotation frame-rate
  dependent) and dt-scales WASD + Space/Ctrl movement;
  `view_matrix`/`projection_matrix(aspect)` replaced the hardcoded
  lookAt/perspective in `ScenePass.update()` — no shader changes. Engine
  owns the camera and a monotonic frame timer, grabs the cursor at
  startup, ALT toggles the grab (released cursor steers nothing; keys
  still move), ESC quits. Design history lived in `input-and-camera.md`
  (since removed). Temporary per-frame input edge-logging in `Engine` is
  still in `_log_input_edges` — remove when no longer useful.
  Verified: ruff + ty clean, inline math checks, hand-flown twice.