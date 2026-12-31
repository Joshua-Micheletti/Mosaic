# REFACTORING.md — code cleanup plan and record

Date: 2026-12-29. Scope: the whole codebase (`src/`), audited in three
read-only passes (core, platform, renderer) after the light-ring, marker,
and per-frame telemetry work landed.

This document has three parts:

1. **Applied** — cleanups already merged in this pass (all four gates
   green: `ruff check . --fix`, `ruff format .`, `ruff check src`,
   `ty check src`).
2. **Deferred** — refactor recommendations with what / why / how and a
   risk level, not yet applied because they touch hot paths or need a
   deliberate design decision.
3. **Out of scope** — ideas explicitly rejected earlier; do not propose
   them again.

---

## 1. Applied

### Core

- **`core/scene/common.py` (new) — de-duplicated the placeholder skybox
  registration.** `DemoScene` and `TestScene` each hand-copied the six-face
  skybox registration; it now lives in `common.py` as `register_sky()`
  (engine-shipped default asset). An earlier version of this change also
  extracted the viking-room bundle and the light-marker blocks into
  helpers — reverted: Mosaic is a general-purpose engine and scenes are
  user content, so asset bundles a scene author picks belong in the scene
  (see Out of scope). The sky stays shared because the engine itself ships
  that placeholder.
- **`core/entity/registry.py`** — `register_model()` now delegates to
  `register_mesh()` (one code path for cache + id interning); the four
  near-identical "look up an id, raise `ValueError` if missing" methods
  (`mesh_id`/`texture_id`/`material_id`/`cubemap_id`) share one
  `_require_id()` helper.
- **`utils/math_utils.py` (new) + `entity_handle.py`/`entity_store.py`** —
  the column-major mat4 → 3×3 rotation-rows extraction existed in both
  entity files; it is now one module-level helper, `mat4_upper_3x3_rows()`,
  in the new `utils/math_utils.py` (pure-math helpers shared across
  subsystems, next to `path_utils.py`).
- **`core/scene/engine.py`** — removed the dead `DemoScene` import that
  sat next to the stray top-of-file `TestScene` import (the latter moved
  into the normal mosaic import block), removed a stale commented-out
  `_log_input_edges()` call, and rewrote the scene-construction comment so
  it describes what the code actually does (engine only knows the `Scene`
  ABC; TestScene ships today, DemoScene is the grid scene).
- **`core/scene/test_scene.py`** — deleted a commented-out scratch line
  (`# room = store.by_name(...)`); the room's spin rate became a named
  class constant `_ROOM_SPIN_DEGREES_PER_SECOND` instead of a magic
  number inline in `update()`.
- **`main.py`** — the `Raises:` section listed the same `RuntimeError`
  twice (duplicated entry); now one.
- **`utils/telemetry/performance.py`** — `measure()`'s wrapper re-implemented
  what `measure_call()` already does; it now delegates.

### Platform / Vulkan utils

- **`backend/vulkan/vulkan_device.py`** — removed the unused `raw_device`
  property (and the `_raw_device` field behind it). The raw handle is
  needed exactly once, when constructing `vk.Device`; nothing ever read it
  back.
- **`backend/vulkan/vulkan_backend.py`** — removed the unused
  `current_frame` property (`_frame_sync.current_frame` is used directly
  internally, nothing external reads the property); `recreate_swapchain()`
  now passes `_MAX_FRAMES_IN_FLIGHT` explicitly to `VulkanFrameSync` so
  the recreated sync provably matches the one built in `__init__` instead
  of relying on an internal default.
- **`utils/vulkan/texture.py`** — the "clamp requested mip levels against
  the format's maximum" block was hand-copied three times (in
  `create_image`, `create_texture`, `create_texture_from_image`), each
  copy warning with its own function name. One `_clamp_mip_levels()`
  helper now owns the logic; the caller name is a parameter, and the
  helper is idempotent so the nested call chain doesn't double-warn.
  Also fixed the `create_image` docstring (`image_format (int)` →
  `vk.VkFormat`).
- **`utils/vulkan/memory.py`** — completed the truncated `copy_buffer()`
  docstring sentence.
- **`utils/vulkan/graphics_pipeline.py`** — the blend-state comment
  referenced rendering "to the framebuffer"; the engine uses dynamic
  rendering and has no framebuffers. Reworded.
- **`backend/vulkan/vulkan_swapchain.py`** — `_swapchain_images` was
  typed `list[Any]`; it holds `vk.VkImage` handles. Now typed (and the
  unused `Any` import removed).

### Renderer

- **`renderer/assets/__init__.py`** — now exports `Cubemap` and
  `Material` alongside `Mesh`/`Model`/`Texture`/`Vertex` (they were part
  of the public assets API but missing from the package surface).
- **`renderer/vulkan_renderer/passes/scene_pass.py`** — stale "triangle pass"
  wording in `resize()`'s docstring (the pass was renamed to scene pass
  in the split); the class-annotation comment on the mapped-UBO fields
  now explains why those lists stay `Any` (ctypes pointer types the
  type checker cannot name — see the typing note in §1).
- **`renderer/vulkan_renderer/vulkan_renderer.py`** — the `close()`
  comment claimed a strict "passes → targets → uploads → pool" order that
  skipped the profiler between the first two steps; rewritten to describe
  the actual sequence.
- **`renderer/assets/cache.py`** — ownership comment claimed the caches
  are owned "by whoever builds the scene (the renderer)"; they are owned
  by the `AssetRegistry`. Fixed.

### Deferred items 1–5 (applied 2026-12-31)

- **`vulkan_renderer/ubo.py` — `CameraUniformBuffer` and
  `SkyUniformBuffer` merged into one `CameraUniformBuffer`** (old item
  1). The two were byte-identical (view + projection, 128 bytes); the
  sky's difference is only *how* its view matrix is built (translation
  column zeroed), which is the SkyPass's job, not the layout's. SkyPass
  now packs the camera class; the module docstring, the sky pass's
  docstrings and the `sky.vert.slang` comment reference the merged name.
- **UBO `SIZE` class constants** — `EntityUniformBuffer.SIZE`,
  `CameraUniformBuffer.SIZE` and `LightsUniformBuffer.SIZE` replace all
  eight "pack a template instance and measure its length" idioms across
  `passes/scene_pass.py` / `passes/sky_pass.py` (old item 2). For the two fixed-layout
  UBOs the constant derives from the same `struct` format string
  `to_bytes()` packs with (`_ENTITY_FORMAT` / `_CAMERA_FORMAT`), so the
  format lives in exactly one place; the lights size is the documented
  `MAX_LIGHTS * 32 + 16`.
- **`utils/vulkan/memory.py: create_mapped_ubo()`** (old item 3) — one
  host-visible + coherent uniform-buffer create-and-map helper, used by
  all four UBO creation sites (ScenePass's entity/camera/lights buffers
  and SkyPass's sky buffer). Callers keep only the size and their
  `GpuObjects` registrations.
- **`utils/vulkan/memory.py: unmap_and_free_memory()`** (old item 4) —
  the unmap-then-free pair (the order Vulkan requires) hoisted out of
  both passes and registered as the memory destroy callback via
  `functools.partial`; both local `_unmap_and_free_memory` methods are
  gone.
- **Typing sweep** (old item 5): `render_targets.py` and
  `scene_gpu_assets.py` turned out to be already fully concretely typed
  — no `list[Any]` remained to convert. The only `Any` left in
  `passes/scene_pass.py` are the mapped-UBO pointer lists and the descriptor
  pointer table, both documented as ctypes pointer types the type
  checker cannot name (`ctypes.POINTER(X)` is not a valid type
  expression here); `GpuObjects._owned` keeps its `Any` by design
  (heterogeneous handle bag).

### Deferred item 1, renumbered (applied 2026-12-31)

- **`passes/scene_pass.py`: shared `_record_rendering_instance()`**
  (deferred item 1). The 1x and MSAA record paths differed only in
  which color image they transitioned and rendered into: `record()`
  now picks that image (swapchain image or the image's MSAA target)
  and calls the single shared body. `_record_multisampled` is gone.
  Verified at runtime with both `--samples 1` and `--samples 4`.

---

## 2. Deferred

Ordered roughly by (value ÷ risk). Each item: **what**, **why**, **how**.
Items 1–5 of the original numbering (the "high value, low risk" UBO
batch) and the renumbered item 1 (ScenePass record dedup) were
applied on 2026-12-31 — see §1; the list below is renumbered.

### High value, medium risk

1. **`staging_buffer` context manager**
   (`utils/vulkan/memory.py:54-85` vs `utils/vulkan/texture.py:299-309`).
   *What:* create+load+destroy of a host-visible staging buffer is
   hand-copied; the texture path leaks the buffer/memory if anything
   between load and destroy throws.
   *How:* `@contextmanager staging_buffer(device, length, usage)` in
   `memory.py` yielding `(buffer, memory)`, destroying both on exit even
   on exception. Callers: texture upload, mipmap generation, future
   readback paths.

2. **`allocate_memory()` helper**
   (`utils/vulkan/memory.py:121-153` vs `texture.py:98-126`,
   `vulkan_cubemap.py:114-132`).
   *What:* the allocate-tail (requirements → find_memory_type →
   VkMemoryAllocateInfo → vkAllocateMemory → check) is copied three times.
   *How:* `allocate_memory(device, requirements, properties)` returning
   the `VkDeviceMemory`; register with `GpuObjects` at the call site.

3. **Sampler creation dedup**
   (`vulkan_texture.py:77-105` vs `vulkan_cubemap.py:268-301`).
   *What:* sampler creation (filtering, address modes, LOD clamp,
   anisotropy) exists twice with small differences.
   *How:* `create_sampler(device, bag, *, max_lod, anisotropic)` in
   `utils/vulkan/texture.py`; both callers pass their settings.

4. **`VulkanCubemap` reuses `create_image`/`create_view`.**
    *What:* the cubemap GPU wrapper re-implements image and view creation
    instead of calling the shared texture utils.
    *How:* same `create_image` util with an `arrayLayers`/type parameter
    (small signature extension), or a thin `create_cubemap` wrapper
    around it. Medium risk because it touches the cubemap upload path.

### Medium value, medium risk

5. **Delete the dead resize plumbing.**
    `RenderStage.resize()` / `Resizable` are never called externally;
    `ScenePass.resize()` contains dead viewport/scissor code and
    `VulkanRenderer.resize()` (`vulkan_renderer.py:219`) ignores
    width/height entirely — it rebuilds the passes at the new swapchain
    extent.
    *How:* either delete the `Resizable` protocol and the pass-level
    resize methods (renderer keeps full ownership of rebuilds), or make
    `VulkanRenderer.resize()` actually forward dimensions. Decide the
    ownership story first; deleting is the smaller change.

6. **Descriptor pool/set allocation dedup** → new
    `utils/vulkan/descriptors.py`.
    *What:* pool creation + per-frame set allocation is duplicated across
    scene and sky passes.
    *Why:* the descriptor architecture is about to grow (new binding
    types); a single module makes the pool layout auditable in one place.
    *How:* move pool creation and set allocation into shared helpers;
    passes keep their layout creation.

7. **Pipeline scaffolding dedup** (scene vs sky, ~35 lines each).
    *What:* render-pass info, pipeline cache handling, layout creation
    are parallel blocks in both passes.
    *How:* a `load_pipeline(...)` helper in `utils/vulkan/` parameterized
    by shader module + layout + extent. Only worth doing together with
    item 6, since both touch the same creation sequence.

8. **`generate_mipmaps` barrier consolidation** (~60 lines).
    *What:* mip generation hand-rolls `vkCmdPipelineBarrier` three times
    (one per mip step) although `transition_image_layout` already exists.
    *How:* loop the existing transition helper over the mip chain. Risk:
    barriers are easy to get subtly wrong; needs a visual check of the
    mipmapped texture.

9. **`albedo_ids` computed twice**
    (`scene_gpu_assets.py:73-79` and `passes/scene_pass.py:881-884`).
    *How:* compute once in the GPU-assets layer, expose as a property.
    Low risk, small win.

### Low value / judgment calls (leave unless asked)

10. **`input.py` edge detection.** Keyboard and Mouse carry ~45 identical
    edge-tracking lines each. A shared `_EdgeTracker` would remove them,
    but the codebase favors explicit, readable state over clever
    shared machinery, and the input layer is freshly built and stable.
    Documented, not applied.

11. **`entity_store` snapshot copyto trio** — three nearly identical
    `np.copyto` blocks; extracting them saves 6 lines of the most
    performance-sensitive code in the engine for no clarity gain. Skipped.

12. **`utils/media/image` hardcodes 4 bytes/pixel** — correct for the
    RGBA formats actually loaded; only worth parameterizing when a
    non-RGBA format is added.

13. **`vulkan_swapchain.py:224` hardcoded `oldSwapchain=0` in the
    recreation path** — works today (recreation happens before the old
    swapchain handle matters), but a future swapchain-retirement change
    will need to pass the real old handle. Noted, not changed.

---

## 3. Out of scope (explicitly rejected earlier)

- **Threading the global `CONFIG` through constructors.** Implemented,
  tried, reverted — it hurt readability more than the singleton did
  (AGENTS.md standing note). Do not propose again.
- **Collapsing the Application/Engine/Renderer/RenderDriver/VulkanRenderer
  layer stack.** Planned as its own deliberate piece of work (AGENTS.md
  priority #1); the audit deliberately did not fold it into this cleanup.
- **Extracting scene asset bundles into shared helpers.** Mosaic is a
  general-purpose engine; the scene is what users will inhabit and they
  import their own assets. Helpers like a `register_viking_room()` exist
  only to hide one specific bundle — that's user content, not engine
  machinery, and duplicating it across scenes is fine (each scene will
  diverge anyway). Only engine-shipped defaults (like the placeholder
  skybox) may be shared.

---

## Verification

After the applied changes: `uv run ruff check . --fix`, `uv run ruff
format .`, `uv run ruff check src`, `uv run ty check src` — all clean —
plus a live engine run (zero ERROR/WARNING in the log, frame telemetry
sane). Visuals are confirmed by the user, not by screenshots.