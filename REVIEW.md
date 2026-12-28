# Mosaic Engine — Review Notes

Review of the Vulkan rendering engine in `src/mosaic`, dated 2026-12-28.

## What it is

A well-structured learning-grade Vulkan engine: GLFW window → Vulkan
instance/surface/device/swapchain → a renderer that pre-records one command
buffer per swapchain image, with per-frame UBO updates, depth buffer, dynamic
rendering (Vulkan 1.3), synchronization2, mipmapped anisotropic textures, and
a Slang → SPIR-V shader pipeline. The layering
(`platform / backend / renderer / render stages / utils`) is clean and the
code is heavily commented. Good foundations.

## Design changes

1. **Simplify the abstraction stack.** `Application` → `Engine` → `Renderer` →
   `RenderDriver` → `VulkanRenderer` is five layers, but:
   - `Application` and `Engine` are near-identical (and `Application.close()`
     still has a commented-out leftover),
   - `RenderDriver` declares no abstract methods,
   - `Renderer` exists only to attach one `@measure` decorator.

   Collapse to one or two classes — the indirection isn't buying anything yet.
2. **Own GPU resources with RAII-style handles.** Every class hand-maintains
   destroy lists in `close()` with strict ordering assumptions (pipeline before
   layout, views before images, …). A small `GpuObject` wrapper
   (or context-manager pattern) that destroys on release would eliminate a
   whole class of leak/use-after-free bugs as the engine grows.
3. **`RenderStage.resize()` is dead code** — `VulkanRenderer.resize()` never
   calls it (passes get fully recreated instead), and the `resize(width,
   height)` parameters are ignored everywhere. Either wire it up (much cheaper
   than recreating passes) or delete it.
4. **Replace `print()` with `logging`** — GPU name, validation messages, and
   perf metrics all print. Validation spam in particular deserves level
   control.
5. **Add a pipeline cache** — the pipeline is created with `VkPipelineCache(0)`;
   shader recompilation on every launch will be slow once there are more
   pipelines.

## Plan: split TrianglePass (old design change 1) — DONE 2026-12-28

Goal: turn the ~840-line tutorial monolith into reusable pieces so rendering
a second model/texture is composition, not copy-paste. Behavior must stay
identical at every step (verify with an engine launch after each stage).

**Result:** all three stages done, each verified with ruff + ty + engine
launch. `scene_pass.py` is 458 lines (from 837); the remaining bulk is
UBO/descriptor/depth management, which stays in the pass by design. Optional
stage 4 (UBO suballocation) is still open.

Follow-up (same day, for multi-pass reuse): the pipeline builder was
generalized (parameterized, defaults preserve the original behavior) and
moved to `utils/vulkan/graphics_pipeline.py`; the standard mesh vertex input
now lives in `vulkan_mesh.py` as `MESH_VERTEX_BINDINGS`/`MESH_VERTEX_ATTRIBUTES`.

### Target layout

Assets are API-agnostic (multi-backend goal, see AGENTS.md): `renderer/assets/`
holds pure CPU-side data with no Vulkan types; GPU objects live in the backend
package, mirroring the `RenderDriver`/`VulkanRenderer` split.

```
engine/renderer/
  assets/                    new package: API-agnostic asset data
    mesh.py       Vertex, Mesh    vertex + index data (no GPU handles)
    model.py      Model           OBJ parse + dedup -> Mesh
    texture.py    Texture         image file -> CPU pixel data
  vulkan_renderer/           Vulkan-specific GPU wrappers
    vulkan_mesh.py      VulkanMesh     GPU buffers for a Mesh
    vulkan_texture.py   VulkanTexture  GPU image/view/sampler for a Texture
    graphics_pipeline.py           create_graphics_pipeline() helper
    scene_pass.py                  renamed TrianglePass (~250 lines)
```

### Design decisions

- Naming: `TrianglePass` -> `ScenePass` (decided 2026-12-28).
- `Vertex` moves from `utils/vulkan/memory.py` into `assets/mesh.py` — it's
  plain data, not Vulkan-specific.
- Asset paths (currently hardcoded `viking_room.obj`/`.png` inside the pass)
  become constructor parameters; the pass defaults to the Viking room so
  today's behavior holds.
- GPU wrappers own their handles and `close()`; the pass's destroy list
  shrinks to what it actually owns (UBOs, descriptor pool/layout, pipeline,
  depth).
- `UniformBufferObject` gets its own small module — shader-facing, reusable
  by future passes.
- Depth stays in the pass for now (swapchain-sized, ~20 lines); revisit if
  more passes need depth.

### Stages (one verified change each)

1. Extract `Texture` + `Mesh`/`Model` with path parameters; the pass consumes
   them.
2. Extract the `graphics_pipeline.py` helper.
3. Rename the pass; update `VulkanRenderer`; delete the old file.
4. (Optional, later) UBO suballocation: one host-visible buffer + offsets
   instead of one buffer per swapchain image.

### Data-oriented follow-ups (analysis, not yet scheduled)

- Per-mesh `VkBuffer`s (the proposed design) are the idiomatic approach and
  cheap at this scale; a single big buffer with offsets is premature for
  startup-loaded meshes. Where offsets DO pay off: per-frame UBOs (stage 4)
  and streaming data later.
- Real bottlenecks as content grows will be draw calls / descriptor sets —
  solve with batching/instancing, texture atlasing, then descriptor indexing
  / bindless (Vulkan 1.2+), not with buffer consolidation.
- The existing interleaved vertex packing (`<8f` pos/color/uv) is already a
  sane data layout; keep it.

## Smaller polish

- Global mutable `CONFIG` module state → pass the config object explicitly
  (it's only read in one place, `measure`).
- `.spv` files are committed; consider generating them at build time and
  gitignoring them.
- No tests and no test scaffolding; even smoke tests for `find_memory_type`,
  `calculate_mip_levels`, and UBO packing would be cheap wins.
- `Vertex` dedup uses exact float equality as hash keys — works today, fragile
  tomorrow; quantize or use a tolerance-based key if models get more complex.
- `requires-python >= 3.14` is very bleeding-edge; consider lowering to 3.12+
  unless a 3.14 feature is actually needed.

## Priority

The pass split is done — assets are API-agnostic and the pass is composable.
Next biggest bang for the buck: simplify the abstraction stack (item 1)
before adding new rendering features. All quick-fix bugs are done; what
remains are design changes and polish.

## Fixed

- ~~Split `TrianglePass`~~ — done 2026-12-28 per the plan above: API-agnostic
  `Vertex`/`Mesh`/`Model`/`Texture` assets (`renderer/assets/`), `VulkanMesh`/
  `VulkanTexture` GPU wrappers, `graphics_pipeline.py` builder, `ubo.py`, and
  the pass renamed to `ScenePass` (`scene_pass.py`, 458 lines from 837).
- ~~Hardcoded aspect ratio~~ — projection now derives aspect from the live
  swapchain extent in `triangle_pass.py` `update()` (fixed 2026-12-28).
- ~~CWD-relative shader paths~~ — `load_shader_module` takes a `Path` and
  `triangle_pass.py` resolves shaders via `important_directories["shaders"]`;
  verified by launching from `C:\` (fixed 2026-12-28).
- ~~Animation "dead" bug~~ — not a bug; `elapsed_seconds = 0` is intentional.
- ~~Startup leak~~ — `Platform.__init__` is now atomic: a failing
  `VulkanBackend()`/`VulkanSurface()` unwinds the window and calls
  `glfw.terminate()`; the `hasattr` guards in `close()` are gone (fixed
  2026-12-28, verified with a simulated backend failure).
- ~~Misleading `frame_index`~~ — renamed to `image_index` through
  `RenderStage.update`, `VulkanRenderer._update_render_stages`, and
  `TrianglePass.update`, with a comment explaining the per-image indexing
  (fixed 2026-12-28).
- ~~Stale config~~ — `known-first-party = ["mosaic"]` and a real project
  description in `pyproject.toml` (fixed 2026-12-28).