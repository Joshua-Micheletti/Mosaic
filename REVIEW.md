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

## Bugs to fix first

1. **Animation is dead** — `triangle_pass.py` `update()`:
   `elapsed_seconds = 0` overrides the computed elapsed time, so the model
   never rotates. One-line fix.
2. **Hardcoded aspect ratio** — projection uses `1280/720` while the viewport
   comes from the live swapchain extent. Any window resize distorts the image.
   Pass the real aspect through.
3. **Shader paths are CWD-relative** — `"./src/mosaic/shaders/triangle.vert.spv"`
   only works if you launch from the project root. Use
   `important_directories["shaders"]` (via `PACKAGE_ROOT`) and take a `Path`,
   not `str`, in `load_shader_module`.
4. **Startup leak** — if `VulkanBackend()` or `VulkanSurface()` raises during
   `Platform.__init__`, the window is never destroyed and `glfw.terminate()`
   never runs. Wrap construction in try/except (the `hasattr` checks in
   `Platform.close()` are a symptom; make construction atomic instead).
5. **Misleading `frame_index` in `update()`** — the backend actually passes the
   *image* index to `update_frame()`, and the UBO/descriptor indexing happens
   to match because of that. It works, but rename it or the next person will
   "fix" it into a real bug.
6. **Stale config** — `pyproject.toml` isort still says
   `known-first-party = ["myproject"]`, and the project description is still
   "Add your description here".

## Design changes

7. **Split `TrianglePass` (~830 lines) apart.** It currently mixes four
   responsibilities: OBJ/texture asset loading, depth resource creation,
   pipeline creation, and draw recording. Extract:
   - a `Mesh`/`Model` asset class (the `_load_model` dedup logic is reusable),
   - a `Texture` class,
   - a pipeline-builder helper.

   Without this, rendering a second textured model means copy-pasting most of
   the class.
8. **Simplify the abstraction stack.** `Application` → `Engine` → `Renderer` →
   `RenderDriver` → `VulkanRenderer` is five layers, but:
   - `Application` and `Engine` are near-identical (and `Application.close()`
     still has a commented-out leftover),
   - `RenderDriver` declares no abstract methods,
   - `Renderer` exists only to attach one `@measure` decorator.

   Collapse to one or two classes — the indirection isn't buying anything yet.
9. **Own GPU resources with RAII-style handles.** Every class hand-maintains
   destroy lists in `close()` with strict ordering assumptions (pipeline before
   layout, views before images, …). A small `GpuObject` wrapper
   (or context-manager pattern) that destroys on release would eliminate a
   whole class of leak/use-after-free bugs as the engine grows.
10. **`RenderStage.resize()` is dead code** — `VulkanRenderer.resize()` never
    calls it (passes get fully recreated instead), and the `resize(width,
    height)` parameters are ignored everywhere. Either wire it up (much cheaper
    than recreating passes) or delete it.
11. **Replace `print()` with `logging`** — GPU name, validation messages, and
    perf metrics all print. Validation spam in particular deserves level
    control.
12. **Add a pipeline cache** — the pipeline is created with `VkPipelineCache(0)`;
    shader recompilation on every launch will be slow once there are more
    pipelines.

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

Biggest bang for the buck: fix items 1–3 (one-liners), then item 7 (split the
pass) before adding any new rendering features — everything else gets harder
the more the monolith grows.