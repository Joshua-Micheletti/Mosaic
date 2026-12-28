# Mosaic Engine — Review Notes

Review of the Vulkan rendering engine in `src/mosaic`, dated 2026-12-28.
The sections before "Completed" are the live backlog; everything already
implemented is condensed into the history at the bottom.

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

## Smaller polish

- Global mutable `CONFIG` module state → pass the config object explicitly
  (read by `measure` and by the swapchain's present-mode choice).
- `.spv` files are committed; consider generating them at build time and
  gitignoring them.
- No tests and no test scaffolding; even smoke tests for `find_memory_type`,
  `calculate_mip_levels`, and UBO packing would be cheap wins.
- `Vertex` dedup uses exact float equality as hash keys — works today, fragile
  tomorrow; quantize or use a tolerance-based key if models get more complex.
- `requires-python >= 3.14` is very bleeding-edge; consider lowering to 3.12+
  unless a 3.14 feature is actually needed.

## Priority

Next biggest bang for the buck: simplify the abstraction stack (item 1)
before adding new rendering features. What remains are design changes and
polish — all quick-fix bugs and the pass split are done.

## Completed

All on 2026-12-28, each verified with ruff + ty (+ engine launch for runtime
changes):

- **Quick-fix bugs:** hardcoded projection aspect (now derived from the live
  swapchain extent), CWD-relative shader paths (now resolved via
  `important_directories`), misleading `frame_index` name (now `image_index`
  through the whole update path), startup leak (`Platform.__init__` is atomic
  with try/except unwind), stale pyproject config. The "dead animation" was
  not a bug — `elapsed_seconds = 0` is intentional.
- **TrianglePass split:** the ~840-line tutorial monolith became
  `ScenePass` (`scene_pass.py`). API-agnostic asset data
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