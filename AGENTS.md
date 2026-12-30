# AGENTS.md — Mosaic Engine

Instructions for AI coding agents (and humans) working on this repository.
Follow the current user request first; this file supplies the context.

## What this project is

Mosaic is a general-purpose rendering/game engine in Python, built on
`vulkan-py` with a GLFW window. It started from the Vulkan tutorials and is
now evolving toward game development. Dynamic rendering + synchronization2
(Vulkan 1.3), Slang shaders compiled to SPIR-V, src-layout package under
`src/mosaic`, dependencies managed with `uv`.

**Multi-backend goal:** the engine is meant to eventually support rendering
backends beyond Vulkan. Keep asset/resource classes API-agnostic (see
Conventions) so a future backend can consume the same assets.

## Commands

```powershell
uv sync --group dev          # install deps + dev tooling
uv run mosaic                # run the engine (entry point)
uv run python -m mosaic.main # same thing
uv run mosaic --no-vsync     # run without vsync (IMMEDIATE present mode)
uv run mosaic --samples 4    # 4x MSAA (clamped to the GPU's supported counts)
uv run mosaic -v             # debug-level logging (validation info messages)
uv run ruff check src        # lint (required before finishing any change)
uv run ty check src          # type check
uv run compile-shaders       # recompile Slang shaders to SPIR-V
uv run pdoc --output-dir docs mosaic   # regenerate API docs (gitignored)
```

pdoc prints `NameError`-style warnings for TYPE_CHECKING-only annotations on
private class attributes (a Python 3.14 lazy-annotation quirk). They are
expected and harmless — the generated pages are complete.

**Required after every change to source code, before reporting back:**

```powershell
uv run ruff check . --fix    # apply all safe auto-fixes
uv run ruff format .         # format
```

Then re-run `uv run ruff check src` and `uv run ty check src` to confirm the
tree is clean.

There is no test suite yet. Validation = ruff + ty + launching the engine.
When adding tests, use pytest (add it to the `dev` dependency group).

## Architecture (current tree)

```
src/mosaic/
  main.py                        entry point: creates Application, runs it
  assets/                        models (.obj) and textures (.png/.jpg)
  shaders/                       Slang sources + compile.py (compiles to .spv)
  engine/
    core/                        Application (lifecycle/teardown), Engine (main loop),
                                 camera/ (Camera: fly camera — yaw/pitch,
                                 view/projection matrices),
                                 entity/ (EntityStore — single owner of all
                                 entity data: state + rest anchors + int32
                                 resource ids; diffs, composes into a packed
                                 matrix buffer, publishes via version counter;
                                 EntityHandle — per-entity authoring façade;
                                 AssetRegistry — string IDs interned to dense
                                 int32 ids, owns the asset caches),
                                 scene/ (DemoScene — the starting situation +
                                 per-frame motion; lean by design, see
                                 scene-ownership.md)
    platform/
      platform.py                façade: GLFW init, window, Vulkan backend; owns close()
      window/                    Window abstraction + glfw_window (CLIENT_API = NO_API,
                                 cursor grab for mouse-look)
      input/                     backend-agnostic Input (Key/MouseButton enums,
                                 Keyboard/Mouse state, Input façade) + glfw_input
                                 adapter (callbacks; cursor normalized 0..1 here)
      backend/vulkan/            low-level Vulkan: surface, device, swapchain,
                                 command pool, frame sync, VulkanBackend
    renderer/
      renderer.py                Renderer (wraps driver, attaches @measure)
      render_driver.py           RenderDriver abstraction
      assets/                    API-agnostic asset data: Vertex, Mesh, Model,
                                 Texture (no GPU handles — multi-backend);
                                 AssetRegistry lives in core/entity/
      vulkan_renderer/           VulkanRenderer + per-pass classes
        scene_pass.py            ScenePass: assets, UBOs, descriptors, depth,
                                 draw recording
        vulkan_mesh.py           VulkanMesh: GPU buffers for a Mesh + the
                                 shared MESH_VERTEX_BINDINGS/ATTRIBUTES
        vulkan_texture.py        VulkanTexture: GPU image/view/sampler
        ubo.py                   UniformBufferObject
    utils/
      config.py                  global mutable CONFIG (intentional — see
                                 working notes; do not thread config
                                 through constructors)
      logging_setup.py           root "mosaic" logger, stderr handler, level
      path_utils.py              PACKAGE_ROOT / important_directories
      lifecycle/                 Closable, Resizable, Runnable protocols
      media/image/               image loading (Pillow)
      telemetry/                 performance measurement
      vulkan/                    check(), memory, shader, texture, pipeline,
                                 layout helpers, GpuObjects handle bag
```

Startup/shutdown ownership: `Application → Engine → Platform → Window/Backend`.
Preserve this when touching startup or teardown.

## Conventions

- Package-qualified imports (`from mosaic.engine...`), never relative.
- Keep raw Vulkan/GLFW calls confined to `platform/` and `backend/vulkan/`;
  higher layers use the wrappers.
- **Assets are API-agnostic.** `engine/renderer/assets/` holds pure CPU-side
  data (mesh vertices/indices, texture pixels) with no Vulkan types or GPU
  handles. Backend-specific GPU objects (buffers, images, samplers) live in
  backend packages — currently `renderer/vulkan_renderer/` (`VulkanMesh`,
  `VulkanTexture`, …) — mirroring the `RenderDriver`/`VulkanRenderer` split.
  A future backend adds its own wrappers and reuses the same assets.
- Wrap Vulkan calls with `check(...)` from the vulkan utils; follow the
  existing ctypes/vk.* struct pattern in the backend layer.
- Ownership/lifecycle: every allocating object implements `close()`; parents
  destroy children in reverse creation order. Vulkan handles are owned via
  the `GpuObjects` bag (`utils/vulkan/gpu_objects.py`): register each handle
  where it is created; `close()` destroys in reverse registration order and
  is idempotent. Use `add_buffer`/`add_image` for buffer+memory and
  view+image+memory units.
- Decorate every overridden method with `@override` (from `typing`, already
  used in the codebase, e.g. `scene_pass.py`). When adding a new method
  that overrides a base-class method, add the decorator in the same change.
- Python 3.14 target (`requires-python >= 3.14`), line length 100,
  ruff `select = ALL` with a curated ignore list. Don't silence new rules
  casually — fix or justify.
- Shaders are Slang (`.slang`) compiled to `.spv` by `compile-shaders`.
  Never hand-edit `.spv` files. Shader paths must be resolved via
  `PACKAGE_ROOT`/`important_directories`, never CWD-relative strings.
- **Readability first.** Write all code in the most humanly readable form:
  format it so it reads easily, and comment wherever behavior is not obvious
  from the code itself. Comments explain *why* at the Vulkan-spec level where
  the API is subtle. Prefer clear names and straightforward structure over
  clever one-liners; the codebase is heavily commented — keep that style.

## Working style for agents

1. **Small, scoped tasks.** One concern per change. Read the relevant files
   before editing; prefer minimal edits over rewrites.
2. **Verify before done.** After each change: `uv run ruff check . --fix`,
   `uv run ruff format .`, then `uv run ruff check src` and `uv run ty check
   src`, and launch the engine if the change touches runtime behavior. Never
   claim a graphics change works without running it.
3. **Shaders:** if `.slang` changes, run `uv run compile-shaders` before
   testing the engine.
4. **No unreviewed drive-by refactors.** If you notice unrelated issues while
   working, add them to `REVIEW.md` instead of fixing them in the same change.
5. **Temp files go in `agent-temp/`.** Any temporary file an agent needs
   (logs, scratch scripts, test output) must be created inside
   `<project-root>/agent-temp/`, never at the repo root or elsewhere. The
   folder is gitignored. Clean up files there when done if they are no longer
   useful.
6. **REVIEW.md is the backlog.** Update it when items are fixed. Do not start
   major refactors it warns against without the user's go-ahead.

## Current priorities (from REVIEW.md, 2026-12-28)

All quick-fix bugs are done (2026-12-28). Standing notes from those fixes:

- `elapsed_seconds = 0` in `scene_pass.py` is intentional (animation
  pinned off) — do not "fix" it.
- Asset/shader paths resolve via `important_directories`/`PACKAGE_ROOT` —
  keep new paths package-relative.
- `Platform.__init__` is atomic with try/except unwind — keep new Platform
  construction inside that try block.
- `update()` takes `image_index`, not a frame counter — per-image
  UBO/descriptor indexing is intentional.
- Engine logging goes through `logging` under the `mosaic` root
  (`utils/logging_setup.py`, configured in `main()`); new modules use
  `logging.getLogger(__name__)`, never `print()`. `shaders/compile.py` is
  the one deliberate exception (build-tool progress on stdout).
- The global mutable `CONFIG` in `utils/config.py` is **intentional**
  (set once in `main()`, read via `get_config()` by `measure` and the
  swapchain's present-mode/sample-count choice). Explicit config threading
  through constructors was implemented, tried, and reverted — it hurt
  readability more than the singleton did. Don't propose it again.
- MSAA (`--samples N`, 1 = off): `VulkanSwapchain` picks the sample count
  once via `utils/vulkan/sample_count.py` (single source of truth; it also
  adds `TRANSFER_DST` to the swapchain usage when >1). `ScenePass` owns the
  multisampled color target per swapchain image plus the depth image (which
  must use the same sample count — Vulkan requires matching attachment
  counts), renders into the target, and resolves with `vkCmdResolveImage`
  inside the *same* command buffer, so backend/submission flow is unchanged.

The `triangle_pass.py` split is done (2026-12-28): the pass is now
`scene_pass.py` (`ScenePass`), with API-agnostic assets in `renderer/assets/`
and Vulkan GPU wrappers in `vulkan_renderer/`.

The input layer + fly camera are done (2026-12-29): `platform/input/`
(backend-agnostic `Input` with keyboard/mouse subsystems — press/release
edges, normalized 0..1 cursor position, per-frame motion deltas — fed by a
GLFW callback adapter; pixels never cross the boundary) and `core/camera.py`
(yaw/pitch, no roll; WASD + Space/Ctrl movement; mouse-look gated on the
cursor grab; Engine owns it and runs the monotonic frame timer, ScenePass
reads its view/projection matrices). ESC quits, ALT toggles the cursor
grab. Next up, in order:

1. Collapse the 5-layer abstraction stack (Application/Engine/Renderer/
   RenderDriver/VulkanRenderer) — several layers add no value yet.
2. Then: pipeline cache, test scaffolding. (RAII-style GPU handles and
   `print()` → `logging` are done — see `GpuObjects` in
   `utils/vulkan/gpu_objects.py` and `configure_logging` in
   `utils/logging_setup.py`.)