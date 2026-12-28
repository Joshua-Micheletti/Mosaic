# Copilot Instructions for Mosaic

## Project overview

Mosaic is a Python 3.14+ Vulkan raster-rendering engine that uses GLFW for the native window and `vulkan-py` for Vulkan bindings. It uses a `src` layout and `uv` for dependency and script management.

The application currently renders a textured, indexed Viking-room model through a Vulkan graphics pipeline. It uses Vulkan 1.3 features, including dynamic rendering and synchronization 2, rather than traditional Vulkan render passes and framebuffers.

The engine is meant to eventually support rendering backends beyond Vulkan: asset classes under `engine/renderer/assets/` are API-agnostic (CPU-side data only, no Vulkan types), and backend-specific GPU wrappers live in `engine/renderer/vulkan_renderer/`, mirroring the `RenderDriver`/`VulkanRenderer` split.

## Setup and validation commands

Install dependencies for the project and dev tooling:

```bash
uv sync --group dev
```

Run the application entry point:

```bash
uv run mosaic
# or
uv run python -m mosaic.main
```

Compile the Slang shaders:

```bash
uv run compile-shaders
```

Generate the pdoc API reference into `docs/` (gitignored):

```bash
uv run pdoc --output-dir docs mosaic
```

`slangc` must be available on `PATH`. The compiler script reads `src/mosaic/shaders/*.slang` and writes matching `.spv` files in the same directory.

Validated commands currently configured for this repo:

```bash
uv run ruff check src
uv run ty check src
```

There are no automated test files or pytest configuration checked in at the moment. Validation is currently driven by linting and static typing rather than a test suite.

## High-level architecture

The runtime ownership chain is:

- `src/mosaic/main.py` initializes `Config` from command-line arguments and creates `Application`.
- `Application` owns `Engine` and closes it after `run()` returns.
- `Engine` owns `Platform` and the abstract `Renderer`.
- `Renderer` delegates `run()`, `resize()`, and `close()` to a `RenderDriver`.
- `VulkanRenderer` is the current render driver. It owns the command pool and an ordered list of `RenderStage` objects (currently a single `ScenePass`).
- `Platform` initializes GLFW, owns `GLFWWindow`, and owns `VulkanBackend`.
- `VulkanBackend` owns the surface, physical/logical device, swapchain, and frame synchronization resources.

The Vulkan implementation is split across:

- `engine/platform/window/`: platform-independent `Window` abstraction and its GLFW implementation.
- `engine/platform/backend/vulkan/vulkan_surface.py`: Vulkan instance, validation setup, debug messenger, and window surface.
- `engine/platform/backend/vulkan/vulkan_device.py`: physical-device selection and logical-device/queue creation.
- `engine/platform/backend/vulkan/vulkan_swapchain.py`: swapchain creation and swapchain image views.
- `engine/platform/backend/vulkan/vulkan_frame_sync.py`: semaphores and in-flight fences.
- `engine/platform/backend/vulkan/vulkan_backend.py`: presentation loop, swapchain acquisition/presentation, and swapchain recreation.
- `engine/renderer/vulkan_renderer/vulkan_command_pool.py`: command pool and per-swapchain-image primary command buffers.
- `engine/renderer/vulkan_renderer/vulkan_render_stage.py`: lifecycle contract for a recorded rendering stage.
- `engine/renderer/assets/`: API-agnostic asset data — `Vertex`/`Mesh` (`mesh.py`), OBJ parsing with vertex dedup (`model.py`), image loading (`texture.py`). Pure CPU-side data, no Vulkan types or GPU handles.
- `engine/renderer/vulkan_renderer/vulkan_mesh.py` and `vulkan_texture.py`: upload those API-agnostic assets to the GPU and own the resulting Vulkan buffers/images/samplers. `vulkan_mesh.py` also exports `MESH_VERTEX_BINDINGS`/`MESH_VERTEX_ATTRIBUTES` — the vertex input descriptions matching the mesh packing; pass them to the pipeline builder so pipeline and packing stay in sync.
- `engine/renderer/vulkan_renderer/ubo.py`: the shared `UniformBufferObject`.
- `engine/renderer/vulkan_renderer/scene_pass.py`: depth resources, descriptors, pipeline creation via the builder, uniform updates, and draw recording for the demo scene.

The low-level Vulkan resource helpers live under `engine/utils/vulkan/`. `memory.py`, `texture.py`, `shader.py`, `transition_image_layout.py`, and `debug.py` contain shared buffer, image, shader, synchronization, and result-checking operations. `gpu_objects.py` provides the `GpuObjects` bag: owning classes register each Vulkan handle where it is created (`add`, `add_buffer`, `add_image`) and `close()` destroys them in reverse registration order, idempotently. `graphics_pipeline.py` contains the generalized graphics pipeline builder (`create_graphics_pipeline`) shared by render passes: its parameters default to the engine's standard opaque, depth-tested, back-face-culled triangle pipeline, and each pass overrides what its content needs. `graphics_pipeline.py` contains the generalized graphics pipeline builder (`create_graphics_pipeline`) shared by render passes: its parameters default to the engine's standard opaque, depth-tested, back-face-culled triangle pipeline, and each pass overrides what its content needs.

## Key conventions and repository-specific patterns

- Use package-qualified imports such as `from mosaic.engine...`; do not add relative imports.
- `Closable`, `Runnable`, and `Resizable` define the lifecycle interfaces. Resource-owning objects implement `close()` and shutdown in reverse-construction order. Renderer resources must be released while the logical device is still alive. Vulkan handles are owned through the `GpuObjects` bag (`engine/utils/vulkan/gpu_objects.py`): register handles at creation time and let `close()` unwind them in reverse order instead of writing destroy lists by hand; mapped memory must be unmapped before it is freed.
- Preserve the Vulkan resource ownership chain: `Application -> Engine -> Platform/Renderer -> VulkanBackend/RenderStages`. In the backend, close frame synchronization and swapchain resources before the device and instance.
- Keep GLFW/window code under `engine/platform/window/` and Vulkan setup under `engine/platform/backend/vulkan/`. Keep reusable Vulkan data and resource operations in `engine/utils/vulkan/`.
- Low-level Vulkan calls use `ctypes` structures and `vulkan_py as vk`. Check Vulkan return values with `mosaic.engine.utils.vulkan.debug.check(...)` unless a function intentionally handles a specific result such as swapchain out-of-date/suboptimal.
- Use synchronization 2 (`vkCmdPipelineBarrier2`) and dynamic rendering (`vkCmdBeginRendering`/`vkCmdEndRendering`) for the existing rendering path. Do not assume render-pass/framebuffer abstractions exist.
- Resize handling must handle zero-sized framebuffers. `GLFWWindow.wait_for_framebuffer()` blocks through `glfw.wait_events()` until the framebuffer is usable.
- Assets are API-agnostic: `engine/renderer/assets/` holds pure CPU-side data with no Vulkan types or GPU handles; backend-specific GPU objects live in backend packages. A future backend adds its own wrappers and reuses the same assets.
- `ScenePass` takes its model/texture paths as constructor parameters, defaulting to the Viking-room files resolved from `important_directories` in `engine/utils/path_utils.py`, which maps to package assets and shaders. Keep model data, texture data, and shaders in `src/mosaic/assets/` and `src/mosaic/shaders/`.
- Use the existing shader module loader and utility functions for GPU resources instead of creating unrelated wrappers.
- Command-line configuration is parsed once in `main()` and accessed with `config.get_config()`. The global mutable `CONFIG` singleton is **intentional** — constructor threading of the config was tried and reverted because it hurt readability; do not propose it again. The `--performance-metrics` flag enables the `measure` decorator in `Renderer.run()`, `--no-vsync` makes `VulkanSwapchain` choose `VK_PRESENT_MODE_IMMEDIATE_KHR` instead of MAILBOX/FIFO (frames presented without waiting for the display refresh), `--samples N` enables N-sample MSAA (1 disables; clamped to the largest count the GPU supports — the swapchain owns the multisampled targets and `ScenePass` resolves them into the swapchain image within the same command buffer), and `-v`/`--verbose` lowers the engine log level to DEBUG (surfaces validation info messages).
- Engine logging uses the `logging` module under the `mosaic` root, configured once by `main()` via `engine/utils/logging_setup.py` (stderr output). New modules use `logging.getLogger(__name__)` instead of `print()`; `shaders/compile.py` is the deliberate exception (build-tool progress).

## Notes for future Copilot sessions

- Before changing startup or teardown, trace the full initialization and close sequence.
- When changing swapchain behavior, update or recreate `VulkanFrameSync`, `VulkanCommandPool`, swapchain-dependent render stages, and command buffer recording together.
- When changing the rendering pass, update pipeline state, descriptors, uniform data, depth resources, draw recording, and resize cleanup together.
- If adding a module, place it under the appropriate `mosaic.engine.*` namespace and follow the existing lifecycle and import conventions.
- Run `uv run ruff check src` and `uv run ty check src` after code changes. Both are configured by `pyproject.toml`; static validation is the primary automated check because there is currently no test suite.
