# Mosaic

A general-purpose Vulkan rendering engine written in Python, with an
incline towards making games. Currently renders a textured, indexed model
with dynamic rendering and per-frame uniform updates.

The development of this Engine is done with the usage of AI (Qwen 4 35B).

## Features

- Vulkan 1.3 dynamic rendering with synchronization2
- Slang → SPIR-V shader pipeline (`compile-shaders`)
- Mipmapped anisotropic textures, depth buffer, per-swapchain-image
  command buffers and uniform buffers
- Resize-aware swapchain (projection follows the live window aspect)
- Toggleable vsync (`--no-vsync` presents frames with immediate mode)
- GLFW windowing
- Fly camera: yaw/pitch mouse-look (no roll), WASD + Space/Ctrl movement,
  view/projection matrices feeding the existing UBO path
- Backend-swappable input layer: keyboard/mouse state with per-frame
  edges and normalized (0..1) cursor motion; ESC quits, ALT toggles the
  cursor grab

## Requirements

- Python 3.14+
- A Vulkan 1.3-capable GPU with current drivers
- [uv](https://docs.astral.sh/uv/) for dependency management
- [`slangc`](https://github.com/shader-slang/slang/releases) — only needed
  to recompile shaders after editing `.slang` files; prebuilt SPIR-V is
  committed, so running the engine works without it

## Quick start

```bash
uv sync --group dev
uv run mosaic
```

If you change anything under `src/mosaic/shaders/`:

```bash
uv run compile-shaders
```

## Documentation

The API reference is generated from docstrings with [pdoc](https://pdoc.dev)
into `docs/` (gitignored):

```bash
uv run pdoc --output-dir docs mosaic
```

Then open `docs/index.html` in a browser, or run `uv run pdoc mosaic` for a
live-reloading server.

## Project layout

```
src/mosaic/
  main.py                 entry point
  assets/                 models and textures
  shaders/                Slang sources + the compile script
  engine/
    core/                 Application and Engine lifecycle, fly Camera
    platform/             GLFW window, input adapter, and the Vulkan backend
    renderer/             API-agnostic assets, render drivers and passes
    utils/                Vulkan helpers, lifecycle, telemetry
```

## Roadmap

- Path tracing
- Multiple rendering backends — assets stay backend-agnostic; Vulkan is the
  first implementation
- Game-oriented engine features on top of the now-working input layer and
  fly camera (action mapping, animation, ...)

## License

MIT — see [LICENSE](LICENSE).