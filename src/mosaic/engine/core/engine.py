"""Engine Module."""

import logging
import time
from typing import override

from pyglm import glm

from mosaic.engine.core.camera import Camera
from mosaic.engine.platform.input.input import Input, Key, MouseButton
from mosaic.engine.platform.platform import Platform
from mosaic.engine.renderer.assets.cache import ModelCache, TextureCache
from mosaic.engine.renderer.assets.scene import Scene, SceneEntity
from mosaic.engine.renderer.renderer import Renderer
from mosaic.engine.renderer.vulkan_renderer.vulkan_renderer import VulkanRenderer
from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.lifecycle.runnable import Runnable
from mosaic.engine.utils.path_utils import important_directories

logger = logging.getLogger(__name__)


class Engine(Closable, Runnable):
    """Manage the application lifecycle and render loop."""

    def __init__(self) -> None:
        self._platform = Platform()
        # the composition layer owns the scene and its asset caches: the
        # scene is API-agnostic content data (no backend types), so it is
        # built here and borrowed by the renderer — a future backend's
        # renderer consumes the same scene (see multi-mesh-rendering.md §5)
        self._model_cache = ModelCache()
        self._texture_cache = TextureCache()
        self._scene = self._build_scene()
        # the composition layer owns the camera too: it is backend-agnostic
        # state (orientation + view/projection matrices), borrowed by the
        # renderer and read by the scene pass each frame. The initial
        # orientation reproduces the previous hardcoded lookAt: from
        # (2, 2, 2) toward the origin, Z-up (see camera.py)
        self._camera = Camera(position=glm.vec3(2.0, 2.0, 2.0))
        self._camera.look_at(glm.vec3(0.0, 0.0, 0.0))
        # mouse-look needs the cursor out of the way: grab it so movement
        # keeps arriving at the window edges (GLFW hides it in this mode).
        # ALT toggles this (see run()); the engine mirrors the state since
        # the window doesn't expose it
        self._cursor_grabbed = True
        self._platform.window.set_cursor_grabbed(True)
        self._renderer = Renderer(
            driver=VulkanRenderer(self._platform.backend, self._scene, self._camera)
        )
        # last-seen cursor position, for the change-only logging in
        # _log_input_edges (-1.0 sentinel: the first reading always logs)
        self._last_mouse_x = -1.0
        self._last_mouse_y = -1.0

    def _build_scene(self) -> Scene:
        """
        Build the demo scene: two entities sharing one mesh.

        Both entities reference the same viking room Mesh object, so
        ScenePass uploads it once (a single vertex/index buffer pair) and
        draws it twice with different transforms and textures — the
        identity-based dedup in action. Assets go through the caches, so
        the same file loaded twice yields the same object.

        Transforms are static for now (animation writes entity.model per
        frame later).
        """
        # the cache returns the Model wrapper; the scene holds the inner
        # Mesh (pure geometry data) — both entities reference the same
        # object, which is what the pass deduplicates on
        mesh = self._model_cache.get(important_directories["models"] / "viking_room.obj").mesh
        room_texture = self._texture_cache.get(
            important_directories["textures"] / "viking_room.png"
        )
        alt_texture = self._texture_cache.get(important_directories["textures"] / "viking_room.png")

        return Scene(
            entities=[
                SceneEntity(mesh=mesh, texture=room_texture, model=glm.mat4(1.0)),
                # second copy of the same mesh: scaled down and offset so
                # both are visible from the default camera
                SceneEntity(
                    mesh=mesh,
                    texture=alt_texture,
                    model=glm.translate(
                        glm.scale(glm.mat4(1.0), glm.vec3(0.5)), glm.vec3(1.0, 0.0, 1.0)
                    ),
                ),
            ]
        )

    @override
    def run(self) -> None:
        """Run the render loop until the window is closed."""
        # frame timer for the camera: monotonic so it can't jump with
        # wall-clock changes (NTP, suspend/resume)
        last_time = time.monotonic()
        while not self._platform.window.should_close:
            self._platform.poll_events()

            # drain this frame's input events; consumers (the camera)
            # query state/edges after this point
            self._platform.input.update()

            keyboard = self._platform.input.keyboard

            # ESC quits: breaking here hands control back to Application,
            # whose finally block closes the engine down
            if keyboard.was_pressed(Key.ESCAPE):
                logger.info("escape pressed: closing")
                break

            # ALT toggles the cursor grab: released for the OS cursor
            # (menus, window management), grabbed again to resume
            # mouse-look. Edge-triggered, so holding ALT doesn't re-toggle
            # every frame
            if keyboard.was_pressed(Key.ALT):
                self._cursor_grabbed = not self._cursor_grabbed
                self._platform.window.set_cursor_grabbed(self._cursor_grabbed)
                logger.info("cursor grabbed: %s", self._cursor_grabbed)

            # advance the camera with real elapsed time so movement is
            # frame-rate independent (mouse deltas need no scaling — they
            # are already integrated displacements, see camera.py).
            # Mouse-look only applies while the cursor is grabbed: a free
            # cursor must not steer the view
            now = time.monotonic()
            self._camera.update(
                self._platform.input, now - last_time, mouse_look=self._cursor_grabbed
            )
            last_time = now

            # self._log_input_edges()

            size = self._platform.window.handle_resize()
            if size is not None:
                self._renderer.resize(width=size[0], height=size[1])

            self._renderer.run()

    def _log_input_edges(self) -> None:
        """
        Log every key / mouse-button edge so the input path can be checked.

        TEMPORARY (input-and-camera.md §7): confirmed by hand. Remove (or
        demote to debug) once verified.
        """
        user_input: Input = self._platform.input
        for key in Key:
            if user_input.keyboard.was_pressed(key):
                logger.info("key pressed: %s", key.name)
            elif user_input.keyboard.was_released(key):
                logger.info("key released: %s", key.name)
        for button in MouseButton:
            if user_input.mouse.was_pressed(button):
                logger.info("mouse button pressed: %s", button.name)
            elif user_input.mouse.was_released(button):
                logger.info("mouse button released: %s", button.name)

        # log the cursor only when it actually moved (position or delta) —
        # logging every frame floods the log before first use
        mouse = user_input.mouse
        if mouse.x != self._last_mouse_x or mouse.y != self._last_mouse_y:
            self._last_mouse_x, self._last_mouse_y = mouse.x, mouse.y
            logger.info(
                "mouse position: %.3f %.3f (delta %.3f %.3f)",
                mouse.x,
                mouse.y,
                mouse.dx,
                mouse.dy,
            )

    @override
    def close(self) -> None:
        """Close the engine and clean up resources."""
        self._renderer.close()
        # the engine owns the CPU-side textures (via the cache): release
        # their pixel data now that the renderer (and its passes) are gone
        self._texture_cache.close()
        self._platform.close()
