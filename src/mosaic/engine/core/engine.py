"""Engine Module."""

import logging
import time
from typing import TYPE_CHECKING, override

from pyglm import glm

from mosaic.engine.core.camera.camera import Camera
from mosaic.engine.core.entity.entity_store import EntityStore
from mosaic.engine.core.entity.registry import AssetRegistry
from mosaic.engine.core.scene.test_scene import TestScene
from mosaic.engine.platform.input.input import Key
from mosaic.engine.platform.platform import Platform
from mosaic.engine.renderer.renderer import Renderer
from mosaic.engine.renderer.vulkan_renderer.vulkan_renderer import VulkanRenderer
from mosaic.engine.utils.lifecycle.closable import Closable
from mosaic.engine.utils.lifecycle.runnable import Runnable
from mosaic.engine.utils.telemetry.performance import measure_block, measure_call

if TYPE_CHECKING:
    # annotation-only: the engine talks to whatever Scene subclass it builds
    from mosaic.engine.core.scene.scene import Scene

logger = logging.getLogger(__name__)


class Engine(Closable, Runnable):
    """Manage the application lifecycle and render loop."""

    def __init__(self) -> None:
        self._platform = Platform()
        # Construct atomically (same unwind as Platform.__init__): if any
        # step below raises, the platform is closed so the window, GLFW and
        # Vulkan state it owns never leak
        try:
            # the composition layer owns the resource table and the entity data
            # (see scene-ownership.md): the registry interns the scene's
            # string IDs (files → IDs → assets), and the store owns every
            # entity's transform state, resource IDs and packed matrices. The
            # renderer borrows the store and the registry — a future backend
            # consumes the same data (API-agnostic assets, no backend types).
            # All scene-side logic lives behind the Scene ABC
            # (core/scene/scene.py): a scene describes the starting situation
            # and writes new state each frame; the engine only hands it the
            # elapsed time.
            self._assets = AssetRegistry()
            self._store = EntityStore(self._assets)
            # the scene: the engine only knows the Scene ABC — the concrete
            # scene below is swapped here when testing (TestScene exercises the
            # authoring API; DemoScene is the big grid scene)
            self._scene: Scene = TestScene(self._store, self._assets)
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
                driver=VulkanRenderer(
                    self._platform.backend,
                    self._store,
                    self._assets,
                    self._camera,
                    # the scene's declared lights: borrowed by the renderer and
                    # repacked into the scene pass's per-image lights UBO each
                    # frame (lights may move any frame)
                    self._scene.lights,
                    # the scene's sky: the registry name of its sky cubemap
                    # (None when the scene declares no sky); the renderer
                    # resolves it and the sky pass draws it after the scene
                    self._scene.sky_cubemap_name,
                )
            )
        except BaseException:
            self._platform.close()
            raise

    @override
    def run(self) -> None:
        """Run the render loop until the window is closed."""
        # frame timer for the camera: monotonic so it can't jump with
        # wall-clock changes (NTP, suspend/resume)
        last_time = time.monotonic()
        while not self._platform.window.should_close:
            # the whole iteration is the frame's CPU cost — input, camera,
            # simulation, store sync, render submit. Measured as one block
            # so it can be compared against the GPU's per-pass times
            with measure_block("Frame"):
                self._platform.poll_events()

                # drain this frame's input events; consumers (the camera)
                # query state/edges after this point
                self._platform.input.update()

                keyboard = self._platform.input.keyboard

                # ESC quits: breaking here hands control back to
                # Application, whose finally block closes the engine down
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
                dt = now - last_time
                last_time = now
                self._camera.update(self._platform.input, dt, mouse_look=self._cursor_grabbed)

                # advance the scene's simulation — it only writes the new
                # transform state — then let the entity store diff that state
                # against what the GPU last saw and publish only what changed
                measure_call("Scene.update", self._scene.update, dt)
                measure_call("EntityStore.sync", self._store.sync)

                # the new size is not passed on: the driver reads the
                # window/swapchain state itself when it rebuilds
                size = self._platform.window.handle_resize()
                if size is not None:
                    self._renderer.resize()

                self._renderer.run()

    @override
    def close(self) -> None:
        """Close the engine and clean up resources."""
        self._renderer.close()
        # the engine owns the CPU-side textures (via the registry's cache):
        # release their pixel data now that the renderer (and its passes)
        # are gone
        self._assets.close()
        self._platform.close()
