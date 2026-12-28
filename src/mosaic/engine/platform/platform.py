"""Platform module."""

from typing import TYPE_CHECKING, override

import glfw

from mosaic.engine.platform.backend.vulkan.vulkan_backend import VulkanBackend
from mosaic.engine.platform.window.glfw_window import GLFWWindow
from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    from mosaic.engine.platform.window.window import Window


class Platform(Closable):
    """Class for managing platform specific implementations like window management and inputs."""

    @property
    def window(self) -> Window:
        return self._window

    @property
    def backend(self) -> VulkanBackend:
        return self._backend

    def __init__(self) -> None:
        if not glfw.init():
            error = "Failed to initialize GLFW"
            raise RuntimeError(error)

        # Construct atomically: if any step raises, unwind everything that
        # was already created so no window or GLFW state leaks. On success
        # both attributes are guaranteed to exist, so close() needs no guards.
        window: GLFWWindow | None = None
        backend: VulkanBackend | None = None
        try:
            window = GLFWWindow("Mosaic", 1280, 720)
            self._window = window
            backend = VulkanBackend(window)
            self._backend = backend
        except BaseException:
            if backend is not None:
                backend.close()
            if window is not None:
                window.close()
            glfw.terminate()
            raise

    def poll_events(self) -> None:
        """Poll the events from the platform."""
        glfw.poll_events()

    @override
    def close(self) -> None:
        """Close the platform."""
        # __init__ is atomic: if it raised, this object was never created,
        # so both attributes are guaranteed to exist here.
        self._backend.close()
        self._window.close()
        glfw.terminate()
