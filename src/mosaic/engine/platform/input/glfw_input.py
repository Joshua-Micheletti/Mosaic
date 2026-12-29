"""GLFW input adapter: window callbacks → backend-agnostic Input state."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import glfw

from mosaic.engine.platform.input.input import Input, Key, MouseButton
from mosaic.engine.utils.lifecycle.closable import Closable

if TYPE_CHECKING:
    from ctypes import _Pointer

    from mosaic.engine.platform.window.glfw_window import GLFWWindow

# The mapping from GLFW keys to logical keys: the only place that knows
# GLFW's codes. Keys not listed here are dropped at the boundary — the
# engine never sees them. Add entries here (and to the Key enum) to
# support a new key; a different backend would build its own mapping.
_KEY_MAP: dict[int, Key] = {
    glfw.KEY_W: Key.W,
    glfw.KEY_A: Key.A,
    glfw.KEY_S: Key.S,
    glfw.KEY_D: Key.D,
    glfw.KEY_Q: Key.Q,
    glfw.KEY_E: Key.E,
    glfw.KEY_LEFT: Key.ARROW_LEFT,
    glfw.KEY_RIGHT: Key.ARROW_RIGHT,
    glfw.KEY_UP: Key.ARROW_UP,
    glfw.KEY_DOWN: Key.ARROW_DOWN,
    glfw.KEY_LEFT_SHIFT: Key.SHIFT,
    glfw.KEY_RIGHT_SHIFT: Key.SHIFT,
    glfw.KEY_LEFT_CONTROL: Key.CONTROL,
    glfw.KEY_RIGHT_CONTROL: Key.CONTROL,
    glfw.KEY_LEFT_ALT: Key.ALT,
    glfw.KEY_RIGHT_ALT: Key.ALT,
    glfw.KEY_SPACE: Key.SPACE,
    glfw.KEY_ESCAPE: Key.ESCAPE,
}

_MOUSE_BUTTON_MAP: dict[int, MouseButton] = {
    glfw.MOUSE_BUTTON_LEFT: MouseButton.LEFT,
    glfw.MOUSE_BUTTON_RIGHT: MouseButton.RIGHT,
    glfw.MOUSE_BUTTON_MIDDLE: MouseButton.MIDDLE,
}


def _noop_callback(*_args: object) -> None:
    """
    Stand-in for "no callback" in callback detachment.

    The glfw stubs type the callback parameter as non-optional, so
    ``None`` (GLFW's NULL = unset) doesn't type-check. A do-nothing
    callable is equivalent for our purposes — the adapter state is never
    touched once this is registered.
    """


class GLFWInput(Closable):
    """
    Binds GLFW's input callbacks to an ``Input`` object.

    Captures via callbacks rather than ``glfw.get_key``-style polling: the
    idle cost is zero, per-frame cost scales with the events that actually
    happened, and every consumer shares one drain instead of paying a C
    call per query. Callbacks record into the ``Input`` event buffers;
    ``Input.update()`` (called once per frame by the engine loop) turns
    them into state. Callbacks fire on the thread that calls
    ``glfw.poll_events()`` — the main thread — so no synchronization.

    ``close()`` detaches the callbacks *before* the window is destroyed;
    a callback pointing at freed state would be a use-after-free crash.
    ``Platform`` closes this before the window accordingly.
    """

    _window: _Pointer[glfw._GLFWwindow]
    _input: Input

    def __init__(self, window: GLFWWindow, input_state: Input) -> None:
        self._window = window.window
        self._input = input_state

        glfw.set_key_callback(self._window, self._on_key)
        glfw.set_mouse_button_callback(self._window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(self._window, self._on_cursor_pos)

    @override
    def close(self) -> None:
        """Detach the callbacks so none can fire after teardown."""
        glfw.set_key_callback(self._window, _noop_callback)
        glfw.set_mouse_button_callback(self._window, _noop_callback)
        glfw.set_cursor_pos_callback(self._window, _noop_callback)

    def _on_key(
        self,
        _window: _Pointer[glfw._GLFWwindow],
        key: int,
        _scancode: int,
        action: int,
        _mods: int,
    ) -> None:
        logical = _KEY_MAP.get(key)
        if logical is None:
            return  # unmapped key: dropped at the boundary
        if action == glfw.REPEAT:
            # OS auto-repeat artifact: is_down() already answers "held",
            # and letting repeats through would spam the edge queries
            return
        self._input.record_key(logical, action == glfw.PRESS)

    def _on_mouse_button(
        self,
        _window: _Pointer[glfw._GLFWwindow],
        button: int,
        action: int,
        _mods: int,
    ) -> None:
        logical = _MOUSE_BUTTON_MAP.get(button)
        if logical is None:
            return  # extra buttons (4/5 etc.): dropped at the boundary
        self._input.record_mouse_button(logical, action == glfw.PRESS)

    def _on_cursor_pos(
        self,
        _window: _Pointer[glfw._GLFWwindow],
        x: float,
        y: float,
    ) -> None:
        # GLFW reports pixels relative to the window's content area,
        # origin at the top-left corner, y growing downward. Normalize to
        # 0..1 of the content area here, at the boundary: the engine works
        # in resolution-independent coordinates (a future backend
        # normalizes its own pixel space the same way). get_window_size
        # matches the callback's coordinate space (content area in screen
        # coordinates — the framebuffer size would differ under HiDPI
        # scaling).
        width, height = glfw.get_window_size(self._window)
        if width == 0 or height == 0:
            return  # minimized / no content area: drop the event
        self._input.record_mouse_position(x / width, y / height)
