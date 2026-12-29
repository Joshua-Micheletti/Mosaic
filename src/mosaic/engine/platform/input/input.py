"""Backend-agnostic input state: keyboard, mouse (and later more devices)."""

from __future__ import annotations

from enum import Enum, auto


class Key(Enum):
    """Logical key identifiers, backend-agnostic."""

    W = auto()
    A = auto()
    S = auto()
    D = auto()
    Q = auto()
    E = auto()
    ARROW_LEFT = auto()
    ARROW_RIGHT = auto()
    ARROW_UP = auto()
    ARROW_DOWN = auto()
    SHIFT = auto()
    CONTROL = auto()
    ALT = auto()
    SPACE = auto()
    ESCAPE = auto()


class MouseButton(Enum):
    """Logical mouse button identifiers."""

    LEFT = auto()
    RIGHT = auto()
    MIDDLE = auto()


class Keyboard:
    """Backend-agnostic keyboard state: keys currently down + edges."""

    _down: set[Key]
    _pressed: set[Key]
    _released: set[Key]

    def __init__(self) -> None:
        self._down = set()
        self._pressed = set()
        self._released = set()

    def is_down(self, key: Key) -> bool:
        """True if the key is currently held down."""
        return key in self._down

    def was_pressed(self, key: Key) -> bool:
        """True if the key transitioned from up to down this frame."""
        return key in self._pressed

    def was_released(self, key: Key) -> bool:
        """True if the key transitioned from down to up this frame."""
        return key in self._released

    def press(self, key: Key) -> None:
        """Mark the key as down and record the press edge (via Input.update)."""
        self._down.add(key)
        self._pressed.add(key)

    def release(self, key: Key) -> None:
        """Mark the key as up and record the release edge (via Input.update)."""
        self._down.discard(key)
        self._released.add(key)

    def begin_frame(self) -> None:
        """Clear edges for the new frame (called by Input.update)."""
        self._pressed.clear()
        self._released.clear()


class Mouse:
    """
    Backend-agnostic mouse state: buttons, position, per-frame motion.

    Position is normalized to 0..1 across the window (0 = left/top edge,
    1 = right/bottom edge), so the engine works in resolution-independent
    coordinates — backends convert their pixel spaces at the boundary.
    With the cursor grabbed (GLFW's disabled mode, which mouse-look uses),
    GLFW reports unbounded accumulated positions instead, so x/y may
    leave 0..1; the deltas stay correct.
    """

    _down: set[MouseButton]
    _pressed: set[MouseButton]
    _released: set[MouseButton]
    _x: float
    _y: float
    _dx: float
    _dy: float

    def __init__(self) -> None:
        self._down = set()
        self._pressed = set()
        self._released = set()
        self._x = 0.0
        self._y = 0.0
        self._dx = 0.0
        self._dy = 0.0

    def is_down(self, button: MouseButton) -> bool:
        """True if the button is currently held down."""
        return button in self._down

    def was_pressed(self, button: MouseButton) -> bool:
        """True if the button transitioned from up to down this frame."""
        return button in self._pressed

    def was_released(self, button: MouseButton) -> bool:
        """True if the button transitioned from down to up this frame."""
        return button in self._released

    @property
    def x(self) -> float:
        """Cursor X, normalized 0..1 across the window width (0 = left)."""
        return self._x

    @property
    def y(self) -> float:
        """Cursor Y, normalized 0..1 across the window height (0 = top,
        y grows downward)."""
        return self._y

    @property
    def dx(self) -> float:
        """Cursor movement in X since the previous Input.update() call, as
        a fraction of the window width. Positive = rightward. Many cursor
        events can happen between two updates; the delta is last position
        minus previous position, so a fast flick across the window still
        yields its full displacement. (If the window resizes between two
        updates, the delta mixes movement with the new denominator.)"""
        return self._dx

    @property
    def dy(self) -> float:
        """Cursor movement in Y since the previous Input.update() call, as
        a fraction of the window height. Positive = downward."""
        return self._dy

    def press(self, button: MouseButton) -> None:
        """Mark the button as down and record the press edge (via Input.update)."""
        self._down.add(button)
        self._pressed.add(button)

    def release(self, button: MouseButton) -> None:
        """Mark the button as up and record the release edge (via Input.update)."""
        self._down.discard(button)
        self._released.add(button)

    def set_position(self, x: float, y: float) -> None:
        """Update cursor position, normalized 0..1 (via Input.update)."""
        self._x = x
        self._y = y

    def set_motion(self, dx: float, dy: float) -> None:
        """Set this frame's motion delta (computed by Input.update)."""
        self._dx = dx
        self._dy = dy

    def begin_frame(self) -> None:
        """Clear edges for the new frame (called by Input.update)."""
        self._pressed.clear()
        self._released.clear()


class Input:
    """
    Backend-agnostic per-frame input state.

    Holds one subsystem per device: ``keyboard``, ``mouse``, (future:
    ``gamepad``, etc.). Consumers receive an ``Input`` reference and query
    the subsystem they need — they never touch the backend adapter directly.

    The adapter (e.g. ``GLFWInput``) pushes raw events into the internal
    buffers; ``update()`` drains them into the subsystem state sets and
    clears edges for the next frame. Call ``update()`` once per frame, after
    polling platform events but before consumers read state.
    """

    keyboard: Keyboard
    mouse: Mouse
    _pending_keys: list[tuple[Key, bool]]
    _pending_buttons: list[tuple[MouseButton, bool]]
    _pending_position: tuple[float, float] | None

    def __init__(self) -> None:
        self.keyboard = Keyboard()
        self.mouse = Mouse()
        self._pending_keys = []
        self._pending_buttons = []
        self._pending_position = None

    def record_key(self, key: Key, pressed: bool) -> None:
        """Adapter callback: queue a key event (pressed=True for press)."""
        self._pending_keys.append((key, pressed))

    def record_mouse_button(self, button: MouseButton, pressed: bool) -> None:
        """Adapter callback: queue a mouse button event."""
        self._pending_buttons.append((button, pressed))

    def record_mouse_position(self, x: float, y: float) -> None:
        """
        Adapter callback: queue the latest normalized (0..1) cursor position.

        Values are 0..1 across the window's content area; backends convert
        their pixel coordinates at the boundary.
        """
        self._pending_position = (x, y)

    def update(self) -> None:
        """
        Drain event buffers and recompute edges for this frame.

        Called once per frame by the engine loop, after platform event
        polling. Subsystem ``begin_frame()`` clears the previous edges, then
        queued events are applied to the state sets.
        """
        self.keyboard.begin_frame()
        self.mouse.begin_frame()

        for key, pressed in self._pending_keys:
            if pressed:
                self.keyboard.press(key)
            else:
                self.keyboard.release(key)
        self._pending_keys.clear()

        for button, pressed in self._pending_buttons:
            if pressed:
                self.mouse.press(button)
            else:
                self.mouse.release(button)
        self._pending_buttons.clear()

        # commit the latest cursor position and derive this frame's motion
        # delta: last position minus the position at the previous update().
        # No cursor event this frame → zero delta. (Many raw events can
        # collapse into one position between two updates; the delta is the
        # net displacement, which is what mouse-look consumers want.)
        previous_x, previous_y = self.mouse.x, self.mouse.y
        if self._pending_position is not None:
            x, y = self._pending_position
            self.mouse.set_position(x, y)
            self._pending_position = None
        self.mouse.set_motion(self.mouse.x - previous_x, self.mouse.y - previous_y)
