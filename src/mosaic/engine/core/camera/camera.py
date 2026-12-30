"""
Fly camera: orientation, movement, and the view/projection matrices.

The camera owns the two matrices every 3D pass needs — the view matrix
(lookAt, from position + orientation) and the projection matrix (from
FOV/near/far plus the aspect ratio the renderer supplies, since that's a
swapchain property the camera shouldn't know about) — and the basis
vectors (forward/right/up) derived from its orientation. Consumers query
the matrices or the basis; nothing else about the camera leaks out.

Orientation is yaw + pitch only — no roll, by construction: roll would
come from tilting the up vector, and the up vector is never stored or
nudged, it is always derived from the world up and the view direction.

World up is +Z to match the scene's asset convention (the models and the
original hardcoded lookAt are Z-up). Yaw rotates around the world up,
pitch around the camera's right axis; yaw = 0 faces +X, and pitch is
clamped to ±89° so forward can never become parallel to the world up
(where the basis derivation degenerates and the view would flip).

Update is pulled, not pushed: the engine calls update(input, dt) once
per frame after Input.update(). Mouse deltas are net window-fraction
displacements since the last call — already integrated over time — so
they are applied directly; scaling them by dt would make total rotation
frame-rate dependent. The dt timer scales the held-key movement instead,
which is what actually needs it (held keys must cover the same distance
per second at any frame rate). The cursor is optional input: update()
takes a mouse_look flag the engine sets from the cursor-grab state —
with the cursor released, motion steers nothing and only keys move the
camera.
"""

from __future__ import annotations

import math

from pyglm import glm

from mosaic.engine.platform.input.input import Input, Key, Keyboard, Mouse

# world up: +Z matches the scene assets' convention (Z-up models)
WORLD_UP = glm.vec3(0.0, 0.0, 1.0)

# pitch hard limit: at ±90° forward would be parallel to the world up and
# the right/up basis derivation degenerates (zero-length cross product)
_MAX_PITCH_DEGREES = 89.0


class Camera:
    """
    Fly camera: yaw/pitch orientation (no roll), WASD + Space/Ctrl movement.

    Produces the view/projection matrices for the renderer; the basis
    vectors (forward/right/up) are derived from the orientation.
    """

    position: glm.vec3
    _yaw: float
    _pitch: float
    mouse_sensitivity: float
    move_speed: float
    fov_degrees: float
    near: float
    far: float

    def __init__(self, position: glm.vec3) -> None:
        self.position = position
        self._yaw = 0.0
        self._pitch = 0.0
        # tuning — instance attributes so each camera can be adjusted
        # independently; the defaults below match the pipeline's original
        # hardcoded projection (45° FOV, 0.1-10)
        self.mouse_sensitivity = 90.0  # degrees per full window-width swipe
        self.move_speed = 3.0  # world units per second while walking
        self.fov_degrees = 45.0
        self.near = 0.1
        self.far = 1000.0

    @property
    def yaw(self) -> float:
        """Heading in degrees around the world up (+Z), CCW positive,
        0 = facing +X."""
        return self._yaw

    @yaw.setter
    def yaw(self, value: float) -> None:
        # wrap into [0, 360) so long sessions don't grow the float
        # without bound (sin/cos are periodic, so the wrap is invisible)
        self._yaw = value % 360.0

    @property
    def pitch(self) -> float:
        """Elevation in degrees from the XY plane (negative = looking
        down), clamped to ±89 on assignment — see _MAX_PITCH_DEGREES."""
        return self._pitch

    @pitch.setter
    def pitch(self, value: float) -> None:
        self._pitch = max(-_MAX_PITCH_DEGREES, min(_MAX_PITCH_DEGREES, value))

    def look_at(self, target: glm.vec3) -> None:
        """
        Aim the camera at a world-space point.

        Sets yaw/pitch only; position is unchanged.
        """
        direction = glm.normalize(target - self.position)
        # Z-up: pitch is the elevation from the XY plane (sin(pitch) is
        # the direction's Z); the clamp guards asin's domain against
        # float wobble at the poles
        self.pitch = math.degrees(math.asin(max(-1.0, min(1.0, direction.z))))
        # yaw: angle in the XY plane from +X, CCW positive
        self.yaw = math.degrees(math.atan2(direction.y, direction.x))

    def update(self, user_input: Input, dt: float, mouse_look: bool = True) -> None:
        """
        Advance the camera one frame from the current input state.

        The engine calls this once per frame, after Input.update(). dt is
        the seconds elapsed since the previous call (the engine's frame
        timer, monotonic); it scales the held-key movement so walking
        speed is frame-rate independent. Mouse deltas are already
        integrated displacements and are applied as-is — see the module
        docstring for why dt must *not* scale them.

        mouse_look gates the cursor: when False (the cursor is released),
        the camera ignores mouse motion entirely and only keys move it.
        The engine decides — whether raw cursor motion means "look" is
        policy, and the camera stays free of window/cursor-mode knowledge.
        """
        if mouse_look:
            self._apply_mouse_look(user_input.mouse)
        self._apply_key_movement(user_input.keyboard, dt)

    @property
    def forward(self) -> glm.vec3:
        """Unit view direction, derived from yaw/pitch (never stored, so
        it can never drift out of sync)."""
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        return glm.vec3(
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        )

    @property
    def right(self) -> glm.vec3:
        """Unit right vector: forward cross world up, normalized.
        Degenerate only when forward is parallel to world up — prevented
        by the pitch clamp."""
        return glm.normalize(glm.cross(self.forward, WORLD_UP))

    @property
    def horizontal_forward(self) -> glm.vec3:
        """Unit forward direction projected onto the world ground plane
        (XY, Z-up): the view direction with pitch flattened out, so W/S
        keep moving horizontally no matter which way the camera looks.
        Already unit length (cos² + sin² = 1); well-defined because the
        pitch clamp keeps forward off the vertical."""
        yaw = math.radians(self._yaw)
        return glm.vec3(math.cos(yaw), math.sin(yaw), 0.0)

    @property
    def up(self) -> glm.vec3:
        """Unit up vector: right cross forward. This is the camera's up —
        always perpendicular to the view direction, which is exactly why
        the view can never roll: there is no stored up to drift."""
        return glm.cross(self.right, self.forward)

    @property
    def view_matrix(self) -> glm.mat4:
        """View matrix (lookAt): eye at position, looking along forward,
        with the derived up vector as the roll reference."""
        return glm.lookAt(self.position, self.position + self.forward, self.up)

    def projection_matrix(self, aspect: float) -> glm.mat4:
        """
        Perspective projection (right-handed, zero-to-one depth).

        The renderer supplies the aspect ratio: it's a swapchain property
        that changes on resize, and the camera shouldn't track window
        state.
        """
        return glm.perspectiveRH_ZO(glm.radians(self.fov_degrees), aspect, self.near, self.far)

    def _apply_mouse_look(self, mouse: Mouse) -> None:
        # dx/dy are net window-fraction displacements since the last
        # update — already integrated over time, so they are applied
        # directly (multiplying by dt would make total rotation depend on
        # the frame rate). Signs, Z-up: dragging right (dx > 0) turns
        # right — the right vector is forward cross up = (0, -1, 0) at
        # yaw 0, so turning right decreases yaw; dragging down (dy > 0,
        # y grows downward in window space) looks down — pitch decreases.
        self.yaw -= mouse.dx * self.mouse_sensitivity
        self.pitch -= mouse.dy * self.mouse_sensitivity

    def _apply_key_movement(self, keyboard: Keyboard, dt: float) -> None:
        direction = glm.vec3(0.0)
        if keyboard.is_down(Key.W):
            direction += self.horizontal_forward
        if keyboard.is_down(Key.S):
            direction -= self.horizontal_forward
        if keyboard.is_down(Key.D):
            direction += self.right
        if keyboard.is_down(Key.A):
            direction -= self.right
        # vertical: Space/Ctrl (and Q/E) along the *world* up axis, not the
        # camera's tilted up vector — "up" stays up even when looking
        # steeply up or down (standard FPS convention, pairs with the
        # pitch-flattened W/S)
        if keyboard.is_down(Key.SPACE) or keyboard.is_down(Key.E):
            direction += WORLD_UP
        if keyboard.is_down(Key.CONTROL) or keyboard.is_down(Key.Q):
            direction -= WORLD_UP

        # normalize so diagonals aren't faster than straight moves; the
        # dt scale makes held-key movement frame-rate independent
        if glm.length(direction) > 0.0:
            self.position += glm.normalize(direction) * (self.move_speed * dt)
