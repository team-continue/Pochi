"""Velocity commands from a gamepad, via the Linux joystick API (``/dev/input/js*``).

No third-party dependency: the joystick API is an 8-byte event stream, and the
axis/button maps the kernel exposes (JSIOCGAXMAP/JSIOCGBTNMAP) let us find the
sticks by their ``ABS_*``/``BTN_*`` codes rather than by index, so the same
code works for the Logitech F710 in either its X (XInput) or D (DirectInput)
switch position.

Mapping (``run_walk_hardware.py``'s ``walk`` loop):

    [START] press    toggle damping (kp=0, kd=damping-kd)
    [A]/[B]/[X]     stand / crouch / down (belly on floor)
    [Y] press        auto squat on/off
    [RB] press       stand up, then return to walking (release LB once)
    [LB] held        deadman -- the command is zero unless it is held
    left stick       up/down = forward speed, left/right = sideways speed
    right stick      left/right = turn rate
    D-pad up/down    speed limit +/- 10 % of the trained range (10 % to 100 %)
"""

from __future__ import annotations

import array
from collections import deque
import fcntl
import os
import struct

import numpy as np

_EVENT = struct.Struct("<IhBB")  # time (ms), value, type, number
_JS_EVENT_BUTTON = 0x01
_JS_EVENT_AXIS = 0x02
_JS_EVENT_INIT = 0x80

# linux/input-event-codes.h
_ABS_X, _ABS_Y, _ABS_Z, _ABS_RX, _ABS_HAT0Y = 0x00, 0x01, 0x02, 0x03, 0x11
_BTN_TL = 0x136
_BTN_START = 0x13B
POSE_BUTTON_CODES = {"A": 0x130, "B": 0x131, "X": 0x133, "Y": 0x134,
                     "RB": 0x137, "BACK": 0x13A}
DEFAULT_POSE_BUTTONS = {"A": "stand", "B": "crouch", "X": "down",
                        "Y": "auto-squat", "RB": "walk"}
POSE_ACTIONS = {"stand", "crouch", "down", "auto-squat", "walk", "none"}


def pose_button_mapping(overrides=()):
    mapping = DEFAULT_POSE_BUTTONS.copy()
    for item in overrides:
        button, sep, action = item.partition("=")
        button, action = button.upper(), action.lower()
        if not sep or button not in POSE_BUTTON_CODES or action not in POSE_ACTIONS:
            raise ValueError("--pose-button expects A/B/X/Y/RB/BACK="
                             "stand/crouch/down/auto-squat/walk/none; START and LB are reserved")
        mapping[button] = action
    return mapping

_AXIS_MAX = 32767.0
STICK_DEADZONE = 0.1
SPEED_LIMIT_STEP = 0.1
SPEED_LIMIT_MIN = 0.1


def _ioc_read(nr: int, size: int) -> int:
    return (2 << 30) | (size << 16) | (ord("j") << 8) | nr


class Gamepad:
    """Non-blocking reader for one joystick device. Call :meth:`poll` from an
    event-loop reader (``loop.add_reader(gamepad.fileno(), gamepad.poll)``) and
    :meth:`command` once per control tick."""

    def __init__(self, path: str, *, speed_limit: float = 0.5, pose_buttons=None) -> None:
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        name = array.array("B", [0] * 128)
        fcntl.ioctl(self.fd, _ioc_read(0x13, len(name)), name)
        self.name = name.tobytes().split(b"\0", 1)[0].decode(errors="replace")
        count = array.array("B", [0])
        fcntl.ioctl(self.fd, _ioc_read(0x11, 1), count)
        axmap = array.array("B", [0] * 64)
        fcntl.ioctl(self.fd, _ioc_read(0x32, len(axmap)), axmap)
        self._axis_code = list(axmap[: count[0]])
        fcntl.ioctl(self.fd, _ioc_read(0x12, 1), count)
        btnmap = array.array("H", [0] * 512)
        fcntl.ioctl(self.fd, _ioc_read(0x34, len(btnmap) * 2), btnmap)
        self._button_code = list(btnmap[: count[0]])
        # XInput puts the right stick on ABS_RX; DirectInput on ABS_Z.
        self._turn_code = _ABS_RX if _ABS_RX in self._axis_code else _ABS_Z

        self.axes: dict[int, float] = {}
        self.buttons: dict[int, bool] = {}
        self.speed_limit = min(max(speed_limit, SPEED_LIMIT_MIN), 1.0)
        self.connected = True
        self._hat_y = 0
        self._deadman_released = False
        self._damping_toggle_pending = False
        self.pose_buttons = dict(DEFAULT_POSE_BUTTONS if pose_buttons is None else pose_buttons)
        self._pose_actions = deque(maxlen=16)
        required = {_ABS_X, _ABS_Y, self._turn_code}
        if not required.issubset(self._axis_code) or _BTN_TL not in self._button_code:
            self.close()
            raise OSError("Gamepad must provide both left-stick axes, right-stick X and LB")

    def fileno(self) -> int:
        return self.fd

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        self.connected = False
        self._damping_toggle_pending = False
        self.axes.clear()
        self.buttons.clear()
        if hasattr(self, "_pose_actions"):
            self._pose_actions.clear()

    def poll(self) -> list[str]:
        """Drain pending events. Returns human-readable notices (speed-limit
        changes, disconnect) for the caller to print."""
        notices: list[str] = []
        while True:
            try:
                data = os.read(self.fd, _EVENT.size * 32)
            except BlockingIOError:
                break
            except OSError:
                data = b""
            if not data:
                # Unplugged / receiver lost: drop everything to a stop.
                if self.connected:
                    self.connected = False
                    self._damping_toggle_pending = False
                    self.axes.clear()
                    self.buttons.clear()
                    if hasattr(self, "_pose_actions"):
                        self._pose_actions.clear()
                    notices.append("gamepad disconnected -- command forced to 0")
                break
            for offset in range(0, len(data) - _EVENT.size + 1, _EVENT.size):
                _, value, kind, number = _EVENT.unpack_from(data, offset)
                initial = bool(kind & _JS_EVENT_INIT)
                kind &= ~_JS_EVENT_INIT
                if kind == _JS_EVENT_AXIS and number < len(self._axis_code):
                    code = self._axis_code[number]
                    self.axes[code] = min(max(value / _AXIS_MAX, -1.0), 1.0)
                    if code == _ABS_HAT0Y and not initial:
                        notices += self._on_hat_y(value)
                elif kind == _JS_EVENT_BUTTON and number < len(self._button_code):
                    code = self._button_code[number]
                    was_pressed = self.buttons.get(code, False)
                    self.buttons[code] = bool(value)
                    if code == _BTN_START and value and not was_pressed and not initial:
                        self._damping_toggle_pending = True
                    if value and not was_pressed and not initial and hasattr(self, "_pose_actions"):
                        for button, action in self.pose_buttons.items():
                            if POSE_BUTTON_CODES[button] == code and action != "none":
                                self._pose_actions.append(action)
                    if code == _BTN_TL and not value:
                        self._deadman_released = True
        return notices

    def _on_hat_y(self, value: int) -> list[str]:
        direction = (value > 0) - (value < 0)
        pressed = direction != 0 and direction != self._hat_y
        self._hat_y = direction
        if not pressed:
            return []
        # Hat Y is negative for "up".
        step = -direction * SPEED_LIMIT_STEP
        self.speed_limit = round(
            min(max(self.speed_limit + step, SPEED_LIMIT_MIN), 1.0), 2
        )
        return [f"speed limit {self.speed_limit * 100:.0f} %"]

    def consume_damping_toggle(self) -> bool:
        """One START press, including a tap released between control ticks.

        Startup events and held/repeated button events never toggle a mode.
        Multiple presses queued before a tick coalesce into one transition.
        """
        pending = self._damping_toggle_pending
        self._damping_toggle_pending = False
        return pending

    def consume_pose_actions(self) -> list[str]:
        """Ordered press edges; initial/held events cannot start a manoeuvre."""
        pending = list(self._pose_actions)
        self._pose_actions.clear()
        return pending

    def require_deadman_release(self) -> None:
        """Do not resume a held LB command after leaving damping."""
        self._deadman_released = not self.buttons.get(_BTN_TL, False)

    @property
    def deadman(self) -> bool:
        return self.connected and self._deadman_released and self.buttons.get(_BTN_TL, False)

    def command(self, ranges: dict[str, tuple[float, float]]) -> np.ndarray:
        """(vx, vy, wz): each stick deflection scaled onto the trained range on
        that side, times the speed limit. Zero unless the deadman is held."""
        if not self.deadman:
            return np.zeros(3)
        # Stick up / left are negative on the joystick API; up = forward,
        # left = +y and counter-clockwise (+wz) in the body frame.
        sticks = {
            "vx": -self._stick(_ABS_Y),
            "vy": -self._stick(_ABS_X),
            "wz": -self._stick(self._turn_code),
        }
        command = np.zeros(3)
        for index, axis in enumerate(("vx", "vy", "wz")):
            low, high = ranges[axis]
            deflection = sticks[axis]
            reach = high if deflection >= 0 else -low
            command[index] = deflection * max(reach, 0.0) * self.speed_limit
        return command + 0.0  # no -0.000 in the status line

    def _stick(self, code: int) -> float:
        value = min(max(self.axes.get(code, 0.0), -1.0), 1.0)
        if abs(value) < STICK_DEADZONE:
            return 0.0
        # Rescale so the output starts from 0 at the deadzone edge.
        return float(np.sign(value)) * (abs(value) - STICK_DEADZONE) / (
            1.0 - STICK_DEADZONE
        )
