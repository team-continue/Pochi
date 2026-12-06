"""Browser velocity input over a launcher-owned, inherited pipe. No motor I/O."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

# Keep equal to JOYSTICK_TIMEOUT_S in pochi_hardware/web/launcher.py.
TIMEOUT_S = 0.6


class WebJoystick:
    def __init__(self, fd: int):
        self.fd = fd
        os.set_blocking(fd, False)
        self.buffer = b""
        self.claimed = False
        self.enabled = False
        self.blocked = True
        self.axes = np.zeros(3)
        self.speed = 0.2
        self.received_at = 0.0
        self.changed = False

    @classmethod
    def from_environment(cls):
        value = os.environ.get("POCHI_WEB_JOYSTICK_FD")
        return cls(int(value)) if value is not None else None

    def disarm(self):
        self.enabled = False
        self.blocked = True
        self.axes[:] = 0

    def poll(self):
        self.changed = False
        if self.fd < 0:
            return
        while True:
            try:
                data = os.read(self.fd, 4096)
            except BlockingIOError:
                break
            if not data:
                self.disarm()
                os.close(self.fd)
                self.fd = -1
                # Keep ownership after EOF: no latent keyboard/pad command may resume.
                break
            self.buffer += data
        if len(self.buffer) > 65536:
            self.buffer = b""
            self.disarm()
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            try:
                frame = json.loads(line)
                timestamp = float(frame["at"])
                if not math.isfinite(timestamp) or not 0 <= time.monotonic() - timestamp < TIMEOUT_S:
                    self.disarm()
                    continue
                claimed = frame["claimed"]
                enabled = frame["enabled"]
                axes = np.asarray(frame["axes"], dtype=float)
                speed = float(frame["speed"])
                if (type(claimed) is not bool or type(enabled) is not bool or
                    axes.shape != (3,) or not np.isfinite(axes).all() or
                    np.any(np.abs(axes) > 1) or not math.isfinite(speed) or not 0.1 <= speed <= 1):
                    raise ValueError("invalid joystick frame")
                self.changed |= claimed != self.claimed
                self.claimed = claimed
                self.received_at = timestamp
                if not enabled:
                    self.blocked = False
                self.enabled = claimed and enabled and not self.blocked
                self.axes = axes if self.enabled else np.zeros(3)
                self.speed = speed
            except (ValueError, TypeError, KeyError):
                self.disarm()
        if time.monotonic() - self.received_at >= TIMEOUT_S:
            self.disarm()

    def command(self, ranges):
        if time.monotonic() - self.received_at >= TIMEOUT_S:
            self.disarm()
        if not self.enabled:
            return np.zeros(3)
        return np.array([value * max(high if value >= 0 else -low, 0) * self.speed
                         for value, (low, high) in zip(self.axes, (ranges[k] for k in ("vx", "vy", "wz")))])

    def close(self):
        self.disarm()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
