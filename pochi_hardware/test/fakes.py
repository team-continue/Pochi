"""Shared test rig: the real PochiClient and web service on a scripted link."""
from __future__ import annotations

import time
import zlib
from pathlib import Path

from pochi_client import PochiClient
from pochi_client.sim_link import ALL, SimLink
from pochi_hardware.web.server import WebControlService

__all__ = ["ALL", "ScriptedLink", "golden_frame", "patched_frame", "rig"]

GOLDEN_PATH = Path(__file__).parent / "data/main1_v5_state.bin"
MOTOR_ROWS, MOTOR_ROW_BYTES, CRC_OFFSET = 16, 44, 804


def golden_frame() -> bytes:
    """One state frame captured from the robot at rest (torque off)."""
    return GOLDEN_PATH.read_bytes()


def patched_frame(frame: bytes, *, sequence=None, fault=None) -> bytes:
    """Copy of a state frame with a new sequence / motor fault word and a valid CRC.

    ``fault`` is (motor_id, Type 21 fault word).
    """
    data = bytearray(frame)
    if sequence is not None:
        data[4:6] = sequence.to_bytes(2, "little")
    if fault is not None:
        motor_id, word = fault
        offset = MOTOR_ROWS + motor_id * MOTOR_ROW_BYTES + 16
        data[offset:offset + 4] = word.to_bytes(4, "little")
    data[CRC_OFFSET:] = zlib.crc32(bytes(data[:CRC_OFFSET])).to_bytes(4, "little")
    return bytes(data)


class ScriptedLink(SimLink):
    """SimLink whose reported state is set by the test instead of simulated.

    Commands are stored exactly as the client sent them (``targets``,
    ``want_enable``, ``stop_flag``, ``deadline_ns``); ``show`` and ``patch``
    decide what the robot reports. ``step`` still runs the simulation.
    """

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.stale = False
        self.show()

    def stats(self):
        stats = super().stats()
        if not self.stale and self._wire is not None:
            stats["last_state_ns"] = time.monotonic_ns()
        return stats

    def show(self, positions=None, *, active=False, seq=None, rearm=None, **motion):
        """Report these raw joint angles; ``motion`` sets velocity/torque/iq of every motor."""
        with self._lock:
            if positions is not None:
                self.positions = [float(value) for value in positions]
            self.enabled = self.selected = ALL if active else 0
            self.require_zero = (not active) if rearm is None else rearm
            self.sequence = self.sequence + 1 if seq is None else seq
            now_ns = time.monotonic_ns()
            wire = self._state(now_ns)
            for motor in wire["motors"]:
                motor.update(motion)
            self._wire, self.last_state_ns = wire, now_ns
            self.valid_states += 1

    def patch(self, motor_id=None, **fields):
        """Change fields of one reported motor (or of the frame itself)."""
        with self._lock:
            (self._wire if motor_id is None else self._wire["motors"][motor_id]).update(fields)
            self._wire["received_ns"] += 1


def rig(*, calibration_path=None, positions=None, kp=14.0, kd=0.05, passive=False, **link_options):
    """(link, client, service) with twelve live motors at ``positions`` and torque off."""
    link = ScriptedLink(**link_options)
    client = PochiClient(link, calibration_path=calibration_path)
    link.set_offsets(list(client.zero_offsets))
    motion = {} if passive else dict(velocity=0.1, torque=0.2, iq=0.4)
    link.show([i * 0.01 for i in range(12)] if positions is None else positions, **motion)
    return link, client, WebControlService(client, kp=kp, kd=kd)
