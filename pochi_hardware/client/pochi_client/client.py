"""Python face of the main_1 STM32 link.

The C++ module ``_main1_link`` owns the SPI bus and the 100 Hz exchange thread;
this class adds what the rest of the host needs around it: the persistent
joint-zero calibration, typed state, command traces and the telemetry log.
"""
from __future__ import annotations

import dataclasses
import math
import threading
import time
from collections.abc import Iterable, Sequence

from .calibration import load_calibration, save_calibration, validate_offsets
from .models import ClientStats
from .state import RobotState, from_wire

MOTOR_COUNT = 12
ALL_MOTORS = (1 << MOTOR_COUNT) - 1
TRACE_KEYS = ("created_ns", "received_ns", "spi_sent_ns", "echo_ns")


@dataclasses.dataclass(frozen=True, slots=True)
class JointTarget:
    """One MIT command; position is a joint angle after calibration."""
    position_rad: float = 0.0
    velocity_rad_s: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    torque_nm: float = 0.0

    def row(self) -> tuple[float, float, float, float, float]:
        return (self.position_rad, self.velocity_rad_s, self.kp, self.kd, self.torque_nm)


def open_link(device: str = "/dev/spidev0.0", *, speed_hz: int = 8_000_000,
              period_s: float = 0.01, rt_priority: int = 90):
    from . import _main1_link
    return _main1_link.SpiLink(device=device, speed_hz=speed_hz, period_s=period_s,
                               rt_priority=rt_priority)


class PochiClient:
    """Commands and state of the twelve joints, in CAN-ID order.

    Starting the client never enables torque: the link sends an all-zero enable
    mask until ``command`` is called with motor IDs to enable.
    """

    def __init__(self, link=None, *, device: str = "/dev/spidev0.0",
                 speed_hz: int = 8_000_000, rt_priority: int = 90,
                 state_timeout: float = 0.25, calibration_path=None) -> None:
        self._link = link
        self._link_options = dict(device=device, speed_hz=speed_hz, rt_priority=rt_priority)
        self.state_timeout = state_timeout
        self.calibration_path = calibration_path
        self._zero_offsets, self.calibration_saved_at = load_calibration(calibration_path)
        self._lock = threading.Lock()
        self._targets = [JointTarget()] * MOTOR_COUNT
        self._enable_mask = 0
        self._emergency_stop = False
        self._traces: dict[int, dict[str, int]] = {}
        self._completed_traces: list[dict[str, int]] = []
        self._state: RobotState | None = None
        self._state_key = None
        self._running = threading.Event()
        self._pump: threading.Thread | None = None
        self.telemetry_recorder = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "PochiClient":
        if self._running.is_set():
            return self
        if self._link is None:
            self._link = open_link(**self._link_options)
        self._link.set_offsets(list(self._zero_offsets))
        self._push()
        self._link.start()
        self._running.set()
        self._pump = threading.Thread(target=self._pump_loop, name="pochi-link-pump", daemon=True)
        self._pump.start()
        return self

    def close(self) -> None:
        if not self._running.is_set():
            return
        self.disable_all()
        self._running.clear()
        if self._pump is not None:
            self._pump.join(timeout=1.0)
            self._pump = None
        self._link.stop()

    def __enter__(self) -> "PochiClient":
        return self.start()

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def _pump_loop(self) -> None:
        # Raw frames go to the telemetry log and command echoes to the traces,
        # away from the SPI thread.
        while self._running.is_set():
            self._drain()
            time.sleep(0.02)
        self._drain()

    def _drain(self) -> None:
        recorder = self.telemetry_recorder
        for wall_ns, received_ns, frame in self._link.take_frames():
            if recorder is not None:
                recorder.record(frame, received_ns=received_ns, wall_ns=wall_ns)
        self._collect_echoes()

    def _collect_echoes(self) -> None:
        echoes = self._link.take_echoes()
        if not echoes:
            return
        with self._lock:
            for revision, sent_ns, echo_ns in echoes:
                trace = self._traces.get(revision)
                if trace is not None and not trace["echo_ns"]:
                    trace["spi_sent_ns"], trace["echo_ns"] = sent_ns, echo_ns
                    self._completed_traces.append(dict(trace))
            self._completed_traces = self._completed_traces[-256:]

    # ---------------------------------------------------------------- state
    def latest_state(self) -> RobotState | None:
        wire = self._link.latest() if self._link is not None else None
        if wire is None:
            return None
        key = (wire["sequence"], wire.get("received_ns"))
        with self._lock:
            if key != self._state_key:
                self._state, self._state_key = from_wire(wire), key
            return self._state

    def wait_for_state(self, timeout: float = 1.0) -> RobotState | None:
        deadline = time.monotonic() + timeout
        initial = self.latest_state()
        while time.monotonic() < deadline:
            state = self.latest_state()
            if state is not None and state is not initial:
                return state
            time.sleep(0.002)
        return self.latest_state()

    def stats(self) -> ClientStats:
        s = self._link.stats() if self._link is not None else {}
        return ClientStats(
            cycles=s.get("cycles", 0), received_packets=s.get("valid_states", 0),
            invalid_packets=s.get("invalid_states", 0) + s.get("transfer_errors", 0),
            dropped_packets=s.get("dropped_states", 0), late_cycles=s.get("late_cycles", 0),
            state_hz=s.get("state_hz", 0.0), rtt_ms=s.get("rtt_ms", 0.0),
            max_late_ms=s.get("max_late_ms", 0.0),
            last_state_monotonic=s.get("last_state_ns", 0) / 1e9,
            realtime=s.get("realtime", False), last_error=s.get("last_error", ""))

    def state_age(self) -> float:
        last = self._link.stats().get("last_state_ns", 0) if self._link is not None else 0
        return math.inf if not last else max(0.0, time.monotonic() - last / 1e9)

    @property
    def connected(self) -> bool:
        return self.state_age() <= self.state_timeout

    # ------------------------------------------------------------- commands
    def _push(self) -> int:
        return self._link.set_command([t.row() for t in self._targets], self._enable_mask)

    def command(self, targets: Sequence[JointTarget], enable_ids: Iterable[int] = (), *,
                trace: dict[str, int] | None = None) -> int:
        """Replace all twelve targets and the set of motors to drive.

        ``trace`` (sequence, created_ns, received_ns) makes the command show up
        in ``take_control_echoes`` once the STM has accepted it.
        """
        targets = list(targets)
        if len(targets) != MOTOR_COUNT:
            raise ValueError("exactly twelve targets required")
        if not all(math.isfinite(value) for target in targets for value in target.row()):
            raise ValueError("targets must be finite")
        mask = 0
        for motor_id in enable_ids:
            if isinstance(motor_id, bool) or not isinstance(motor_id, int) or not 0 <= motor_id < MOTOR_COUNT:
                raise ValueError("motor ID must be in the range 0..11")
            mask |= 1 << motor_id
        with self._lock:
            self._targets = targets
            self._enable_mask = 0 if self._emergency_stop else mask
            revision = self._push()
            if trace is not None:
                self._remember(revision, trace)
            return revision

    def trace_current_commands(self, sequence: int, created_ns: int, received_ns: int) -> int:
        """Latency probe: resend the current command and time its acknowledgement."""
        with self._lock:
            if self._enable_mask:
                raise ValueError("latency probe requires every motor disabled")
            revision = self._push()
            self._remember(revision, dict(sequence=sequence, created_ns=created_ns,
                                          received_ns=received_ns))
            return revision

    def _remember(self, revision: int, trace: dict[str, int]) -> None:
        self._traces[revision] = dict(sequence=trace.get("sequence", 0),
                                      created_ns=trace.get("created_ns", 0),
                                      received_ns=trace.get("received_ns", 0),
                                      spi_sent_ns=0, echo_ns=0)
        while len(self._traces) > 256:
            self._traces.pop(next(iter(self._traces)))

    def control_trace(self, revision) -> dict[str, int]:
        self._collect_echoes()
        with self._lock:
            return dict(self._traces.get(revision, {}))

    def take_control_echoes(self) -> list[dict[str, int]]:
        self._collect_echoes()
        with self._lock:
            completed, self._completed_traces = self._completed_traces, []
            return completed

    @property
    def enable_mask(self) -> int:
        with self._lock:
            return self._enable_mask

    def disable_all(self) -> None:
        """Explicit torque-off. Also ends a hold, which nothing else does."""
        with self._lock:
            self._enable_mask = 0
            if self._link is not None:
                self._push()
                self._link.release()

    def hold(self) -> None:
        """Freeze the armed motors on their current targets; torque stays on.

        The STM does the same by itself on any error (motor fault, CAN bus off,
        50 ms without commands). Only ``disable_all`` or ``emergency_stop`` ends it.
        """
        with self._lock:
            if self._link is not None and self._enable_mask:
                self._link.request_hold()

    def emergency_stop(self) -> None:
        """Latch the firmware STOP flag; nothing can be enabled until cleared."""
        with self._lock:
            self._emergency_stop = True
            self._enable_mask = 0
            self._link.set_stop(True)
            self._push()

    def clear_emergency_stop(self) -> None:
        with self._lock:
            self._emergency_stop = False
            self._link.set_stop(False)

    def set_control_deadline(self, deadline_ns) -> None:
        # Enforced by the SPI thread even if the Python side stalls.
        self._link.set_deadline(0 if deadline_ns is None else int(deadline_ns))

    @property
    def control_timeout_latched(self) -> bool:
        return bool(self._link.timeout_latched)

    def reset_control_timeout(self) -> None:
        # Only the server's explicit torque-ON path may reset this latch.
        self._link.reset_timeout()

    # ---------------------------------------------------------- calibration
    @property
    def zero_offsets(self):
        return self._zero_offsets

    def save_joint_zero(self, offsets, *, measured_samples):
        offsets = validate_offsets(offsets)
        with self._lock:
            if self._enable_mask:
                raise ValueError("turn torque off before saving calibration")
        state = self.latest_state()
        if (state is None or not self.connected or len(state.motors) != MOTOR_COUNT
                or state.torque_active or state.selected_mask
                or any(not m.connected or m.fault or m.selected or m.enabled or m.age_ms > 250
                       for m in state.motors)):
            raise ValueError("wait for firmware to confirm torque OFF")
        with self._lock:
            stamp = save_calibration(self.calibration_path, offsets,
                                     measured_samples=measured_samples)
            self._link.set_offsets(list(offsets))
            self._zero_offsets = offsets
            self.calibration_saved_at = stamp
        return stamp
