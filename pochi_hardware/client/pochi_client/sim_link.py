"""Stand-in for ``_main1_link.SpiLink`` without a robot.

It follows the same arming rules as the firmware and the C++ link (a zero
command before arming, STOP and deadline latches) and moves each enabled joint
straight to its target. Used by the tests and by ``web.server --sim``; it is a
bench stand-in, not a dynamics simulator.
"""
from __future__ import annotations

import math
import threading
import time

MOTORS = 12
ALL = (1 << MOTORS) - 1
POWER_PARAM_INDICES = (0x6001, 0x6002, 0x6004, 0x6005, 0x6006, 0x6007, 0x8001, 0x8003, 0x8004)


class SimLink:
    def __init__(self, *, allow_mit: bool = True, period_s: float = 0.01) -> None:
        self.allow_mit = allow_mit
        self.period_s = period_s
        self.positions = [0.0] * MOTORS       # firmware joint angles, before host offsets
        self.connected = [True] * MOTORS
        self.faults = [0] * MOTORS
        self.bus_off = [False, False, False]
        self.power_present = True
        self.offsets_ = [0.0] * MOTORS
        self.targets = [(0.0, 0.0, 0.0, 0.0, 0.0)] * MOTORS
        self.held_targets = list(self.targets)   # what the armed motors follow
        self.want_enable = 0
        self.stop_flag = False
        self.deadline_ns = 0
        self.timeout_latched_ = False
        self.selected = self.enabled = 0
        self.require_zero = True
        self.hold = False                     # firmware latch
        self.want_hold = self.want_release = False
        self.sequence = 0
        self.revision = 0
        self.sent_revision = 0
        self.echoes: list[tuple[int, int, int]] = []
        self.frames: list[tuple[int, int, bytes]] = []
        self.last_state_ns = 0
        self.valid_states = 0
        self._wire = None
        self._lock = threading.RLock()
        self._thread = None
        self._running = threading.Event()

    # ---- SpiLink interface
    def start(self):
        if self._running.is_set():
            return
        self._running.set()
        self._thread = threading.Thread(target=self._run, name="pochi-sim-link", daemon=True)
        self._thread.start()

    def stop(self):
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self):
        while self._running.is_set():
            self.step()
            time.sleep(self.period_s)

    def set_command(self, targets, enable):
        with self._lock:
            targets = [tuple(float(v) for v in row) for row in targets]
            if len(targets) != MOTORS or any(len(row) != 5 for row in targets):
                raise ValueError("expected 12 targets")
            self.targets = targets
            enable &= ALL
            if not enable:
                if self.want_enable:
                    self.want_release = True
                self.want_hold = False
            elif self.want_hold:
                enable = self.want_enable
            elif self.timeout_latched_:
                enable = 0
            else:
                self.want_release = False
            self.want_enable = enable
            self.revision += 1
            return self.revision

    def request_hold(self):
        with self._lock:
            if self.want_enable and not self.want_hold:
                self.want_hold = True
                self.revision += 1

    def release(self):
        with self._lock:
            self.want_enable = 0
            self.want_hold = False
            self.want_release = True
            self.revision += 1

    def set_stop(self, stop):
        with self._lock:
            self.stop_flag = bool(stop)
            if stop:
                self.want_enable = 0
                self.want_hold = False
                self.revision += 1

    def set_deadline(self, deadline_ns):
        with self._lock:
            self.deadline_ns = int(deadline_ns)

    @property
    def timeout_latched(self):
        return self.timeout_latched_

    def reset_timeout(self):
        with self._lock:
            self.timeout_latched_ = False

    def set_offsets(self, offsets):
        with self._lock:
            if self.want_enable:
                raise ValueError("turn torque off before changing joint offsets")
            self.offsets_ = [float(v) for v in offsets]

    @property
    def offsets(self):
        return tuple(self.offsets_)

    def set_leds(self, _first, _second):
        pass

    @property
    def requested_enable(self):
        return self.want_enable

    def latest(self):
        with self._lock:
            return None if self._wire is None else dict(self._wire)

    def stats(self):
        return dict(cycles=self.sequence, valid_states=self.valid_states, invalid_states=0,
                    transfer_errors=0, late_cycles=0, dropped_states=0, dropped_frames=0,
                    state_hz=1.0 / self.period_s, rtt_ms=0.0, max_late_ms=0.0,
                    last_state_ns=self.last_state_ns, realtime=False, last_error="")

    def take_echoes(self):
        with self._lock:
            out, self.echoes = self.echoes, []
            return out

    def take_frames(self):
        with self._lock:
            out, self.frames = self.frames, []
            return out

    # ---- simulation
    def step(self, now_ns=None):
        """One exchange: apply the pending command, then publish a state."""
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self._lock:
            if self.deadline_ns and now_ns > self.deadline_ns:
                self.deadline_ns = 0
                self.timeout_latched_ = True
            if self.timeout_latched_ and self.want_enable and not self.want_hold:
                self.want_hold = True
                self.revision += 1
            enable = 0 if self.stop_flag else self.want_enable
            healthy = not (self.bus_off[0] or self.bus_off[1])
            if self.stop_flag:
                self.selected = self.enabled = 0
                self.hold = False
                self.require_zero = True
            elif self.hold:
                # Frozen: only the explicit torque-off ends it.
                if not enable and self.want_release:
                    self.selected = self.enabled = 0
                    self.hold = self.require_zero = False
            elif not enable:
                self.selected = self.enabled = 0
                self.require_zero = False
            elif self.selected and self.selected != enable:
                self.selected = self.enabled = 0
                self.require_zero = True
            elif self.selected:
                self.hold = self.want_hold
            else:
                # The C++ link sends the zero command for us before a new mask.
                ready = all(self.connected[i] and not self.faults[i]
                            for i in range(MOTORS) if enable >> i & 1)
                if self.allow_mit and healthy and ready:
                    self.selected = self.enabled = enable
                    self.require_zero = False
                else:
                    self.require_zero = True
            # Like the firmware: an error while armed freezes the targets and
            # leaves the torque alone.
            if self.selected and not self.hold and any(
                    not self.connected[i] or self.faults[i] or self.bus_off[(i // 3) % 2]
                    for i in range(MOTORS) if self.selected >> i & 1):
                self.hold = True
            if self.selected and not self.hold:
                self.held_targets = list(self.targets)
            for i in range(MOTORS):
                if self.enabled >> i & 1 and self.connected[i] and not self.faults[i]:
                    self.positions[i] = self.held_targets[i][0] + self.offsets_[i]
            self.sequence += 1
            if self.sent_revision != self.revision:
                self.sent_revision = self.revision
                self.echoes.append((self.revision, now_ns, now_ns))
                self.echoes = self.echoes[-256:]
            self._wire = self._state(now_ns)
            self.last_state_ns = now_ns
            self.valid_states += 1
            return self._wire

    def _state(self, now_ns):
        motors = []
        for i in range(MOTORS):
            live = self.connected[i]
            driven = bool(self.enabled >> i & 1)
            q = self.positions[i] - self.offsets_[i]
            motors.append(dict(
                motor_id=i, bus=1 if (i // 3) % 2 == 0 else 2, connected=live,
                position=math.remainder(q, 2 * math.pi) if live else None,
                raw_position=self.positions[i] if live else None,
                velocity=0.0 if live and driven else None,
                torque=0.0 if live and driven else None,
                temperature=30.0 if live and driven else None,
                iq=0.0 if live else None, bus_voltage=24.0 if live else None,
                slow_velocity=0.0 if live else None, rotation=0,
                age_ms=1.0 if live else None, motion_age_ms=1.0 if live and driven else None,
                mode=2 if driven else 0, run_mode=0, compact_faults=0, faults=self.faults[i],
                warnings=0, valid=0, selected=bool(self.selected >> i & 1), enabled=driven))
        on = self.power_present
        power = dict(
            node_id=0xaa, started=True, healthy=not self.bus_off[2],
            frames=[dict(type=t, id=0, data=bytes(8), age_ms=None, count=0) for t in (3, 4, 5, 6, 7, 8)],
            params=[dict(index=index, age_ms=None, raw=bytes(4)) for index in POWER_PARAM_INDICES],
            battery_voltage=24.0 if on else None, motor_voltage=23.9 if on else None,
            total_current=0.2 if on else None, temperature=25.0 if on else None,
            fault_bits=0x500000 if on else 0,
            branch_current=[0.05] * 4 if on else [None] * 4, version="SIM" if on else "")
        return dict(
            sequence=self.sequence & 0xffff, accepted_command=self.sequence & 0xffff,
            stm_time_us=(now_ns // 1000) & 0xffffffff, enabled_mask=self.enabled,
            selected_mask=self.selected, have_command=True, command_fresh=True,
            allow_mit=self.allow_mit, require_zero=self.require_zero,
            hold=self.hold, scan_build=False,
            motors=motors,
            imu=dict(valid=True, timestamp_us=(now_ns // 1000) & 0xffffffff,
                     quaternion=[1.0, 0.0, 0.0, 0.0], gyro=[0.0, 0.0, 0.0],
                     accel=[0.0, 0.0, 9.80665], temperature=30.0, samples=8),
            buses=[dict(name=name, tec=0, rec=0, last_error=0, started=True, bus_off=off,
                        error_passive=False, warning=False, recoveries=0, rx_lost=0)
                   for name, off in zip(("can1", "can2", "can3"), self.bus_off)],
            power=power, counters=dict(rejected=0, transport_errors=0, loop_max_us=300),
            received_ns=now_ns, raw=b"")
