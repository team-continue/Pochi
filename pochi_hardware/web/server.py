#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import json
import threading
import time
from pathlib import Path

from .calibration import CalibrationSession
from .launcher import ProcessLauncher
from collections.abc import AsyncIterator

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from pochi_client import (
    COMMAND_ENABLE,
    CONTROL_MIT,
    JOINTS,
    JOINT_BY_ID,
    STATE_CAN_INITIALIZING,
    STATE_CAN_READY,
    STATE_REARM_REQUIRED,
    STATE_TORQUE_ACTIVE,
    MotorCommand,
    PochiClient,
)

from pochi_client.protocol import STATE_FAULT_DAMPING, COMMAND_FAULT_DAMPING
from pochi_client.telemetry_log import TelemetryRecorder

from pochi_client.control_wire import PROBE, decode_request, encode_control_state

CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "calibration/joint_zero.json"

CONTROL_TIMEOUT_S = 0.10

MOTOR_INITIALIZED = 1 << 0
MOTOR_CONNECTED = 1 << 1
MOTOR_FEEDBACK_VALID = 1 << 2
MOTOR_ENABLE_REQUESTED = 1 << 3
MOTOR_FAULT = 1 << 6
MOTOR_ENABLE_PENDING = 1 << 7
MOTOR_MODE_RUN = 2
IMU_INITIALIZED = 1 << 0
IMU_SAMPLE_VALID = 1 << 1

JOINT_LIMITS_RAD = {
    "hip": (-3.0 * math.pi / 4.0, 3.0 * math.pi / 4.0),
    "thigh": (-3.0 * math.pi / 4.0, 3.0 * math.pi / 4.0),
    "calf": (-math.pi, math.pi),
}


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _motor_mode_text(status: int) -> str:
    return {0: "RESET", 1: "CALIBRATION", 2: "RUN"}.get(status, "UNKNOWN")


def _motor_state_text(flags: int, error_code: int, status: int) -> str:
    if flags & MOTOR_FAULT:
        return f"ERROR 0x{error_code:08X}"
    if flags & MOTOR_ENABLE_PENDING:
        return f"ENABLE PENDING ({_motor_mode_text(status)})"
    if flags & MOTOR_ENABLE_REQUESTED:
        return "MIT RUN" if status == 2 else f"MODE {_motor_mode_text(status)}"
    if flags & MOTOR_CONNECTED:
        return "ENCODER LIVE"
    if flags & MOTOR_FEEDBACK_VALID:
        return "STALE"
    if flags & MOTOR_INITIALIZED:
        return "NO RESPONSE"
    return "NOT INITIALIZED"


def _quaternion_to_rpy_deg(w: float, x: float, y: float, z: float) -> tuple[float | None, ...]:
    if not all(math.isfinite(value) for value in (w, x, y, z)):
        return None, None, None
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


class WebControlService:
    """Own the browser control state and keep torque off until explicit opt-in."""

    def __init__(self, client: PochiClient, *, kp: float = 14.0, kd: float = 0.05) -> None:
        self.client = client
        self.kp = kp
        self.kd = kd
        self.torque_enabled = False
        self.fault_damping = False
        self._requested_motor_ids: set[int] = set()
        self.emergency_stop = False
        self._enable_pending_until = 0.0
        self._firmware_active_seen = False
        self._firmware_arm_accepted = False
        self.browser_count = 0
        self._targets = {joint.motor_id: 0.0 for joint in JOINTS}
        self._lock = threading.Lock()
        self.control_owner = None
        self.control_received_at = 0.0
        self.control_revision = None
        self.calibration = CalibrationSession(self)

    def joint_limits(self, motor_id):
        low, high = JOINT_LIMITS_RAD[JOINT_BY_ID[motor_id].joint]
        offset = getattr(self.client, 'zero_offsets', (0.,)*12)[motor_id]
        return max(low, low-offset), min(high, high-offset)

    def acquire_control(self, owner: object) -> None:
        if self.calibration.active:
            raise ValueError('finish calibration and turn torque OFF before connecting a controller')
        with self._lock:
            if self.control_owner is not None:
                raise ValueError("another control program is connected")
            if self.torque_enabled:
                raise ValueError("turn torque off before connecting a controller")
            self.control_owner = owner
            self.control_received_at = time.monotonic()
            self.control_revision = None
        self.client.take_control_echoes()
        self.touch_control()

    def touch_control(self):
        self.control_received_at = time.monotonic()
        self.client.set_control_deadline(time.monotonic_ns() + int(CONTROL_TIMEOUT_S * 1e9))

    def release_control(self, owner: object) -> None:
        # A GUI connection must never keep a departed controller's torque on.
        if self.control_owner is owner:
            self.disable_all()
            with self._lock:
                self.control_owner = None
                self.control_revision = None
            self.client.set_control_deadline(None)

    def check_control_timeout(self) -> None:
        if (self.control_owner is not None and self.torque_enabled
                and (self.client.control_timeout_latched
                     or time.monotonic() - self.control_received_at > CONTROL_TIMEOUT_S)):
            self.disable_all()

    def set_targets(self, positions, *, trace=None) -> None:
        positions = tuple(float(x) for x in positions)
        if len(positions) != 12 or not all(math.isfinite(x) for x in positions):
            raise ValueError("exactly twelve finite CAN-order positions required")
        targets = {}
        commands = []
        with self._lock:
            for motor_id, value in enumerate(positions):
                joint = JOINT_BY_ID[motor_id]
                low, high = self.joint_limits(joint.motor_id)
                targets[motor_id] = max(low, min(high, value))
                commands.append(MotorCommand(
                    motor_id=motor_id, control_mode=CONTROL_MIT,
                    flags=(COMMAND_ENABLE if motor_id in self._requested_motor_ids else 0)
                          | (COMMAND_FAULT_DAMPING if self.fault_damping else 0),
                    position_rad=targets[motor_id], velocity_rad_s=0.,
                    kp=self.kp, kd=self.kd, torque_nm=0.))
            if trace is None:
                self.client.set_all_mit(commands)
            else:
                self.control_revision = self.client.set_control_mit(commands, **trace)
            self._targets = targets

    def handle_control_frame(self, frame: bytes) -> None:
        self.check_control_timeout()
        received_ns = time.monotonic_ns()
        kind, sequence, created_ns, positions = decode_request(frame)
        trace = dict(sequence=sequence, created_ns=created_ns, received_ns=received_ns)
        if kind == PROBE:
            if self.torque_enabled:
                raise ValueError("latency probes require torque off")
            self.control_revision = self.client.trace_current_commands(**trace)
        else:
            self.set_targets(positions, trace=trace)
        self.touch_control()

    def register_browser(self) -> None:
        with self._lock:
            self.browser_count += 1

    def unregister_browser(self) -> None:
        with self._lock:
            self.browser_count = max(0, self.browser_count - 1)
            should_disable = self.browser_count == 0 and self.control_owner is None
        if should_disable:
            self.disable_all()

    def unavailable_motor_ids(self, motor_ids: set[int] | None = None) -> list[int]:
        state = self.client.latest_state()
        selected_ids = set(JOINT_BY_ID) if motor_ids is None else motor_ids
        if state is None:
            return sorted(selected_ids)
        by_id = {motor.motor_id: motor for motor in state.motors}
        return [
            joint.motor_id
            for joint in JOINTS
            if joint.motor_id in selected_ids
            if (motor := by_id.get(joint.motor_id)) is None
            or not math.isfinite(motor.position_rad)
            or not (motor.flags & MOTOR_CONNECTED)
            or bool(motor.flags & MOTOR_FAULT)
            or not (
                self.joint_limits(joint.motor_id)[0]
                <= motor.position_rad
                <= self.joint_limits(joint.motor_id)[1]
            )
        ]

    def enable_all(self) -> None:
        if self.fault_damping:
            raise ValueError("fault damping is latched; turn all torque OFF before rearming")
        state = self.client.latest_state()
        if state is None or not (state.header.flags & STATE_CAN_READY):
            raise ValueError("Teensy is still initializing; wait for READY before enabling torque")
        unavailable = self.unavailable_motor_ids()
        if unavailable:
            joined = ", ".join(map(str, unavailable))
            raise ValueError(f"valid feedback is required from all motors; unavailable IDs: {joined}")

        by_id = {motor.motor_id: motor for motor in state.motors}
        commands: list[MotorCommand] = []
        targets: dict[int, float] = {}
        for joint in JOINTS:
            motor = by_id[joint.motor_id]
            targets[joint.motor_id] = motor.position_rad
            commands.append(
                MotorCommand(
                    motor_id=joint.motor_id,
                    control_mode=CONTROL_MIT,
                    flags=COMMAND_ENABLE,
                    position_rad=motor.position_rad,
                    velocity_rad_s=0.0,
                    kp=self.kp,
                    kd=self.kd,
                    torque_nm=0.0,
                )
            )

        with self._lock:
            self.client.clear_emergency_stop()
            if getattr(self.client, "control_timeout_latched", False):
                self.client.reset_control_timeout()
            self.client.set_all_mit(commands)
            self._targets = targets
            self._requested_motor_ids = set(JOINT_BY_ID)
            self.emergency_stop = False
            self.torque_enabled = True
            self._enable_pending_until = time.monotonic() + 1.0
            self._firmware_active_seen = False
            self._firmware_arm_accepted = False

    def disable_all(self, *, preserve_calibration_save=False) -> None:
        with self._lock:
            self.client.disable_all()
            self.fault_damping = False
            self.torque_enabled = False
            self._requested_motor_ids.clear()
            self._enable_pending_until = 0.0
            self._firmware_active_seen = False
            self._firmware_arm_accepted = False

        self.calibration.torque_off(preserve_save=preserve_calibration_save)

    def set_motor_enabled(self, motor_id: int, enabled: bool) -> None:
        if enabled and self.fault_damping:
            raise ValueError("fault damping is latched; turn all torque OFF before rearming")
        if isinstance(motor_id, bool) or motor_id not in JOINT_BY_ID:
            raise ValueError("motorId must be an integer from 0 through 11")

        if not enabled:
            with self._lock:
                self.client.disable(motor_id)
                self._requested_motor_ids.discard(motor_id)
                self.torque_enabled = bool(self._requested_motor_ids)
                if not self.torque_enabled:
                    self._enable_pending_until = 0.0
                    self._firmware_active_seen = False
                    self._firmware_arm_accepted = False
            return

        state = self.client.latest_state()
        if state is None or not (state.header.flags & STATE_CAN_READY):
            raise ValueError("Teensy is still initializing; wait for READY before enabling torque")
        unavailable = self.unavailable_motor_ids({motor_id})
        if unavailable:
            raise ValueError(f"valid feedback is required from motor ID {motor_id}")
        motor = next(motor for motor in state.motors if motor.motor_id == motor_id)

        with self._lock:
            self.client.clear_emergency_stop()
            if getattr(self.client, "control_timeout_latched", False):
                self.client.reset_control_timeout()
            self._targets[motor_id] = motor.position_rad
            self.client.set_mit(
                motor_id,
                position_rad=motor.position_rad,
                velocity_rad_s=0.0,
                kp=self.kp,
                kd=self.kd,
                torque_nm=0.0,
                enable=True,
            )
            self._requested_motor_ids.add(motor_id)
            self.torque_enabled = True
            self.emergency_stop = False
            self._enable_pending_until = time.monotonic() + 1.5

    def set_target(self, motor_id: int, display_position_rad: float) -> None:
        if isinstance(motor_id, bool) or motor_id not in JOINT_BY_ID:
            raise ValueError("motorId must be an integer from 0 through 11")
        if not math.isfinite(display_position_rad):
            raise ValueError("positionRad must be finite")
        joint = JOINT_BY_ID[motor_id]
        low, high = self.joint_limits(joint.motor_id)
        clamped = max(low, min(high, display_position_rad))
        with self._lock:
            self._targets[motor_id] = clamped
            if motor_id in self._requested_motor_ids:
                self.client.set_mit(
                    motor_id,
                    position_rad=clamped,
                    velocity_rad_s=0.0,
                    kp=self.kp,
                    kd=self.kd,
                    torque_nm=0.0,
                    enable=True,
                )

    def set_gains(self, kp: float, kd: float) -> None:
        if not math.isfinite(kp) or not 0.0 <= kp <= 500.0:
            raise ValueError("gains.kp must be finite and between 0 and 500")
        if not math.isfinite(kd) or not 0.0 <= kd <= 5.0:
            raise ValueError("gains.kd must be finite and between 0 and 5")

        with self._lock:
            self.kp = 0.0 if self.fault_damping else kp
            self.kd = 3.0 if self.fault_damping else kd
            targets = tuple(self._targets[i] for i in range(12))
        self.set_targets(targets)

    def zero_all_targets(self) -> None:
        with self._lock:
            for motor_id in self._targets:
                self._targets[motor_id] = 0.0
            for motor_id in sorted(self._requested_motor_ids):
                self.client.set_mit(
                    motor_id,
                    position_rad=0.0,
                    velocity_rad_s=0.0,
                    kp=self.kp,
                    kd=self.kd,
                    torque_nm=0.0,
                    enable=True,
                )

    def emergency_stop_all(self) -> None:
        with self._lock:
            self.client.emergency_stop()
            self.fault_damping = False
            self.emergency_stop = True
            self.torque_enabled = False
            self._requested_motor_ids.clear()
            self._enable_pending_until = 0.0
            self._firmware_active_seen = False
            self._firmware_arm_accepted = False

        self.calibration.torque_off()

    def enter_fault_damping(self, state=None) -> None:
        """Latch zero stiffness on surviving requested motors; never re-enable."""
        state = self.client.latest_state() if state is None else state
        with self._lock:
            self.fault_damping = True
            self.kp, self.kd = 0.0, 3.0
            by_id = {m.motor_id: m for m in getattr(state, 'motors', [])}
            self._requested_motor_ids.intersection_update(
                i for i, m in by_id.items()
                if m.flags & MOTOR_CONNECTED and m.flags & MOTOR_ENABLE_REQUESTED
                and not m.flags & MOTOR_FAULT and not m.error_code
                and m.status == MOTOR_MODE_RUN and math.isfinite(m.position_rad)
                and m.last_rx_age_us <= 250000)
            for i in self._requested_motor_ids:
                self._targets[i] = by_id[i].position_rad
            targets = tuple(self._targets[i] for i in range(12))
            self._enable_pending_until = 0.0
        self.set_targets(targets)

    def _sync_firmware_safety(self, state: object | None) -> None:
        if state is None:
            return
        header = getattr(state, "header", None)
        flags = getattr(header, "flags", 0)
        if flags & STATE_FAULT_DAMPING:
            if self.torque_enabled:
                self.enter_fault_damping(state)
            return
        firmware_active = bool(flags & STATE_TORQUE_ACTIVE)
        rearm_required = bool(flags & STATE_REARM_REQUIRED)
        should_disable = False
        pending_target_updates: list[tuple[int, float]] = []
        with self._lock:
            if self.torque_enabled and not rearm_required:
                self._firmware_arm_accepted = True
            if firmware_active:
                self._firmware_active_seen = True
                self._enable_pending_until = 0.0
            elif self.torque_enabled and rearm_required:
                enable_timed_out = (
                    self._enable_pending_until > 0.0
                    and time.monotonic() >= self._enable_pending_until
                )
                if (
                    self._firmware_active_seen
                    or self._firmware_arm_accepted
                    or enable_timed_out
                ):
                    self.torque_enabled = False
                    self._requested_motor_ids.clear()
                    self._enable_pending_until = 0.0
                    self._firmware_active_seen = False
                    self._firmware_arm_accepted = False
                    should_disable = True
            if self.torque_enabled and not firmware_active and not should_disable:
                # Staggered arming takes several seconds. Pending motors must
                # follow their latest passive pose instead of moving toward
                # the stale pose captured when ON was first pressed.
                for motor in getattr(state, "motors", []):
                    if (
                        motor.motor_id in self._requested_motor_ids
                        and motor.status != MOTOR_MODE_RUN
                        and math.isfinite(motor.position_rad)
                    ):
                        self._targets[motor.motor_id] = motor.position_rad
                        pending_target_updates.append(
                            (motor.motor_id, motor.position_rad)
                        )
        if should_disable:
            self.client.disable_all()
        else:
            for motor_id, position_rad in pending_target_updates:
                self.client.set_mit(
                    motor_id,
                    position_rad=position_rad,
                    velocity_rad_s=0.0,
                    kp=self.kp,
                    kd=self.kd,
                    torque_nm=0.0,
                    enable=True,
                )

    def handle_message(self, message: dict[str, object], *, controller=False, browser=None) -> None:
        message_type = message.get("type")
        safe_stop = message_type == 'emergencyStop' or (
            message_type in ('torque', 'motorTorque') and message.get('enabled') is False)
        if message_type in ('calibrationStart', 'calibrationNudge', 'calibrationSave', 'calibrationHeartbeat'):
            if controller or self.control_owner is not None:
                raise ValueError('calibration is available only from the browser without a controller')
            if message_type == 'calibrationStart':
                self.calibration.start(browser, message.get('bodySupported'))
            elif message_type == 'calibrationNudge':
                self.calibration.nudge(browser, message.get('motorId'), message.get('direction'), message.get('stepDeg'))
            elif message_type == 'calibrationSave':
                self.calibration.capture(browser)
            else:
                self.calibration.heartbeat(browser)
            return
        if self.calibration.active and not safe_stop:
            raise ValueError('calibration owns targets and gains; use calibration arrows or TORQUE OFF')
        if self.calibration.active and safe_stop and message_type == 'motorTorque':
            self.disable_all()
            return
        if self.control_owner is not None and not controller:
            safe_stop = message_type == "emergencyStop" or (
                message_type in ("torque", "motorTorque") and message.get("enabled") is False)
            if not safe_stop:
                raise ValueError("controller owns targets and gains; TORQUE OFF / E-STOP remain available")
        if controller:
            self.check_control_timeout()
            self.touch_control()
        if message_type == "controlHeartbeat" and controller:
            return
        if message_type == "faultDamping" and controller:
            self.enter_fault_damping()
            return
        if message_type == "targets":
            self.set_targets(message.get("positionsRad", ()))
            return
        if message_type == "torque":
            enabled = message.get("enabled")
            if not isinstance(enabled, bool):
                raise ValueError("torque.enabled must be a boolean")
            self.enable_all() if enabled else self.disable_all()
            return
        if message_type == "motorTorque":
            motor_id = message.get("motorId")
            enabled = message.get("enabled")
            if isinstance(motor_id, bool) or not isinstance(motor_id, int):
                raise ValueError("motorTorque.motorId must be an integer")
            if not isinstance(enabled, bool):
                raise ValueError("motorTorque.enabled must be a boolean")
            self.set_motor_enabled(motor_id, enabled)
            return
        if message_type == "target":
            motor_id = message.get("motorId")
            position = message.get("positionRad")
            if isinstance(motor_id, bool) or not isinstance(motor_id, int):
                raise ValueError("target.motorId must be an integer")
            if isinstance(position, bool) or not isinstance(position, (int, float)):
                raise ValueError("target.positionRad must be a number")
            self.set_target(motor_id, float(position))
            return
        if message_type == "gains":
            kp = message.get("kp")
            kd = message.get("kd")
            if isinstance(kp, bool) or not isinstance(kp, (int, float)):
                raise ValueError("gains.kp must be a number")
            if isinstance(kd, bool) or not isinstance(kd, (int, float)):
                raise ValueError("gains.kd must be a number")
            self.set_gains(float(kp), float(kd))
            return
        if message_type == "zeroTargets":
            self.zero_all_targets()
            return
        if message_type == "emergencyStop":
            self.emergency_stop_all()
            return
        raise ValueError(f"unknown message type: {message_type!r}")

    def snapshot(self) -> dict[str, object]:
        state = self.client.latest_state()
        self._sync_firmware_safety(state)
        stats = self.client.stats()
        unavailable = self.unavailable_motor_ids()
        by_id = {motor.motor_id: motor for motor in state.motors} if state else {}
        motors: list[dict[str, object]] = []
        connected_count = 0
        active_torque_count = 0
        with self._lock:
            targets = dict(self._targets)
            requested_motor_ids = set(self._requested_motor_ids)
            torque_requested = bool(requested_motor_ids)
            emergency_stop = self.emergency_stop
            kp = self.kp
            kd = self.kd

        state_flags = state.header.flags if state is not None else 0
        firmware_initializing = bool(state_flags & STATE_CAN_INITIALIZING)
        firmware_ready = bool(state_flags & STATE_CAN_READY)
        rearm_required = bool(state_flags & STATE_REARM_REQUIRED)
        torque_active = bool(state_flags & STATE_TORQUE_ACTIVE)
        if state is None or not self.client.connected:
            safety_state = "NO DATA"
        elif firmware_initializing:
            safety_state = "INITIALIZING"
        elif state_flags & STATE_FAULT_DAMPING or self.fault_damping:
            safety_state = "FAULT DAMPING"
        elif torque_active:
            safety_state = "MIT ACTIVE"
        elif firmware_ready and rearm_required:
            safety_state = "READY / TORQUE OFF"
        elif firmware_ready:
            safety_state = "READY"
        else:
            safety_state = "WAITING FOR MOTORS"

        for joint in JOINTS:
            motor = by_id.get(joint.motor_id)
            if motor is None:
                motors.append(
                    {
                        "id": joint.motor_id,
                        "name": joint.name,
                        "label": joint.label,
                        "leg": joint.leg,
                        "joint": joint.joint,
                        "positionRad": None,
                        "positionDeg": None,
                        "velocityRadS": None,
                        "torqueNm": None,
                        "iqCurrentA": None,
                        "targetRad": targets[joint.motor_id],
                        "tempMosC": None,
                        "busVoltageV": None,
                        "ageMs": None,
                        "status": None,
                        "flags": 0,
                        "errorCode": 0,
                        "state": "NO DATA",
                        "torqueRequested": joint.motor_id in requested_motor_ids,
                        "torqueEnabled": False,
                        "canEnableTorque": False,
                    }
                )
                continue

            position = motor.position_rad
            position_value = _finite(position)
            connected = bool(motor.flags & MOTOR_CONNECTED) and position_value is not None
            connected_count += int(connected)
            motor_torque_enabled = bool(motor.flags & MOTOR_ENABLE_REQUESTED) and (
                motor.status == MOTOR_MODE_RUN
            )
            active_torque_count += int(motor_torque_enabled)
            low, high = self.joint_limits(joint.motor_id)
            motor_can_enable = (
                firmware_ready
                and connected
                and not self.fault_damping
                and not bool(motor.flags & MOTOR_FAULT)
                and position_value is not None
                and low <= position_value <= high
            )
            motors.append(
                {
                    "id": joint.motor_id,
                    "name": joint.name,
                    "label": joint.label,
                    "leg": joint.leg,
                    "joint": joint.joint,
                    "positionRad": position_value,
                    "positionDeg": None if position_value is None else math.degrees(position_value),
                    "velocityRadS": _finite(motor.velocity_rad_s),
                    "torqueNm": _finite(motor.torque_nm),
                    "iqCurrentA": _finite(motor.iq_current_a),
                    "targetRad": targets[joint.motor_id],
                    "tempMosC": _finite(motor.temp_mos_c),
                    "busVoltageV": _finite(motor.bus_voltage_v),
                    "ageMs": None
                    if motor.last_rx_age_us == 0xFFFFFFFF
                    else motor.last_rx_age_us / 1000.0,
                    "status": motor.status,
                    "flags": motor.flags,
                    "errorCode": motor.error_code,
                    "state": _motor_state_text(
                        motor.flags, motor.error_code, motor.status
                    ),
                    "torqueRequested": joint.motor_id in requested_motor_ids,
                    "torqueEnabled": motor_torque_enabled,
                    "canEnableTorque": motor_can_enable,
                }
            )

        imu_payload: dict[str, object] = {
            "connected": False,
            "rollDeg": None,
            "pitchDeg": None,
            "yawDeg": None,
            "quaternionW": None,
            "quaternionX": None,
            "quaternionY": None,
            "quaternionZ": None,
            "angularVelocityX": None,
            "angularVelocityY": None,
            "angularVelocityZ": None,
            "accelerationX": None,
            "accelerationY": None,
            "accelerationZ": None,
            "ageMs": None,
            "sampleCounter": 0,
            "accuracy": 0,
        }
        if state is not None:
            imu = state.imu
            quaternion = (
                imu.quaternion_w,
                imu.quaternion_x,
                imu.quaternion_y,
                imu.quaternion_z,
            )
            roll, pitch, yaw = _quaternion_to_rpy_deg(*quaternion)
            imu_payload = {
                "connected": bool(imu.flags & IMU_INITIALIZED)
                and bool(imu.flags & IMU_SAMPLE_VALID)
                and roll is not None,
                "rollDeg": roll,
                "pitchDeg": pitch,
                "yawDeg": yaw,
                "quaternionW": _finite(quaternion[0]),
                "quaternionX": _finite(quaternion[1]),
                "quaternionY": _finite(quaternion[2]),
                "quaternionZ": _finite(quaternion[3]),
                # Not used by the web UI -- added for run_walk_hardware.py's
                # state estimator, which needs gyro/accel and not just
                # orientation.
                "angularVelocityX": _finite(imu.angular_velocity_x),
                "angularVelocityY": _finite(imu.angular_velocity_y),
                "angularVelocityZ": _finite(imu.angular_velocity_z),
                "accelerationX": _finite(imu.acceleration_x),
                "accelerationY": _finite(imu.acceleration_y),
                "accelerationZ": _finite(imu.acceleration_z),
                "ageMs": None
                if imu.last_rx_age_us == 0xFFFFFFFF
                else imu.last_rx_age_us / 1000.0,
                "sampleCounter": imu.sample_counter,
                "accuracy": imu.accuracy,
            }

        state_age = self.client.state_age()
        return {
            "type": "state",
            "connected": self.client.connected,
            "connectedCount": connected_count,
            "expectedCount": len(JOINTS),
            "canEnableTorque": not self.fault_damping and not unavailable and self.client.connected and firmware_ready,
            "faultDamping": self.fault_damping,
            "unavailableMotorIds": unavailable,
            "torqueEnabled": torque_active,
            "torqueRequested": torque_requested,
            "activeTorqueCount": active_torque_count,
            "requestedTorqueCount": len(requested_motor_ids),
            "allTorqueEnabled": active_torque_count == len(JOINTS),
            "safetyState": safety_state,
            "initializing": firmware_initializing,
            "rearmRequired": rearm_required,
            "emergencyStop": emergency_stop,
            "gains": {"kp": kp, "kd": kd},
            "stateAgeMs": state_age * 1000.0 if math.isfinite(state_age) else None,
            "motors": motors,
            "calibration": self.calibration.snapshot(),
            "controllerConnected": self.control_owner is not None,
            "telemetryLog": self.client.telemetry_recorder.status() if getattr(self.client, "telemetry_recorder", None) else None,
            "imu": imu_payload,
            "stats": {
                "stateHz": stats.state_hz,
                "rttMs": stats.rtt_ms,
                "receivedPackets": stats.received_packets,
                "droppedPackets": stats.dropped_packets,
                "invalidPackets": stats.invalid_packets,
                "lastError": stats.last_error,
            },
        }


def create_app(client: PochiClient | None = None) -> FastAPI:
    hardware_client = client or PochiClient(calibration_path=CALIBRATION_PATH)
    service = WebControlService(hardware_client)
    launcher = ProcessLauncher()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        hardware_client.disable_all()
        recorder = TelemetryRecorder(Path(__file__).resolve().parents[2] / "logs" / "telemetry")
        hardware_client.telemetry_recorder = recorder
        hardware_client.start()
        async def calibration_loop():
            while True:
                service._sync_firmware_safety(hardware_client.latest_state())
                service.calibration.tick()
                launcher.check_joystick_timeout()
                await asyncio.sleep(.02)
        calibration_task = asyncio.create_task(calibration_loop())
        try:
            yield
        finally:
            calibration_task.cancel()
            await asyncio.gather(calibration_task, return_exceptions=True)
            await asyncio.to_thread(launcher.shutdown)
            service.disable_all()
            hardware_client.close()
            recorder.close()

    app = FastAPI(title="Pochi Web Control", lifespan=lifespan)
    app.state.control_service = service
    app.state.launcher = launcher

    def handle_launcher_message(message: dict[str, object], browser: object) -> bool:
        message_type = message.get("type")
        if message_type == "launcherJoystick":
            launcher.joystick(browser, message)
        elif message_type == "launcherJoystickRelease":
            launcher.release_joystick(browser)
        elif message_type == "launcherSetCommand":
            launcher.set_command(message.get("command"))
        elif message_type == "launcherStart":
            launcher.start(message.get("command"))
        elif message_type == "launcherStop":
            launcher.stop()
        elif message_type == "launcherKey":
            launcher.send_key(message.get("key"))
        else:
            return False
        return True

    @app.get("/health")
    async def health() -> JSONResponse:
        snapshot = service.snapshot()
        imu = snapshot["imu"]
        assert isinstance(imu, dict)
        return JSONResponse(
            {
                "ok": True,
                "hardwareConnected": snapshot["connected"],
                "controllerConnected": snapshot["controllerConnected"],
                "telemetryLog": snapshot["telemetryLog"],
                "motorsConnected": snapshot["connectedCount"],
                "imuConnected": imu["connected"],
                "torqueEnabled": snapshot["torqueEnabled"],
                "activeTorqueCount": snapshot["activeTorqueCount"],
                "requestedTorqueCount": snapshot["requestedTorqueCount"],
                "canEnableTorque": snapshot["canEnableTorque"],
                "safetyState": snapshot["safetyState"],
                "faultDamping": snapshot["faultDamping"],
                "rearmRequired": snapshot["rearmRequired"],
            }
        )

    @app.websocket("/control")
    async def control_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            service.acquire_control(websocket)
        except ValueError as exc:
            await websocket.send_json({"type": "error", "message": str(exc)})
            await websocket.close(code=1008)
            return
        write_lock = asyncio.Lock()

        async def receive_commands():
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                try:
                    if message.get("bytes") is not None:
                        service.handle_control_frame(message["bytes"])
                    else:
                        command = json.loads(message["text"])
                        if not isinstance(command, dict):
                            raise ValueError("control messages must be JSON objects")
                        service.handle_message(command, controller=True)
                except (ValueError, TypeError) as exc:
                    # Invalid controller input is a stop, never a partial update.
                    service.disable_all()
                    async with write_lock:
                        await websocket.send_json({"type": "error", "message": str(exc)})

        async def transmit_states():
            deadline = time.monotonic()
            while True:
                service.check_control_timeout()
                service._sync_firmware_safety(hardware_client.latest_state())
                packet, received_ns = hardware_client.latest_state_frame()
                if packet:
                    # Drain completed acknowledgements independently of the
                    # latest target revision, so a slow reader cannot hide an
                    # earlier command's echo when the next target arrives.
                    traces = hardware_client.take_control_echoes()
                    if not traces:
                        traces = [hardware_client.control_trace(service.control_revision)]
                    async with write_lock:
                        for trace in traces:
                            await websocket.send_bytes(encode_control_state(packet, received_ns, trace))
                deadline += .005
                await asyncio.sleep(max(0., deadline - time.monotonic()))
                if time.monotonic() - deadline > .005:
                    deadline = time.monotonic()

        tasks = [asyncio.create_task(receive_commands()), asyncio.create_task(transmit_states())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            service.release_control(websocket)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        service.register_browser()
        try:
            while True:
                try:
                    message = await asyncio.wait_for(websocket.receive_json(), timeout=1.0 / 30.0)
                    if not isinstance(message, dict):
                        raise ValueError("WebSocket messages must be JSON objects")
                    if not handle_launcher_message(message, websocket):
                        service.handle_message(message, browser=websocket)
                except TimeoutError:
                    pass
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                await websocket.send_json({**service.snapshot(), "launcher": launcher.snapshot()})
        except WebSocketDisconnect:
            pass
        finally:
            launcher.release_joystick(websocket)
            if service.calibration.active and service.calibration.owner is websocket:
                service.disable_all()
            service.unregister_browser()

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pochi UDP-to-WebSocket control server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--command-host", default="127.0.0.1")
    parser.add_argument("--command-port", type=int, default=15000)
    parser.add_argument("--state-host", default="0.0.0.0")
    parser.add_argument("--state-port", type=int, default=15001)
    args = parser.parse_args()
    configured_client = PochiClient(
        command_address=(args.command_host, args.command_port),
        state_bind=(args.state_host, args.state_port),
        calibration_path=CALIBRATION_PATH,
    )
    uvicorn.run(create_app(configured_client), host=args.host, port=args.port, ws_per_message_deflate=False)


if __name__ == "__main__":
    main()
