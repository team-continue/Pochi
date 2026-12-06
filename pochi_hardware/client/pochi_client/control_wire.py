"""Binary /control path of the web API; timestamps are CLOCK_MONOTONIC nanoseconds.

Requests carry twelve joint targets in CAN-ID order. Each state message is the
server's view of one STM frame: what the controller needs, not the SPI frame
itself. A command echo proves that the STM accepted the command, not that the
CAN frames went out or that anything moved. Cross-process timestamps are only
comparable on the same host.
"""
from __future__ import annotations

import math
import struct
import time

from .client import TRACE_KEYS
from .joint_layout import JOINTS

REQUEST = struct.Struct("<4sB3xIQ")
POSITIONS = struct.Struct("<12f")
TARGETS, PROBE = 1, 2

STATE_VERSION = 2
STATE = struct.Struct("<4sB3xI6Q")          # magic, version, trace sequence, 6 timestamps
ROBOT = struct.Struct("<IIHHH2x")           # state sequence, STM us, flags, enabled, selected
MOTOR = struct.Struct("<8fIBB2x")           # q dq tau iq target kp kd age_ms | fault mode flags
IMU = struct.Struct("<11fI")                # quat wxyz, gyro xyz, accel xyz, age_ms | counter
PAYLOAD_BYTES = ROBOT.size + 12 * MOTOR.size + IMU.size
STATE_BYTES = STATE.size + PAYLOAD_BYTES

READY, TORQUE_ACTIVE, REARM_REQUIRED, ALLOW_MIT, FAULT_DAMPING, IMU_CONNECTED, HOLD = (
    1 << n for n in range(7))
MOTOR_CONNECTED, MOTOR_SELECTED, MOTOR_ENABLED, MOTOR_FAULT = (1 << n for n in range(4))


def encode_request(sequence, positions=None, *, created_ns=None):
    stamp = time.monotonic_ns() if created_ns is None else created_ns
    kind = PROBE if positions is None else TARGETS
    header = REQUEST.pack(b"PCTL", kind, sequence & 0xffffffff, stamp)
    if positions is None:
        return header
    positions = tuple(float(x) for x in positions)
    if len(positions) != 12 or not all(math.isfinite(x) for x in positions):
        raise ValueError("exactly twelve finite CAN-order positions required")
    return header + POSITIONS.pack(*positions)


def decode_request(frame):
    if len(frame) < REQUEST.size:
        raise ValueError("short control request")
    magic, kind, sequence, created_ns = REQUEST.unpack_from(frame)
    expected = REQUEST.size + (POSITIONS.size if kind == TARGETS else 0)
    if magic != b"PCTL" or kind not in (TARGETS, PROBE) or len(frame) != expected:
        raise ValueError("invalid control request")
    positions = POSITIONS.unpack_from(frame, REQUEST.size) if kind == TARGETS else None
    if positions is not None and not all(math.isfinite(x) for x in positions):
        raise ValueError("nonfinite control target")
    return kind, sequence, created_ns, positions


def encode_control_state(state, trace, *, targets=None, kp=0.0, kd=0.0, fault_damping=False,
                         server_sent_ns=None):
    """Pack a RobotState plus what the server is commanding (targets, gains)."""
    if len(state.motors) != 12:
        raise ValueError("state must contain twelve motors")
    sent_ns = time.monotonic_ns() if server_sent_ns is None else server_sent_ns
    trace = trace or {}
    flags = ((READY if state.ready else 0) | (TORQUE_ACTIVE if state.torque_active else 0)
             | (REARM_REQUIRED if state.rearm_required else 0)
             | (ALLOW_MIT if state.allow_mit else 0) | (FAULT_DAMPING if fault_damping else 0)
             | (IMU_CONNECTED if state.imu.connected else 0) | (HOLD if state.hold else 0))
    parts = [STATE.pack(b"PSTA", STATE_VERSION, trace.get("sequence", 0),
                        *(trace.get(k, 0) for k in TRACE_KEYS), state.received_ns, sent_ns),
             ROBOT.pack(state.sequence & 0xffffffff, state.stm_time_us & 0xffffffff, flags,
                        state.enabled_mask, state.selected_mask)]
    targets = (math.nan,) * 12 if targets is None else targets
    for m in state.motors:
        motor_flags = ((MOTOR_CONNECTED if m.connected else 0) | (MOTOR_SELECTED if m.selected else 0)
                       | (MOTOR_ENABLED if m.enabled else 0) | (MOTOR_FAULT if m.fault else 0))
        parts.append(MOTOR.pack(m.position_rad, m.velocity_rad_s, m.torque_nm, m.iq_current_a,
                                targets[m.motor_id], kp, kd, min(m.age_ms, 3.0e38),
                                m.fault_code, m.mode, motor_flags))
    imu = state.imu
    parts.append(IMU.pack(imu.quaternion_w, imu.quaternion_x, imu.quaternion_y, imu.quaternion_z,
                          imu.angular_velocity_x, imu.angular_velocity_y, imu.angular_velocity_z,
                          imu.acceleration_x, imu.acceleration_y, imu.acceleration_z,
                          min(imu.age_ms, 3.0e38), imu.sample_counter & 0xffffffff))
    return b"".join(parts)


def decode_control_state(frame, *, received_ns=None):
    """Return (payload dict, trace dict) of one /control state message."""
    if len(frame) != STATE_BYTES:
        raise ValueError("invalid control state size")
    magic, version, sequence, *stamps = STATE.unpack_from(frame)
    if magic != b"PSTA" or version != STATE_VERSION:
        raise ValueError("invalid control state header")
    trace = dict(zip((*TRACE_KEYS, "state_rx_ns", "server_sent_ns"), stamps, strict=True))
    trace["sequence"] = sequence
    trace["policy_received_ns"] = time.monotonic_ns() if received_ns is None else received_ns
    offset = STATE.size
    state_sequence, stm_time_us, flags, enabled, selected = ROBOT.unpack_from(frame, offset)
    offset += ROBOT.size
    motors = []
    for motor_id in range(12):
        q, dq, tau, iq, target, kp, kd, age_ms, fault, mode, motor_flags = MOTOR.unpack_from(frame, offset)
        offset += MOTOR.size
        motors.append(dict(id=motor_id, position=q, velocity=dq, torque=tau, iq=iq, target=target,
                           kp=kp, kd=kd, age_ms=age_ms, fault_code=fault, mode=mode,
                           flags=motor_flags))
    values = IMU.unpack_from(frame, offset)
    payload = dict(sequence=state_sequence, stm_time_us=stm_time_us, flags=flags,
                   enabled_mask=enabled, selected_mask=selected, motors=motors,
                   imu=dict(quaternion=values[0:4], gyro=values[4:7], accel=values[7:10],
                            age_ms=values[10], sample_counter=values[11]))
    return payload, trace


def state_snapshot(payload, trace):
    """Hardware-control subset of the browser schema, preserving safety fields."""
    flags = payload["flags"]
    fault_damping = bool(flags & FAULT_DAMPING)
    hold = bool(flags & HOLD)
    ready = bool(flags & READY) and bool(flags & ALLOW_MIT) and not fault_damping and not hold
    torque_active = bool(flags & TORQUE_ACTIVE)
    age_ms = max(0., (trace["server_sent_ns"] - trace["state_rx_ns"]) / 1e6)
    connected = age_ms <= 250

    def finite(x):
        return x if math.isfinite(x) else None

    motors, unavailable = [], []
    active = requested = connected_count = 0
    for joint in JOINTS:
        m = payload["motors"][joint.motor_id]
        p = finite(m["position"])
        low, high = (-math.pi, math.pi) if joint.joint == "calf" else (-.75 * math.pi, .75 * math.pi)
        live = bool(m["flags"] & MOTOR_CONNECTED) and p is not None
        fault = bool(m["flags"] & MOTOR_FAULT)
        selected = bool(m["flags"] & MOTOR_SELECTED)
        enabled = bool(m["flags"] & MOTOR_ENABLED) and m["mode"] == 2
        can_enable = ready and live and not fault and low <= p <= high
        active += int(enabled)
        requested += int(selected)
        connected_count += int(live)
        if not can_enable:
            unavailable.append(joint.motor_id)
        text = (f"ERROR 0x{m['fault_code']:08X}" if fault else "MIT RUN" if enabled
                else "ENABLE PENDING" if selected else "ENCODER LIVE" if live else "NO RESPONSE")
        age = m["age_ms"]
        motors.append(dict(
            id=joint.motor_id, name=joint.name, positionRad=p,
            positionDeg=None if p is None else math.degrees(p),
            velocityRadS=finite(m["velocity"]), torqueNm=finite(m["torque"]),
            iqCurrentA=finite(m["iq"]), targetRad=finite(m["target"]),
            commandKp=m["kp"], commandKd=m["kd"],
            ageMs=age if age < 3.0e38 else None, flags=m["flags"], status=m["mode"],
            errorCode=m["fault_code"], state=text, torqueEnabled=enabled,
            canEnableTorque=can_enable))
    imu = payload["imu"]
    q, gyro, accel = imu["quaternion"], imu["gyro"], imu["accel"]
    imu_data = dict(connected=bool(flags & IMU_CONNECTED) and all(math.isfinite(x) for x in q),
                    ageMs=imu["age_ms"] if imu["age_ms"] < 3.0e38 else None,
                    sampleCounter=imu["sample_counter"])
    for name, value in zip(("quaternionW", "quaternionX", "quaternionY", "quaternionZ",
                            "angularVelocityX", "angularVelocityY", "angularVelocityZ",
                            "accelerationX", "accelerationY", "accelerationZ"), (*q, *gyro, *accel)):
        imu_data[name] = finite(value)
    rearm = bool(flags & REARM_REQUIRED)
    safety = ("HOLD" if hold else "FAULT DAMPING" if fault_damping
              else "MIT ACTIVE" if torque_active
              else "FIRMWARE TORQUE LOCKED" if not flags & ALLOW_MIT
              else "READY / TORQUE OFF" if ready and rearm else "READY" if ready
              else "WAITING FOR MOTORS")
    return dict(
        type="state", connected=connected, connectedCount=connected_count, expectedCount=12,
        canEnableTorque=connected and ready and not unavailable, unavailableMotorIds=unavailable,
        torqueEnabled=torque_active, activeTorqueCount=active, requestedTorqueCount=requested,
        allTorqueEnabled=active == 12, safetyState=safety, faultDamping=fault_damping, hold=hold,
        rearmRequired=rearm, stateAgeMs=age_ms, stateSequence=payload["sequence"],
        stmTimestampUs=payload["stm_time_us"], motors=motors, imu=imu_data, controlTiming=trace)
