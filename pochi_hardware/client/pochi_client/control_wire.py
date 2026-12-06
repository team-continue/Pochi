"""Binary local control path; timestamps are CLOCK_MONOTONIC nanoseconds.

The state payload is the existing CRC-checked Teensy packet, forwarded without
JSON conversion. A command echo proves Teensy acceptance, not CAN completion
or physical movement. Cross-process timestamps require the same Jetson host.
"""
from __future__ import annotations

import math
import struct
import time

from .joint_layout import JOINTS
from .protocol import (
    STATE_CAN_INITIALIZING, STATE_CAN_READY, STATE_REARM_REQUIRED,
    STATE_TORQUE_ACTIVE, STATE_FAULT_DAMPING, STATE_PACKET_BYTES, decode_state,
)

REQUEST = struct.Struct("<4sB3xIQ")
POSITIONS = struct.Struct("<12f")
STATE = struct.Struct("<4sB3xI6Q")
TARGETS, PROBE = 1, 2
TRACE_KEYS = ("created_ns", "received_ns", "udp_sent_ns", "echo_ns")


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


def encode_control_state(packet, state_rx_ns, trace, *, server_sent_ns=None):
    if len(packet) != STATE_PACKET_BYTES:
        raise ValueError("invalid raw state size")
    sent_ns = time.monotonic_ns() if server_sent_ns is None else server_sent_ns
    trace = trace or {}
    return STATE.pack(b"PSTA", 1, trace.get("sequence", 0),
                      *(trace.get(k, 0) for k in TRACE_KEYS), state_rx_ns, sent_ns) + packet


def decode_control_state(frame, *, received_ns=None):
    if len(frame) != STATE.size + STATE_PACKET_BYTES:
        raise ValueError("invalid control state size")
    magic, version, sequence, *stamps = STATE.unpack_from(frame)
    if magic != b"PSTA" or version != 1:
        raise ValueError("invalid control state header")
    trace = dict(zip((*TRACE_KEYS, "state_rx_ns", "server_sent_ns"), stamps, strict=True))
    trace["sequence"] = sequence
    trace["policy_received_ns"] = time.monotonic_ns() if received_ns is None else received_ns
    state = decode_state(frame[STATE.size:])
    return state, trace


def state_snapshot(state, trace):
    """Hardware-control subset of the browser schema, preserving safety fields."""
    flags = state.header.flags
    fault_damping = bool(flags & STATE_FAULT_DAMPING)
    ready = bool(flags & STATE_CAN_READY) and not fault_damping
    age_ms = max(0., (trace["server_sent_ns"]-trace["state_rx_ns"])/1e6)
    connected = age_ms <= 250
    motors = []
    unavailable = []
    active = requested = 0
    by_id = {m.motor_id: m for m in state.motors}
    if sorted(by_id) != list(range(12)) or len(state.motors) != 12:
        raise ValueError("state must contain twelve unique CAN IDs")
    def finite(x):
        return x if math.isfinite(x) else None
    for joint in JOINTS:
        m = by_id[joint.motor_id]
        p = finite(m.position_rad)
        low, high = (-math.pi, math.pi) if joint.joint == "calf" else (-.75*math.pi, .75*math.pi)
        live = bool(m.flags & 2) and p is not None
        enabled = bool(m.flags & 8) and m.status == 2
        can_enable = ready and live and not (m.flags & 64) and low <= p <= high
        active += int(enabled); requested += int(bool(m.flags & 8))
        if not can_enable: unavailable.append(m.motor_id)
        text = f"ERROR 0x{m.error_code:08X}" if m.flags & 64 else ("MIT RUN" if enabled else "ENCODER LIVE" if live else "NO RESPONSE")
        motors.append(dict(id=m.motor_id, name=joint.name, positionRad=p,
            positionDeg=None if p is None else math.degrees(p), velocityRadS=finite(m.velocity_rad_s),
            torqueNm=finite(m.torque_nm), iqCurrentA=finite(m.iq_current_a),
            targetRad=finite(m.command_position_rad),
            commandSequence=m.command_sequence, commandKp=m.command_kp, commandKd=m.command_kd,
            ageMs=None if m.last_rx_age_us==0xffffffff else m.last_rx_age_us/1000.,
            flags=m.flags, status=m.status, errorCode=m.error_code, state=text,
            torqueEnabled=enabled, canEnableTorque=can_enable))
    imu=state.imu
    imu_data=dict(connected=bool(imu.flags & 1) and bool(imu.flags & 2) and
                  all(math.isfinite(x) for x in (imu.quaternion_w,imu.quaternion_x,imu.quaternion_y,imu.quaternion_z)),
                  ageMs=None if imu.last_rx_age_us==0xffffffff else imu.last_rx_age_us/1000.,
                  sampleCounter=imu.sample_counter)
    for field, source in {
        "quaternionW":"quaternion_w", "quaternionX":"quaternion_x", "quaternionY":"quaternion_y", "quaternionZ":"quaternion_z",
        "angularVelocityX":"angular_velocity_x", "angularVelocityY":"angular_velocity_y", "angularVelocityZ":"angular_velocity_z",
        "accelerationX":"acceleration_x", "accelerationY":"acceleration_y", "accelerationZ":"acceleration_z",
    }.items():imu_data[field]=finite(getattr(imu,source))
    safety = "FAULT DAMPING" if fault_damping else "INITIALIZING" if flags & STATE_CAN_INITIALIZING else "MIT ACTIVE" if flags & STATE_TORQUE_ACTIVE else "READY / TORQUE OFF" if ready and flags & STATE_REARM_REQUIRED else "READY" if ready else "WAITING FOR MOTORS"
    return dict(type="state",connected=connected,connectedCount=sum(bool(m.flags & 2) and math.isfinite(m.position_rad) for m in state.motors),
        expectedCount=12,canEnableTorque=connected and ready and not unavailable,
        unavailableMotorIds=unavailable,torqueEnabled=bool(flags & STATE_TORQUE_ACTIVE),
        activeTorqueCount=active,requestedTorqueCount=requested,allTorqueEnabled=active==12,
        safetyState=safety,faultDamping=fault_damping,rearmRequired=bool(flags & STATE_REARM_REQUIRED),
        stateAgeMs=age_ms,stateSequence=state.header.sequence,teensyTimestampUs=state.header.timestamp_us,
        motors=motors,imu=imu_data,controlTiming=trace)
