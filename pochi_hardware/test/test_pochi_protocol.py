"""The cyclic SPI v5 frame as seen through the C++ link module (no robot needed)."""
from __future__ import annotations

import json
import math

import pytest

from fakes import golden_frame, patched_frame
from pochi_client import JOINTS
from pochi_client import state as state_module
from pochi_client.calibration import REFERENCE_ENCODER_RAD
from pochi_client.sim_link import POWER_PARAM_INDICES, SimLink
from pochi_client.state import buses_snapshot, from_wire, power_snapshot
from pochi_client.telemetry_log import FRAME_BYTES
from pochi_hardware.web.server import JOINT_LIMITS_RAD

link = pytest.importorskip("pochi_client._main1_link")


def test_constants_are_shared_with_the_firmware_header() -> None:
    assert link.FRAME_BYTES == FRAME_BYTES == len(golden_frame())
    assert link.MOTORS == 12
    # Joint zero and limits are compiled from the firmware's joint_layout.hpp.
    assert link.ZERO_RAD == pytest.approx(REFERENCE_ENCODER_RAD)
    for joint, limit in zip(JOINTS, link.JOINT_LIMITS_RAD, strict=True):  # symmetric, per CAN ID
        assert (-limit, limit) == pytest.approx(JOINT_LIMITS_RAD[joint.joint])
    assert tuple(link.POWER_PARAMS) == POWER_PARAM_INDICES == tuple(state_module.POWER_PARAMS)


def test_captured_frame_decodes_to_the_whole_robot_state() -> None:
    wire = link.decode_state(golden_frame())
    state = from_wire(wire)
    assert [m.motor_id for m in state.motors] == list(range(12))
    assert all(m.connected and math.isfinite(m.position_rad) and not m.fault for m in state.motors)
    # CAN1 carries IDs 0-2 and 6-8, CAN2 carries 3-5 and 9-11.
    assert [m.bus for m in state.motors] == [1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2]
    # At rest nothing is driven: there is no velocity or torque feedback to report.
    assert not state.torque_active and state.selected_mask == 0
    assert all(math.isnan(m.velocity_rad_s) and math.isnan(m.torque_nm) for m in state.motors)
    imu = state.imu
    assert imu.connected
    norm = math.sqrt(sum(q * q for q in (imu.quaternion_w, imu.quaternion_x,
                                         imu.quaternion_y, imu.quaternion_z)))
    assert norm == pytest.approx(1.0, abs=1e-3)
    gravity = math.sqrt(imu.acceleration_x ** 2 + imu.acceleration_y ** 2 + imu.acceleration_z ** 2)
    assert gravity == pytest.approx(9.81, abs=0.5)  # m/s^2, not g
    assert [bus.name for bus in state.buses] == ["can1", "can2", "can3"]
    assert state.ready and all(bus.healthy for bus in state.buses)
    power = state.power
    assert power.connected and 18.0 < power.battery_voltage_v < 30.0
    assert power.version.startswith("PBV") and len(power.frames) == 6 and len(power.params) == 9
    json.dumps(power_snapshot(power), allow_nan=False)
    json.dumps(buses_snapshot(state.buses), allow_nan=False)


@pytest.mark.parametrize("index", [0, 5, 20, 400, 700, 803, 807])
def test_any_corrupted_byte_is_rejected(index) -> None:
    frame = bytearray(golden_frame())
    frame[index] ^= 0x01
    assert link.decode_state(bytes(frame)) is None


def test_host_calibration_offsets_shift_only_the_joint_angle() -> None:
    plain = link.decode_state(golden_frame())
    shifted = link.decode_state(golden_frame(), [0.1] * 12)
    for a, b in zip(plain["motors"], shifted["motors"], strict=True):
        assert math.remainder(a["position"] - b["position"] - 0.1, 2 * math.pi) == pytest.approx(0, abs=1e-5)
        assert a["raw_position"] == b["raw_position"]


def test_fault_word_and_sequence_survive_decoding() -> None:
    frame = patched_frame(golden_frame(), sequence=0x1234, fault=(6, 1 << 17))
    state = from_wire(link.decode_state(frame))
    assert state.sequence == 0x1234
    assert state.motors[6].fault and state.motors[6].fault_code == 1 << 17
    assert not any(m.fault for m in state.motors if m.motor_id != 6)


def test_command_frame_has_the_frame_size_and_is_not_a_state() -> None:
    rows = [(0.1, 0.0, 14.0, 0.5, 0.0)] * 12
    first = link.encode_command(7, rows, enable=0xfff)
    assert len(first) == FRAME_BYTES
    assert first != link.encode_command(8, rows, enable=0xfff)
    assert first != link.encode_command(7, rows, enable=0)
    assert first != link.encode_command(7, rows, enable=0xfff, stop=True)
    assert link.decode_state(first) is None
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        link.encode_command(7, rows[:11])


def _shape(value):
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shape(value[0])] * len(value) if value else []
    return None


def test_simulated_link_reports_the_same_fields_as_the_real_one() -> None:
    real = link.decode_state(golden_frame())
    sim = SimLink().step()
    for key in ("received_ns", "raw"):  # added by SpiLink.latest(), not by the decoder
        real.setdefault(key, None)
    assert _shape(sim) == _shape(real)
