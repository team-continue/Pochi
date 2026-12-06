"""The walking policy's joints against the CAN-ID order of the STM link.

The policy speaks in its own joint order; everything below the web API is in
CAN-ID order (slot n of the SPI frame is CAN node n). These tests pin the
mapping between the two, the joint zero, the limits and the sign convention.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from fakes import golden_frame, rig
from pochi_client import JOINT_BY_ID
from pochi_client.calibration import REFERENCE_ENCODER_RAD
from pochi_client.control_wire import decode_control_state, encode_control_state, encode_request, state_snapshot
from run_standup_hardware import JOINT_NAMES, joint_mapping

EXPORTS = Path(__file__).resolve().parents[2] / "pochi_rl/exports"
POLICY_ORDER = ["FL_hip_roll", "FL_hip_pitch", "FL_knee", "FR_hip_roll", "FR_hip_pitch", "FR_knee",
                "RL_hip_roll", "RL_hip_pitch", "RL_knee", "RR_hip_roll", "RR_hip_pitch", "RR_knee"]
# Wiring: each leg is chained foot to body (calf, thigh, hip), legs in the
# order front-left, rear-left, rear-right, front-right.
POLICY_TO_CAN_ID = [2, 1, 0, 11, 10, 9, 5, 4, 3, 8, 7, 6]


def test_policy_joint_order_maps_to_the_expected_can_ids() -> None:
    motor_ids, limits = joint_mapping()
    assert list(JOINT_NAMES) == POLICY_ORDER
    assert motor_ids == POLICY_TO_CAN_ID
    assert sorted(motor_ids) == list(range(12))
    for name, motor_id in zip(POLICY_ORDER, motor_ids, strict=True):
        joint = JOINT_BY_ID[motor_id]
        leg, kind = name.split("_", 1)
        assert joint.leg == {"FL": "front_left", "FR": "front_right",
                             "RL": "rear_left", "RR": "rear_right"}[leg]
        assert joint.joint == {"hip_roll": "hip", "hip_pitch": "thigh", "knee": "calf"}[kind]
    for (low, high), motor_id in zip(limits, motor_ids, strict=True):
        expected = math.pi if JOINT_BY_ID[motor_id].joint == "calf" else 0.75 * math.pi
        assert (low, high) == pytest.approx((-expected, expected))


def test_every_exported_policy_uses_that_joint_order() -> None:
    contracts = sorted(EXPORTS.glob("**/policy_contract.json"))
    if not contracts:
        pytest.skip("no exported policies in this checkout")
    for path in contracts:
        contract = json.loads(path.read_text())
        names = contract.get("joint_names") or contract.get("joint_order")
        assert names == POLICY_ORDER, path
        default = contract.get("default_joint_pos_policy_frame") or contract.get("default_joint_pos")
        # Standing pose in the policy frame: fronts and rears bend opposite ways.
        assert default == pytest.approx([0, .8, -1.5, 0, .8, -1.5, 0, -.8, 1.5, 0, -.8, 1.5]), path


def test_firmware_joint_zero_limits_and_bus_wiring_match_the_host_tables() -> None:
    link = pytest.importorskip("pochi_client._main1_link")
    # Same zero as the Teensy firmware used (CAN3_INITIAL_POSITION_RAD), now in joint_layout.hpp.
    assert link.ZERO_RAD == pytest.approx(REFERENCE_ENCODER_RAD)
    _, limits = joint_mapping()
    for (low, high), motor_id in zip(limits, POLICY_TO_CAN_ID, strict=True):
        limit = link.JOINT_LIMITS_RAD[motor_id]  # symmetric, per CAN ID
        assert (-limit, limit) == pytest.approx((low, high))
    wire = link.decode_state(golden_frame())
    assert [m["motor_id"] for m in wire["motors"]] == list(range(12))
    # Joint angle = wrap(raw encoder - zero): same sign as the motor's own angle.
    for motor, zero in zip(wire["motors"], link.ZERO_RAD, strict=True):
        assert math.remainder(motor["position"] - (motor["raw_position"] - zero), 2 * math.pi) \
            == pytest.approx(0, abs=1e-5)


def test_policy_targets_reach_the_right_motor_with_the_same_sign() -> None:
    link, client, service = rig(positions=[0.0] * 12)
    motor_ids, _ = joint_mapping()
    # Policy joint k asks for +0.01*(k+1) rad; run_*_hardware reorders to CAN order.
    policy_targets = [0.01 * (k + 1) for k in range(12)]
    can_targets = [0.0] * 12
    for k, motor_id in enumerate(motor_ids):
        can_targets[motor_id] = policy_targets[k]
    service.enable_all()
    service.handle_control_frame(encode_request(1, can_targets))
    link.step()  # the simulated joints go to their targets
    state = client.latest_state()
    wire = encode_control_state(state, {}, targets=service.targets(), kp=service.kp, kd=service.kd)
    snapshot = state_snapshot(*decode_control_state(wire))
    by_id = {m["id"]: m for m in snapshot["motors"]}
    for k, motor_id in enumerate(motor_ids):
        assert link.targets[motor_id][0] == pytest.approx(policy_targets[k])
        assert by_id[motor_id]["positionRad"] == pytest.approx(policy_targets[k], abs=1e-6)
        assert by_id[motor_id]["targetRad"] == pytest.approx(policy_targets[k], abs=1e-6)
