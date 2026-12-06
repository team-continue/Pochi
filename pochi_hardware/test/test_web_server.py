from __future__ import annotations

import asyncio
import json
import math

import pytest

from fakes import ALL, rig
from pochi_hardware.web.server import MOTOR_CONNECTED, MOTOR_FAULT, create_app


def test_enable_uses_live_pose_then_target_updates_one_joint() -> None:
    link, client, service = rig()
    service.enable_all()

    assert service.torque_enabled and link.want_enable == ALL
    assert link.targets[0] == pytest.approx((0.0, 0.0, 14.0, 0.05, 0.0))
    assert link.targets[7][0] == pytest.approx(0.07)
    assert service.snapshot()["gains"] == {"kp": 14.0, "kd": 0.05}

    link.show(active=True, rearm=False, velocity=0.1, torque=0.2)
    service.set_target(0, math.radians(25.0))
    assert link.targets[0][0] == pytest.approx(math.radians(25.0))
    service.set_target(1, math.radians(25.0))
    assert link.targets[1][0] == pytest.approx(math.radians(25.0))
    snapshot = service.snapshot()
    assert snapshot["motors"][1]["positionRad"] == pytest.approx(0.01)
    assert snapshot["motors"][1]["velocityRadS"] == pytest.approx(0.1)
    assert snapshot["motors"][1]["torqueNm"] == pytest.approx(0.2)
    assert snapshot["motors"][1]["targetRad"] == pytest.approx(math.radians(25.0))
    assert snapshot["motors"][1]["errorCode"] == 0
    assert snapshot["motors"][1]["canBus"] == 1 and snapshot["motors"][4]["canBus"] == 2
    assert snapshot["torqueEnabled"] and snapshot["allTorqueEnabled"]
    assert json.dumps(snapshot, allow_nan=False)


def test_detailed_motor_error_is_exposed_to_the_browser() -> None:
    link, client, service = rig()
    link.patch(3, faults=(1 << 3) | (1 << 24))

    motor = service.snapshot()["motors"][3]
    assert motor["errorCode"] == (1 << 3) | (1 << 24)
    assert motor["state"] == "ERROR 0x01000008"
    assert motor["flags"] == MOTOR_CONNECTED | MOTOR_FAULT
    assert not motor["canEnableTorque"]


def test_torque_enable_requires_feedback_from_every_motor() -> None:
    link, client, service = rig()
    link.connected[4] = False
    link.show()

    with pytest.raises(ValueError, match="unavailable IDs: 4"):
        service.enable_all()
    assert not service.torque_enabled and link.want_enable == 0
    snapshot = service.snapshot()
    assert snapshot["connectedCount"] == 11 and snapshot["motors"][4]["state"] == "NO RESPONSE"
    assert json.dumps(snapshot, allow_nan=False)


def test_individual_motor_torque_only_enables_selected_id() -> None:
    link, client, service = rig()

    service.set_motor_enabled(8, True)
    snapshot = service.snapshot()

    assert service.torque_enabled and link.want_enable == 1 << 8
    assert link.targets[8][0] == pytest.approx(0.08)
    assert snapshot["requestedTorqueCount"] == 1
    assert snapshot["motors"][8]["torqueRequested"] is True
    assert snapshot["motors"][7]["torqueRequested"] is False

    service.set_motor_enabled(8, False)
    assert not service.torque_enabled and link.want_enable == 0


def test_pending_motors_track_live_pose_during_staggered_enable() -> None:
    link, client, service = rig()
    service.enable_all()

    positions = [i * 0.01 for i in range(12)]
    positions[0], positions[1] = 0.25, 0.35
    link.show(positions, active=True, rearm=False)
    link.patch(1, mode=0)  # still waiting for its turn
    service.snapshot()

    # A motor already in Run keeps the target captured when it was enabled.
    assert link.targets[0][0] == pytest.approx(0.0)
    # A motor still waiting for its turn follows the latest passive pose.
    assert link.targets[1][0] == pytest.approx(0.35)


def test_torque_enable_requires_both_motor_buses() -> None:
    link, client, service = rig()
    link.bus_off[1] = True
    link.show()

    with pytest.raises(ValueError, match="CAN2"):
        service.enable_all()
    assert not service.torque_enabled and link.want_enable == 0
    snapshot = service.snapshot()
    assert snapshot["safetyState"] == "WAITING FOR MOTORS" and not snapshot["canEnableTorque"]
    assert [bus["healthy"] for bus in snapshot["buses"]] == [True, False, True]


def test_firmware_without_mit_refuses_torque_and_says_so() -> None:
    link, client, service = rig(allow_mit=False)

    with pytest.raises(ValueError, match="MAIN1_ALLOW_MIT"):
        service.enable_all()
    with pytest.raises(ValueError, match="MAIN1_ALLOW_MIT"):
        service.set_motor_enabled(0, True)
    snapshot = service.snapshot()
    assert link.want_enable == 0 and not service.torque_enabled
    assert snapshot["safetyState"] == "FIRMWARE TORQUE LOCKED"
    assert snapshot["firmwareAllowsTorque"] is False and not snapshot["canEnableTorque"]
    assert not any(motor["canEnableTorque"] for motor in snapshot["motors"])


def test_stale_link_blocks_torque() -> None:
    link, client, service = rig()
    link.stale, link.last_state_ns = True, 1

    with pytest.raises(ValueError, match="no data from the STM"):
        service.enable_all()
    snapshot = service.snapshot()
    assert snapshot["safetyState"] == "NO DATA" and not snapshot["connected"]
    assert not snapshot["canEnableTorque"]


def test_torque_enable_rejects_a_motor_outside_joint_limits() -> None:
    positions = [0.0] * 12
    positions[1] = 2.5  # thigh limit is 3*pi/4 = 2.356
    link, client, service = rig(positions=positions)

    assert service.unavailable_motor_ids() == [1]
    with pytest.raises(ValueError, match="unavailable IDs: 1"):
        service.enable_all()
    assert not service.torque_enabled


def test_gui_target_limits_match_firmware_joint_limits() -> None:
    link, client, service = rig()
    service.enable_all()

    service.set_target(0, math.radians(200.0))
    service.set_target(1, math.radians(200.0))
    service.set_target(2, math.radians(-200.0))

    assert link.targets[0][0] == pytest.approx(math.pi)
    assert link.targets[1][0] == pytest.approx(3.0 * math.pi / 4.0)
    assert link.targets[2][0] == pytest.approx(-3.0 * math.pi / 4.0)


def test_global_mit_gains_update_enabled_motors() -> None:
    link, client, service = rig()
    service.set_motor_enabled(5, True)

    service.handle_message({"type": "gains", "kp": 40.0, "kd": 1.0})

    assert link.targets[5][2:4] == pytest.approx((40.0, 1.0))
    assert service.snapshot()["gains"] == {"kp": 40.0, "kd": 1.0}


def test_zero_all_targets_updates_every_target_and_enabled_motor() -> None:
    link, client, service = rig()
    service.set_motor_enabled(5, True)
    service.set_target(5, 0.4)
    service.set_target(6, 0.3)

    service.handle_message({"type": "zeroTargets"})

    assert all(row[0] == 0.0 for row in link.targets)
    assert link.want_enable == 1 << 5


@pytest.mark.parametrize(
    ("kp", "kd"),
    [(-1.0, 1.0), (501.0, 1.0), (40.0, -0.1), (40.0, 5.1)],
)
def test_global_mit_gains_reject_out_of_range_values(kp: float, kd: float) -> None:
    link, client, service = rig()

    with pytest.raises(ValueError, match="gains"):
        service.handle_message({"type": "gains", "kp": kp, "kd": kd})


def test_last_browser_disconnect_holds_instead_of_cutting_torque() -> None:
    link, client, service = rig()
    service.register_browser()
    service.enable_all()
    service.unregister_browser()

    assert link.want_enable == ALL and link.want_hold
    assert service.torque_enabled
    service.disable_all()
    assert link.want_enable == 0 and link.want_release and not link.want_hold


def test_firmware_disarm_forces_web_request_off_after_active() -> None:
    link, client, service = rig()
    service.enable_all()

    link.show(active=True, rearm=False)
    assert service.snapshot()["torqueEnabled"] is True
    assert service.torque_enabled

    # The STM dropped every motor by itself (fault, bus-off or host timeout).
    link.show(active=False, rearm=True)
    snapshot = service.snapshot()
    assert snapshot["torqueEnabled"] is False
    assert snapshot["torqueRequested"] is False
    assert snapshot["safetyState"] == "READY / TORQUE OFF"
    assert link.want_enable == 0
    assert not service.torque_enabled


def test_emergency_stop_latches_the_link_stop_flag_until_explicit_enable() -> None:
    link, client, service = rig()
    service.enable_all()
    service.handle_message({"type": "emergencyStop"})
    assert link.stop_flag and link.want_enable == 0 and not service.torque_enabled
    assert service.snapshot()["emergencyStop"] is True
    service.set_target(0, 0.1)
    assert link.stop_flag and link.want_enable == 0
    service.enable_all()
    assert not link.stop_flag and link.want_enable == ALL


def test_power_board_and_buses_reach_the_browser_and_health() -> None:
    link, client, service = rig()
    snapshot = service.snapshot()
    power = snapshot["power"]
    assert power["connected"] and power["batteryVoltageV"] == pytest.approx(24.0)
    assert power["motorVoltageV"] == pytest.approx(23.9)
    assert power["outputs"] == {"12V": True, "softStart": False, "VMBUS": True, "24V": False}
    assert set(power["branchCurrentA"]) == {"AL", "AR", "LL", "LR"}
    assert len(power["frames"]) == 6 and len(power["params"]) == 9
    assert [bus["name"] for bus in snapshot["buses"]] == ["can1", "can2", "can3"]
    assert snapshot["stats"]["stmLoopMaxUs"] == 300

    app = create_app(client)
    endpoint = next(route.endpoint for route in app.routes if route.path == "/health")
    health = json.loads(asyncio.run(endpoint()).body)
    assert health["motorsConnected"] == 12 and health["imuConnected"]
    assert health["powerConnected"] and health["batteryVoltageV"] == pytest.approx(24.0)
    assert health["canBuses"] == {"can1": True, "can2": True, "can3": True}
    assert health["torqueEnabled"] is False and health["firmwareAllowsTorque"] is True

    link.power_present = False
    link.show()
    snapshot = service.snapshot()
    assert not snapshot["power"]["connected"] and snapshot["power"]["batteryVoltageV"] is None
    assert json.dumps(snapshot, allow_nan=False)
