from __future__ import annotations

import time

import pytest

from pochi_client import JOINTS, JOINT_BY_NAME, JointTarget, PochiClient
from pochi_client.sim_link import ALL, SimLink


def test_joint_ids_follow_foot_to_body_wiring_order() -> None:
    expected = {
        "front_left_calf": 0,
        "front_left_thigh": 1,
        "front_left_hip": 2,
        "rear_left_calf": 3,
        "rear_left_thigh": 4,
        "rear_left_hip": 5,
        "rear_right_calf": 6,
        "rear_right_thigh": 7,
        "rear_right_hip": 8,
        "front_right_calf": 9,
        "front_right_thigh": 10,
        "front_right_hip": 11,
    }
    assert {name: JOINT_BY_NAME[name].motor_id for name in expected} == expected
    assert [joint.motor_id for joint in JOINTS] == list(range(12))


def test_client_drives_the_link_thread_and_reads_state() -> None:
    link = SimLink()
    client = PochiClient(link)
    with client:
        state = client.wait_for_state(1.0)
        assert state is not None and len(state.motors) == 12 and not state.torque_active
        assert link.want_enable == 0  # Starting never enables torque.
        targets = [JointTarget()] * 12
        targets[2] = JointTarget(position_rad=0.3, kp=20.0, kd=0.5)
        client.command(targets, [JOINT_BY_NAME["front_left_hip"].motor_id])
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not client.latest_state().motors[2].running:
            time.sleep(0.005)
        state = client.latest_state()
        assert state.enabled_mask == 1 << 2 and state.motors[2].running
        assert state.motors[2].position_rad == pytest.approx(0.3)
        assert client.connected and client.stats().received_packets > 0
    assert link.want_enable == 0  # Closing turns every motor off first.


@pytest.mark.parametrize("targets, ids", [
    ([JointTarget()] * 11, []),
    ([JointTarget(position_rad=float("nan"))] + [JointTarget()] * 11, []),
    ([JointTarget(kp=float("inf"))] + [JointTarget()] * 11, []),
    ([JointTarget()] * 12, [12]),
    ([JointTarget()] * 12, [-1]),
    ([JointTarget()] * 12, [True]),
])
def test_invalid_commands_change_nothing(targets, ids) -> None:
    link = SimLink()
    client = PochiClient(link)
    client.command([JointTarget(position_rad=0.1)] * 12, [3])
    before = (list(link.targets), link.want_enable)
    with pytest.raises(ValueError):
        client.command(targets, ids)
    assert (list(link.targets), link.want_enable) == before


def test_emergency_stop_latches_until_cleared() -> None:
    link = SimLink()
    client = PochiClient(link)
    targets = [JointTarget()] * 12
    client.command(targets, range(12))
    link.step()
    assert client.latest_state().enabled_mask == ALL
    client.emergency_stop()
    link.step()
    assert link.stop_flag and client.latest_state().enabled_mask == 0
    client.command(targets, range(12))
    link.step()
    assert client.enable_mask == 0 and client.latest_state().enabled_mask == 0
    client.clear_emergency_stop()
    client.command(targets, range(12))
    link.step()
    assert client.latest_state().enabled_mask == ALL


def test_state_is_not_connected_until_a_frame_arrives_and_goes_stale() -> None:
    link = SimLink()
    client = PochiClient(link, state_timeout=0.05)
    assert client.latest_state() is None and not client.connected
    link.step()
    assert client.connected
    time.sleep(0.08)
    assert not client.connected
