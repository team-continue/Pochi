from __future__ import annotations
import asyncio
import io
import threading
import time
import struct

import pytest
from fakes import ALL, rig
from pochi_client import JointTarget, PochiClient
from pochi_client.control_wire import (
    encode_request, decode_request, encode_control_state, decode_control_state, state_snapshot,
    REQUEST, STATE_BYTES)
from pochi_client.sim_link import SimLink
from pochi_hardware.web.server import CONTROL_TIMEOUT_S
from async_csv import AsyncCsvWriter
from run_standup_hardware import Link

ON = [JointTarget()] * 12


@pytest.mark.parametrize("positions", [None, list(range(12))])
def test_wire_roundtrip_and_sizes(positions):
    frame = encode_request(123, positions, created_ns=100)
    kind, seq, stamp, values = decode_request(frame)
    assert seq == 123 and stamp == 100
    assert values == (None if positions is None else tuple(positions))
    assert len(frame) == REQUEST.size + (0 if positions is None else 48)


@pytest.mark.parametrize("frame", [b"", b"bad", encode_request(0) + b"x", b"XXXX" + encode_request(0)[4:], encode_request(0, [0]*12)[:-1]])
def test_bad_wire_rejected(frame):
    with pytest.raises(ValueError):
        decode_request(frame)


def test_nonfinite_binary_target_rejected():
    frame = encode_request(0, [0]*12)
    frame = frame[:REQUEST.size] + struct.pack("<12f", float("nan"), *([0]*11))
    with pytest.raises(ValueError):
        decode_request(frame)


def test_state_message_carries_state_targets_gains_and_timing():
    link, client, service = rig()
    state = client.latest_state()
    sent = state.received_ns + 2_000_000
    trace = dict(sequence=8, created_ns=10, received_ns=20, spi_sent_ns=30, echo_ns=40)
    wire = encode_control_state(state, trace, targets=[.5]*12, kp=14., kd=.5, server_sent_ns=sent)
    payload, decoded = decode_control_state(wire, received_ns=sent + 5)
    assert len(wire) == STATE_BYTES
    assert decoded == dict(sequence=8, created_ns=10, received_ns=20, spi_sent_ns=30, echo_ns=40,
                           state_rx_ns=state.received_ns, server_sent_ns=sent,
                           policy_received_ns=sent + 5)
    snapshot = state_snapshot(payload, decoded)
    assert snapshot["connected"] and snapshot["connectedCount"] == 12 and snapshot["canEnableTorque"]
    assert snapshot["stateAgeMs"] == pytest.approx(2.0)
    assert snapshot["stateSequence"] == state.sequence
    motor = snapshot["motors"][3]
    assert motor["id"] == 3 and motor["positionRad"] == pytest.approx(.03)
    assert motor["velocityRadS"] == pytest.approx(.1) and motor["torqueNm"] == pytest.approx(.2)
    assert motor["targetRad"] == pytest.approx(.5)
    assert (motor["commandKp"], motor["commandKd"]) == pytest.approx((14., .5))
    assert snapshot["imu"]["connected"] and snapshot["imu"]["accelerationZ"] == pytest.approx(9.80665)
    for bad in (wire[:-1], wire + b"x", b"XSTA" + wire[4:], wire[:4] + b"\x01" + wire[5:]):
        with pytest.raises(ValueError):
            decode_control_state(bad)
    # Missing feedback stays missing instead of turning into zero.
    link.patch(3, position=None, connected=False)
    payload, decoded = decode_control_state(encode_control_state(client.latest_state(), {}))
    snapshot = state_snapshot(payload, decoded)
    assert snapshot["motors"][3]["positionRad"] is None and snapshot["unavailableMotorIds"] == [3]
    assert not snapshot["canEnableTorque"]


def test_state_message_reports_a_locked_firmware():
    link, client, service = rig(allow_mit=False)
    payload, trace = decode_control_state(encode_control_state(client.latest_state(), {}))
    snapshot = state_snapshot(payload, trace)
    assert snapshot["safetyState"] == "FIRMWARE TORQUE LOCKED" and not snapshot["canEnableTorque"]


def test_targets_validate_all_before_mutation_and_preserve_disabled():
    link, client, service = rig()
    service.set_targets([1.]*12)
    before = list(link.targets)
    with pytest.raises(ValueError):
        service.set_targets([float("nan")]+[0.]*11)
    assert link.targets == before
    assert link.want_enable == 0
    service.enable_all()
    service.set_motor_enabled(3, False)
    service.handle_control_frame(encode_request(5, [.1]*12, created_ns=1))
    assert link.want_enable == ALL & ~(1 << 3)
    assert all(row[0] == pytest.approx(.1) for row in link.targets)
    assert client.control_trace(service.control_revision)["sequence"] == 5


def test_control_ownership_stops_with_gui_present_and_blocks_gui_writers():
    link, client, service = rig(); owner = object()
    service.register_browser(); service.acquire_control(owner)
    with pytest.raises(ValueError): service.acquire_control(object())
    with pytest.raises(ValueError): service.handle_message(dict(type="torque", enabled=True))
    service.handle_message(dict(type="torque", enabled=True), controller=True)
    assert link.want_enable == ALL and link.deadline_ns > time.monotonic_ns()
    # A controller that leaves freezes the targets; the torque stays on until
    # someone turns it off.
    service.release_control(owner)
    assert link.want_enable == ALL and link.want_hold and service.browser_count == 1
    assert link.deadline_ns == 0 and service.control_owner is None
    service.handle_message(dict(type="torque", enabled=False))
    assert link.want_enable == 0 and link.want_release and not service.torque_enabled


def test_gui_stop_available_and_binary_targets_never_rearm():
    link, client, service = rig(); service.acquire_control(object())
    service.handle_message(dict(type="torque", enabled=True), controller=True)
    service.handle_message(dict(type="torque", enabled=False))
    service.handle_control_frame(encode_request(1, [0.]*12))
    assert not service.torque_enabled and link.want_enable == 0
    service.handle_message(dict(type="emergencyStop"))
    assert link.stop_flag


def test_timeout_holds_and_arm_heartbeat_extends_deadline():
    link, client, service = rig(); service.acquire_control(object())
    service.enable_all(); service.control_received_at = time.monotonic() - CONTROL_TIMEOUT_S - .01
    service.check_control_timeout()
    assert link.want_enable == ALL and link.want_hold and service.torque_enabled
    service.handle_message(dict(type="controlHeartbeat"), controller=True)
    assert link.deadline_ns > time.monotonic_ns()


def test_probe_refuses_enabled_commands():
    client = PochiClient(SimLink())
    client.command(ON, [0])
    with pytest.raises(ValueError): client.trace_current_commands(1, 2, 3)
    link, client, service = rig(); service.enable_all()
    with pytest.raises(ValueError): service.handle_control_frame(encode_request(1))


def test_first_echo_trace_and_link_deadline():
    link = SimLink(); client = PochiClient(link)
    targets = [JointTarget(position_rad=i*.01) for i in range(12)]
    rev = client.command(targets, range(12), trace=dict(sequence=42, created_ns=10, received_ns=20))
    assert client.control_trace(rev)["echo_ns"] == 0  # nothing acknowledged yet
    link.step()
    state = client.latest_state()
    assert state.enabled_mask == ALL
    assert [m.position_rad for m in state.motors] == pytest.approx([i*.01 for i in range(12)])
    trace = client.control_trace(rev)
    assert trace["sequence"] == 42 and trace["created_ns"] == 10 and trace["received_ns"] == 20
    assert trace["echo_ns"] >= trace["spi_sent_ns"] > 0
    first_echo = trace["echo_ns"]
    link.step()
    assert client.control_trace(rev)["echo_ns"] == first_echo
    # The deadline is enforced by the link even if nothing calls the client again.
    client.set_control_deadline(time.monotonic_ns()-1)
    link.step()
    state = client.latest_state()
    assert client.control_timeout_latched and state.enabled_mask == ALL and state.hold
    # Frozen: new targets are ignored until the torque is turned off.
    client.command([JointTarget(position_rad=1.0)] * 12, range(12))
    link.step()
    assert [m.position_rad for m in client.latest_state().motors] == pytest.approx(
        [i*.01 for i in range(12)])
    client.disable_all()
    link.step()
    state = client.latest_state()
    assert state.enabled_mask == 0 and not state.hold


def test_async_csv_slow_disk_does_not_block_control_and_reports_drops():
    entered = threading.Event(); release = threading.Event()
    class SlowFile(io.StringIO):
        def write(self, text):
            entered.set(); release.wait(2.)
            return super().write(text)
        def close(self): self.saved = self.getvalue(); super().close()
    file = SlowFile(); writer = AsyncCsvWriter(file, capacity=2)
    writer.writerow(["first"]); assert entered.wait(1.)
    start = time.monotonic()
    for _ in range(100): writer.writerow([1,2])
    assert time.monotonic() - start < .05 and writer.dropped_rows > 0
    release.set(); writer.close()
    assert not writer.thread.is_alive() and "first" in file.saved


def test_link_reorders_can_ids_once_and_rejects_duplicates():
    class Socket:
        def __init__(self): self.frames=[]
        async def send(self, frame): self.frames.append(frame)
    async def exercise():
        link = Link("ws://localhost/control"); link.socket=Socket()
        ids=list(reversed(range(12)))
        await link.send_positions(ids, ids)
        assert len(link.socket.frames) == 1
        assert decode_request(link.socket.frames[0])[3] == tuple(range(12))
        with pytest.raises(ValueError): await link.send_positions([0]*12, [0]*12)
    asyncio.run(exercise())


def test_ack_history_survives_new_command_before_state_broadcast():
    link = SimLink(); client = PochiClient(link)
    client.trace_current_commands(1, 2, 3); link.step()
    client.trace_current_commands(2, 4, 5)
    history = client.take_control_echoes()
    assert len(history) == 1 and history[0]["sequence"] == 1 and history[0]["echo_ns"]
    assert not client.take_control_echoes()


def test_link_timeout_latches_until_explicit_rearm_even_with_new_heartbeat():
    link = SimLink(); client = PochiClient(link)
    client.set_control_deadline(time.monotonic_ns()-1); link.step()
    assert client.control_timeout_latched
    client.set_control_deadline(time.monotonic_ns()+int(1e9))
    client.command(ON, range(12), trace=dict(sequence=2, created_ns=3, received_ns=4)); link.step()
    assert client.latest_state().enabled_mask == 0
    client.reset_control_timeout(); client.command(ON, range(12)); link.step()
    assert client.latest_state().enabled_mask == ALL


def test_explicit_browser_arm_after_controller_timeout_resets_latch():
    link, client, service = rig(); link.timeout_latched_ = True
    service.handle_message(dict(type="torque", enabled=True))
    assert not client.control_timeout_latched and service.torque_enabled and link.want_enable == ALL
