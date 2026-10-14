from __future__ import annotations
import asyncio
import io
import threading
import time
import struct
from dataclasses import replace

import pytest
from pochi_client import PochiClient, MotorCommand, COMMAND_ENABLE, CONTROL_MIT, encode_state, decode_command
from pochi_client.control_wire import encode_request, decode_request, encode_control_state, decode_control_state, state_snapshot, REQUEST
from pochi_hardware.web.server import WebControlService, CONTROL_TIMEOUT_S
from test_client import fake_state
from test_web_server import FakeClient
from async_csv import AsyncCsvWriter
from run_standup_hardware import Link


class TraceClient(FakeClient):
    control_timeout_latched = False
    def reset_control_timeout(self): self.control_timeout_latched = False

    def take_control_echoes(self): return []

    def set_all_mit(self, commands):
        super().set_all_mit(commands)
        for command in commands:
            self.commands[command.motor_id]["enable"] = bool(command.flags & COMMAND_ENABLE)

    def set_control_deadline(self, deadline):
        self.deadline = deadline

    def set_control_mit(self, commands, **trace):
        self.trace = trace
        self.set_all_mit(commands)
        return 1

    def trace_current_commands(self, **trace):
        self.trace = trace
        return 2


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


def test_state_crc_and_timing_and_invalid_ids():
    raw = encode_state(fake_state(4, 3))
    wire = encode_control_state(raw, 90, dict(sequence=8, created_ns=10, received_ns=20, udp_sent_ns=30, echo_ns=40), server_sent_ns=100)
    state, trace = decode_control_state(wire, received_ns=120)
    assert len(wire) == 968
    assert trace == dict(sequence=8, created_ns=10, received_ns=20, udp_sent_ns=30, echo_ns=40, state_rx_ns=90, server_sent_ns=100, policy_received_ns=120)
    snapshot = state_snapshot(state, trace)
    assert snapshot["connectedCount"] == 12 and snapshot["motors"][3]["commandSequence"] == 3
    assert snapshot["imu"]["connected"]
    bad = bytearray(wire); bad[-1] ^= 1
    with pytest.raises(ValueError):
        decode_control_state(bad)
    motors = list(state.motors); motors[0] = replace(motors[0], motor_id=1)
    with pytest.raises(ValueError):
        state_snapshot(replace(state, motors=motors), trace)


def test_targets_validate_all_before_mutation_and_preserve_disabled():
    client = TraceClient(); service = WebControlService(client)
    service.set_targets([1.]*12)
    before = dict(client.commands)
    with pytest.raises(ValueError):
        service.set_targets([float("nan")]+[0.]*11)
    assert client.commands == before
    assert not any(c["enable"] for c in client.commands.values())
    service.enable_all()
    service.set_motor_enabled(3, False)
    service.handle_control_frame(encode_request(5, [.1]*12, created_ns=1))
    assert len(client.commands) == 12 and not client.commands[3]["enable"]
    assert all(client.commands[i]["enable"] for i in range(12) if i != 3)
    assert client.trace["sequence"] == 5


def test_control_ownership_stops_with_gui_present_and_blocks_gui_writers():
    client = TraceClient(); service = WebControlService(client); owner = object()
    service.register_browser(); service.acquire_control(owner)
    with pytest.raises(ValueError): service.acquire_control(object())
    with pytest.raises(ValueError): service.handle_message(dict(type="torque", enabled=True))
    service.handle_message(dict(type="torque", enabled=True), controller=True)
    service.release_control(owner)
    assert client.disabled and not service.torque_enabled and service.browser_count == 1
    assert client.deadline is None


def test_gui_stop_available_and_binary_targets_never_rearm():
    client = TraceClient(); service = WebControlService(client); service.acquire_control(object())
    service.handle_message(dict(type="torque", enabled=True), controller=True)
    service.handle_message(dict(type="torque", enabled=False))
    service.handle_control_frame(encode_request(1, [0.]*12))
    assert not service.torque_enabled and not any(c["enable"] for c in client.commands.values())
    service.handle_message(dict(type="emergencyStop"))
    assert client.stopped


def test_timeout_disables_and_arm_heartbeat_extends_deadline():
    client = TraceClient(); service = WebControlService(client); service.acquire_control(object())
    service.enable_all(); service.control_received_at = time.monotonic() - CONTROL_TIMEOUT_S - .01
    service.check_control_timeout()
    assert client.disabled and not service.torque_enabled
    service.handle_message(dict(type="controlHeartbeat"), controller=True)
    assert client.deadline > time.monotonic_ns()


def test_probe_refuses_enabled_commands():
    client = PochiClient()
    client.set_mit(0, position_rad=0, velocity_rad_s=0, kp=1, kd=1, torque_nm=0)
    with pytest.raises(ValueError): client.trace_current_commands(1, 2, 3)
    fake = TraceClient(); service = WebControlService(fake); service.enable_all()
    with pytest.raises(ValueError): service.handle_control_frame(encode_request(1))


class CaptureSocket:
    def __init__(self): self.packets = []
    def sendto(self, packet, address): self.packets.append(packet)


def test_batch_udp_and_first_echo_trace_and_sender_timeout():
    client = PochiClient(); sock = CaptureSocket(); client._command_socket = sock
    commands = [MotorCommand(motor_id=i, control_mode=CONTROL_MIT, flags=COMMAND_ENABLE, position_rad=i*.01) for i in range(12)]
    rev = client.set_control_mit(commands, 42, 10, 20)
    client._send_once(); packet = decode_command(sock.packets[-1])
    assert [m.position_rad for m in packet.motors] == pytest.approx([i*.01 for i in range(12)])
    client._record_state(fake_state(1, packet.header.sequence))
    trace = client.control_trace(rev)
    assert trace["sequence"] == 42 and trace["echo_ns"] >= trace["udp_sent_ns"] > 0
    first_echo = trace["echo_ns"]
    client._send_once(); client._record_state(fake_state(2, decode_command(sock.packets[-1]).header.sequence))
    assert client.control_trace(rev)["echo_ns"] == first_echo
    client.set_control_deadline(time.monotonic_ns()-1)
    client._send_once()
    assert not any(m.flags & COMMAND_ENABLE for m in decode_command(sock.packets[-1]).motors)


def test_send_failure_has_no_successful_trace():
    class FailedSocket:
        def sendto(self, *_): raise OSError("test failure")
    client = PochiClient(); client._command_socket = FailedSocket()
    rev = client.trace_current_commands(1,2,3); client._send_once()
    assert client.control_trace(rev)["udp_sent_ns"] == 0
    assert not client._sent_revisions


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
    client = PochiClient(); sock=CaptureSocket(); client._command_socket=sock
    client.trace_current_commands(1, 2, 3); client._send_once()
    first_udp = decode_command(sock.packets[-1]).header.sequence
    client.trace_current_commands(2, 4, 5)
    client._record_state(fake_state(1, first_udp))
    history = client.take_control_echoes()
    assert len(history) == 1 and history[0]["sequence"] == 1 and history[0]["echo_ns"]
    assert not client.take_control_echoes()


def test_sender_timeout_latches_until_explicit_rearm_even_with_new_heartbeat():
    client = PochiClient(); sock=CaptureSocket(); client._command_socket=sock
    commands=[MotorCommand(motor_id=i,control_mode=CONTROL_MIT,flags=COMMAND_ENABLE) for i in range(12)]
    client.set_control_deadline(time.monotonic_ns()-1); client._send_once()
    assert client.control_timeout_latched
    client.set_control_deadline(time.monotonic_ns()+int(1e9))
    client.set_control_mit(commands, 2, 3, 4); client._send_once()
    assert not any(c.flags & COMMAND_ENABLE for c in decode_command(sock.packets[-1]).motors)
    client.reset_control_timeout(); client.set_all_mit(commands); client._send_once()
    assert all(c.flags & COMMAND_ENABLE for c in decode_command(sock.packets[-1]).motors)


def test_explicit_browser_arm_after_controller_timeout_resets_latch():
    client=TraceClient(); client.control_timeout_latched=True
    service=WebControlService(client)
    service.handle_message(dict(type="torque", enabled=True))
    assert not client.control_timeout_latched and service.torque_enabled
