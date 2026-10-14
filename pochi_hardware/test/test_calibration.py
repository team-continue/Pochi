from dataclasses import replace
import json
import math
import time
import pytest
from pochi_client import PochiClient, STATE_CAN_READY, STATE_TORQUE_ACTIVE, decode_state, decode_command, encode_state
from pochi_client.calibration import load_calibration, save_calibration, validate_offsets
from pochi_hardware.web.server import WebControlService, create_app
from pochi_hardware.web.calibration import SAMPLE_COUNT, RATE_RAD_S
from test_client import fake_state

def feedback(client, positions=None, *, active=False, seq=1):
    state = fake_state(seq, 0)
    state.header.flags = STATE_CAN_READY | (STATE_TORQUE_ACTIVE if active else 0)
    for m in state.motors:
        m.flags = 7 | (8 if active else 0)
        m.status = 2 if active else 0
        m.velocity_rad_s = 0. if active else math.nan
        m.position_rad = (positions or [0.]*12)[m.motor_id]
        m.command_position_rad = m.position_rad
    client._record_state(state, encode_state(state))
    return state

def session(tmp_path, positions=None):
    client = PochiClient(calibration_path=tmp_path/'joint_zero.json')
    feedback(client, positions)
    service = WebControlService(client, kp=40., kd=1.)
    owner = object()
    service.calibration.start(owner, True)
    return client, service, owner

@pytest.mark.parametrize('bad', [[0.]*11, [True]+[0.]*11, [math.nan]+[0.]*11, [math.inf]+[0.]*11, [1.]+[0.]*11])
def test_storage_rejects_invalid_offsets(bad):
    with pytest.raises(ValueError): validate_offsets(bad)

def test_persistence_reference_validation_and_backup(tmp_path):
    path = tmp_path/'zero.json'
    assert load_calibration(path) == ((0.,)*12, None)
    stamp = save_calibration(path, [.02]*12, measured_samples=30)
    assert load_calibration(path) == ((.02,)*12, stamp)
    save_calibration(path, [.03]*12, measured_samples=30)
    assert len(list(tmp_path.glob('*.bak'))) == 1
    data = json.loads(path.read_text()); data['reference_signature'] = 'different firmware'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='reference'): load_calibration(path)

def test_json_binary_feedback_and_command_transform(tmp_path):
    path = tmp_path/'zero.json'
    save_calibration(path, [.1]*12, measured_samples=30)
    client = PochiClient(calibration_path=path)
    raw = feedback(client, [.3]*12)
    corrected = client.latest_state()
    assert corrected.motors[0].position_rad == pytest.approx(.2)
    assert corrected.motors[0].command_position_rad == pytest.approx(.2)
    assert raw.motors[0].position_rad == .3
    binary, received = client.latest_state_frame()
    decoded = decode_state(binary)
    assert decoded.header.sequence == raw.header.sequence
    assert decoded.header.timestamp_us == raw.header.timestamp_us
    assert decoded.motors[0].position_rad == pytest.approx(.2)
    assert decoded.motors[0].command_position_rad == pytest.approx(.2)
    assert client.wait_for_state(0).motors[0].position_rad == pytest.approx(.2)
    assert received > 0
    class Socket:
        def sendto(self, packet, address): self.packet = packet
    sock = Socket(); client._command_socket = sock
    service = WebControlService(client)
    service.enable_all(); client._send_once()
    assert decode_command(sock.packet).motors[0].position_rad == pytest.approx(.3)
    service.set_target(0, .4)
    for _ in range(2):
        client._send_once()
        assert decode_command(sock.packet).motors[0].position_rad == pytest.approx(.5)
    assert client._commands[0].position_rad == .4
    client.disable_all(); client._send_once()
    assert not any(m.flags & 1 for m in decode_command(sock.packet).motors)

@pytest.mark.parametrize('problem', ['active', 'pending', 'stale', 'missing', 'fault', 'requested'])
def test_save_requires_fresh_all_motor_off_ack(tmp_path, problem):
    client = PochiClient(calibration_path=tmp_path/'zero.json')
    state = feedback(client, active=problem=='active')
    if problem == 'pending': state.motors[0].flags |= 128
    if problem == 'stale': state.motors[0].last_rx_age_us = 300000
    if problem == 'missing': state.motors.pop()
    if problem == 'fault': state.motors[0].error_code = 8
    if problem == 'requested': client.set_mit(0, position_rad=0, velocity_rad_s=0, kp=14, kd=.5, torque_nm=0)
    with pytest.raises(ValueError): client.save_joint_zero([.01]*12, measured_samples=30)
    assert not (tmp_path/'zero.json').exists()

def test_start_hold_then_slew_and_pd_bound(tmp_path):
    client, service, owner = session(tmp_path, [.4]*12)
    cal = service.calibration
    assert service._targets[0] == .4 and service.kp == 14 and service.kd == .5
    cal.tick(); assert cal.phase == 'arming'
    feedback(client, [.4]*12, active=True)
    cal.tick(); assert cal.phase == 'extending'
    cal.last_tick = time.monotonic()-.02
    cal.tick()
    assert .4 - RATE_RAD_S*.03 <= service._targets[0] < .4
    feedback(client, [.1]*12, active=True)
    cal.tick()
    assert abs(14*(service._targets[0]-.1)) <= 3.000001
    service.disable_all()
    assert (service.kp, service.kd) == (40, 1) and cal.phase == 'stopped'

def adjusting(tmp_path, measured=.01):
    client, service, owner = session(tmp_path)
    feedback(client, [measured]*12, active=True)
    service.calibration.tick(); service.calibration.tick()
    assert service.calibration.phase == 'adjusting'
    return client, service, owner

def test_nudge_ownership_limits_and_control_exclusion(tmp_path):
    client, service, owner = adjusting(tmp_path)
    cal = service.calibration
    with pytest.raises(ValueError): cal.nudge(object(), 0, 1, .5)
    for _ in range(15): cal.nudge(owner, 0, 1, 1)
    assert math.degrees(cal.trims[0]) == pytest.approx(15)
    with pytest.raises(ValueError): cal.nudge(owner, 0, 1, .1)
    for value in [math.nan, True, 5]:
        with pytest.raises(ValueError): cal.nudge(owner, 0, 1, value)
    with pytest.raises(ValueError): service.acquire_control(object())
    with pytest.raises(ValueError): service.handle_message({'type':'gains', 'kp':140, 'kd':1.5}, browser=owner)
    with pytest.raises(ValueError): service.handle_message({'type':'zeroTargets'}, browser=owner)
    service.handle_message({'type':'motorTorque', 'motorId':0, 'enabled':False}, browser=owner)
    assert not service.torque_enabled and not cal.active

@pytest.mark.parametrize('problem', ['heartbeat', 'sender', 'motor', 'fault', 'stale'])
def test_failure_stops_all_and_requires_explicit_start(tmp_path, problem):
    client, service, owner = adjusting(tmp_path)
    cal = service.calibration
    if problem == 'heartbeat': cal.last_heartbeat -= 2
    if problem == 'sender': client._control_timeout_latched = True
    if problem == 'motor': client._latest_state.motors[0].status = 0
    if problem == 'fault': client._latest_state.motors[0].error_code = 8
    if problem == 'stale': client._latest_state.motors[0].last_rx_age_us = 300000
    cal.tick()
    assert cal.phase == 'error' and not service.torque_enabled
    assert not any(c.flags & 1 for c in client._commands)
    cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'error' and not service.torque_enabled

def test_sender_watchdog_independent_of_api_loop(tmp_path):
    client, service, owner = adjusting(tmp_path)
    class Socket:
        def sendto(self, packet, address): self.packet = packet
    sock = Socket(); client._command_socket = sock
    client.set_control_deadline(time.monotonic_ns()-1)
    client._send_once()
    assert client.control_timeout_latched
    assert not any(m.flags & 1 for m in decode_command(sock.packet).motors)

def capture_all(client, service, owner, measured=.01):
    cal = service.calibration; cal.capture(owner)
    for seq in range(10, 10+SAMPLE_COUNT):
        feedback(client, [measured]*12, active=True, seq=seq)
        cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'saving' and not service.torque_enabled

def test_measured_save_waits_off_then_roundtrips_restart(tmp_path):
    client, service, owner = adjusting(tmp_path)
    cal = service.calibration
    capture_all(client, service, owner)
    assert not client.calibration_path.exists()
    cal.tick(); assert cal.phase == 'saving'  # Still active in feedback.
    feedback(client, [.01]*12)
    cal.tick()
    assert cal.phase == 'saved'
    assert client.zero_offsets == pytest.approx([.01]*12)
    assert client.latest_state().motors[0].position_rad == pytest.approx(0)
    assert PochiClient(calibration_path=client.calibration_path).zero_offsets == pytest.approx([.01]*12)
    assert service._targets[0] == 0 and (service.kp, service.kd) == (40, 1)
    assert json.loads(client.calibration_path.read_text())['measured_samples'] == SAMPLE_COUNT

def test_repeated_calibration_accumulates_existing_offset(tmp_path):
    client, service, owner = adjusting(tmp_path)
    capture_all(client, service, owner); feedback(client, [.01]*12); service.calibration.tick()
    service.calibration.start(owner, True)
    feedback(client, [.015]*12, active=True)
    service.calibration.tick(); service.calibration.tick()
    capture_all(client, service, owner, measured=.015)
    feedback(client, [.015]*12); service.calibration.tick()
    assert client.zero_offsets == pytest.approx([.015]*12)

def test_duplicate_samples_movement_and_cancel_do_not_save(tmp_path):
    client, service, owner = adjusting(tmp_path)
    cal = service.calibration; cal.capture(owner)
    for _ in range(40): cal.tick()
    assert len(cal.samples) == 1
    client._latest_state.motors[0].velocity_rad_s = .5
    cal.tick(); assert len(cal.samples) == 0
    client._latest_state.motors[0].velocity_rad_s = 0
    cal.phase = 'adjusting'
    capture_all(client, service, owner)
    service.disable_all(); feedback(client); cal.tick()
    assert not client.calibration_path.exists() and cal.phase == 'stopped'

def test_start_requires_support_fresh_ready_motors_and_exclusive_owner(tmp_path):
    client = PochiClient(calibration_path=tmp_path/'zero.json')
    service = WebControlService(client)
    with pytest.raises(ValueError): service.calibration.start(object(), True)
    feedback(client)
    with pytest.raises(ValueError): service.calibration.start(object(), False)
    service.control_owner = object()
    with pytest.raises(ValueError): service.calibration.start(object(), True)
    service.control_owner = None; client._latest_state.header.flags = 0
    with pytest.raises(ValueError): service.calibration.start(object(), True)
    assert not service.torque_enabled


def test_owner_websocket_disconnect_stops_even_with_another_browser(tmp_path):
    import asyncio
    from fastapi import WebSocketDisconnect
    client = PochiClient(calibration_path=tmp_path/'zero.json')
    feedback(client)
    app = create_app(client)
    service = app.state.control_service
    service.register_browser()  # Another browser remains connected.
    class Browser:
        async def accept(self): pass
        async def receive_json(self):
            if service.calibration.active: raise WebSocketDisconnect()
            return {'type':'calibrationStart', 'bodySupported':True}
        async def send_json(self, data): pass
    endpoint = next(route.endpoint for route in app.routes if route.path == '/ws')
    asyncio.run(endpoint(Browser()))
    assert service.browser_count == 1
    assert service.calibration.phase == 'stopped'
    assert not service.torque_enabled
    assert not any(c.flags & 1 for c in client._commands)


def test_passive_encoder_start_and_staggered_arm_wait_for_run_velocity(tmp_path):
    client, service, owner = session(tmp_path, [.4]*12)
    cal=service.calibration
    assert all(math.isnan(m.velocity_rad_s) for m in client.latest_state().motors)
    cal.tick()
    assert cal.phase == 'arming' and service.torque_enabled
    # Partial arming has valid motion data only for the motors already in RUN.
    state=client._latest_state
    state.motors[0].status=2; state.motors[0].flags |= 8; state.motors[0].velocity_rad_s=0
    cal.tick()
    assert cal.phase == 'arming'
    assert all(value == .4 for value in service._targets.values())
    feedback(client, [.4]*12, active=True)
    client._latest_state.motors[6].velocity_rad_s=math.nan
    cal.tick()
    assert cal.phase == 'arming' and service._targets[6] == .4
    client._latest_state.motors[6].velocity_rad_s=0
    cal.tick()
    assert cal.phase == 'extending'

def test_active_missing_velocity_stops_instead_of_assuming_zero(tmp_path):
    client, service, owner=adjusting(tmp_path)
    client._latest_state.motors[6].velocity_rad_s=math.nan
    service.calibration.tick()
    assert service.calibration.phase == 'error' and not service.torque_enabled
    assert 'CAN 6 (rear_right_calf)' in service.calibration.error
    assert 'velocity unavailable' in service.calibration.error

@pytest.mark.parametrize('problem', ['fault','age','position'])
def test_passive_start_still_rejects_bad_encoder_with_motor_details(tmp_path, problem):
    client=PochiClient(calibration_path=tmp_path/'zero.json')
    state=feedback(client)
    motor=state.motors[3]
    if problem == 'fault': motor.error_code=8
    if problem == 'age': motor.last_rx_age_us=300000
    if problem == 'position': motor.position_rad=math.nan
    service=WebControlService(client)
    with pytest.raises(ValueError,match='CAN 3 \\(rear_left_calf\\)') as error:
        service.calibration.start(object(),True)
    if problem == 'fault': assert '0x00000008' in str(error.value)
    if problem == 'age': assert '300.0 ms' in str(error.value)
    if problem == 'position': assert 'position unavailable' in str(error.value)
    assert not service.torque_enabled


def test_extension_unlocks_adjustment_despite_static_tracking_error(tmp_path):
    client,service,owner=session(tmp_path)
    feedback(client,[math.radians(3)]*12,active=True)
    service.calibration.tick(); service.calibration.tick()
    assert service.calibration.phase == 'adjusting'
    service.calibration.nudge(owner,2,1,.1)
    assert math.degrees(service.calibration.trims[2]) == pytest.approx(.1)

def test_stationary_measured_window_accepts_noisy_velocity_and_static_deflection(tmp_path):
    client,service,owner=session(tmp_path)
    feedback(client,[.05]*12,active=True)
    cal=service.calibration; cal.tick(); cal.tick()
    client._latest_state.motors[2].velocity_rad_s=.1
    cal.capture(owner)
    for seq in range(10,10+SAMPLE_COUNT):
        feedback(client,[.05+(.0002 if seq%2 else -.0002)]*12,active=True,seq=seq)
        for m in client._latest_state.motors: m.velocity_rad_s=.1 if seq%2 else -.1
        cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'saving'
    feedback(client,[.05]*12); cal.tick()
    assert client.zero_offsets == pytest.approx([.05]*12)

def test_slow_position_drift_prevents_saving_even_with_low_velocity(tmp_path):
    client,service,owner=adjusting(tmp_path)
    cal=service.calibration; cal.capture(owner)
    for seq in range(10,70):
        feedback(client,[math.radians(.05*(seq-10))]*12,active=True,seq=seq)
        for m in client._latest_state.motors: m.velocity_rad_s=.05
        cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'capturing' and len(cal.samples)<SAMPLE_COUNT
    assert not client.calibration_path.exists()

def test_capture_waits_for_command_ramp_after_arrow_press(tmp_path):
    client,service,owner=adjusting(tmp_path)
    cal=service.calibration; cal.nudge(owner,0,1,1)
    with pytest.raises(ValueError,match='target movement'): cal.capture(owner)

def test_unreceived_encoder_sentinel_has_clear_message(tmp_path):
    client=PochiClient(calibration_path=tmp_path/'zero.json')
    feedback(client); client._latest_state.motors[0].last_rx_age_us=0xffffffff
    with pytest.raises(ValueError,match='CAN 0 .*encoder feedback not yet received') as error:
        WebControlService(client).calibration.positions(require_velocity=False)
    assert '4294967' not in str(error.value)
