import asyncio
import json
import math
import time
import pytest
from fakes import ALL, rig
from pochi_client import JointTarget, PochiClient
from pochi_client.calibration import load_calibration, save_calibration, validate_offsets
from pochi_client.control_wire import decode_control_state, encode_control_state
from pochi_hardware.web.server import WebControlService, create_app
from pochi_hardware.web.calibration import SAMPLE_COUNT, RATE_RAD_S


def feedback(link, positions=None, *, active=False, seq=None):
    """Raw joint angles as the firmware reports them; velocity only while driven."""
    link.show(positions or [0.]*12, active=active, seq=seq)


def bench(tmp_path, positions=None, **options):
    return rig(calibration_path=tmp_path/'joint_zero.json', positions=positions or [0.]*12,
               passive=True, **options)


def session(tmp_path, positions=None):
    link, client, service = bench(tmp_path, positions, kp=40., kd=1.)
    owner = object()
    service.calibration.start(owner, True)
    return link, client, service, owner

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

def test_offsets_apply_to_feedback_api_and_commands(tmp_path):
    path = tmp_path/'zero.json'
    save_calibration(path, [.1]*12, measured_samples=30)
    link, client, service = rig(calibration_path=path, positions=[.3]*12, passive=True)
    assert link.offsets == pytest.approx([.1]*12)
    state = client.latest_state()
    assert state.motors[0].position_rad == pytest.approx(.2)
    payload, _ = decode_control_state(encode_control_state(state, {}))
    assert payload['motors'][0]['position'] == pytest.approx(.2)
    assert service.snapshot()['motors'][0]['positionRad'] == pytest.approx(.2)
    # Targets stay in calibrated joint angles; the link adds the offset on the way out.
    service.enable_all(); link.step()
    assert link.targets[0][0] == pytest.approx(.2) and link.positions[0] == pytest.approx(.3)
    service.set_target(0, .4); link.step()
    assert link.targets[0][0] == pytest.approx(.4) and link.positions[0] == pytest.approx(.5)
    assert client.latest_state().motors[0].position_rad == pytest.approx(.4)
    client.disable_all(); link.step()
    assert client.latest_state().enabled_mask == 0

@pytest.mark.parametrize('problem', ['active', 'pending', 'stale', 'missing', 'fault', 'requested', 'no link'])
def test_save_requires_fresh_all_motor_off_ack(tmp_path, problem):
    link, client, service = bench(tmp_path)
    if problem == 'active': feedback(link, active=True)
    if problem == 'pending': link.patch(0, selected=True)
    if problem == 'stale': link.patch(0, age_ms=300.)
    if problem == 'missing': link.patch(None, motors=link.latest()['motors'][:-1])
    if problem == 'fault': link.patch(0, faults=8)
    if problem == 'requested': client.command([JointTarget()]*12, [0])
    if problem == 'no link': link.stale, link.last_state_ns = True, 1
    with pytest.raises(ValueError): client.save_joint_zero([.01]*12, measured_samples=30)
    assert not (tmp_path/'joint_zero.json').exists()
    assert link.offsets == pytest.approx([0.]*12)

def test_start_hold_then_slew_and_pd_bound(tmp_path):
    link, client, service, owner = session(tmp_path, [.4]*12)
    cal = service.calibration
    assert service._targets[0] == .4 and service.kp == 14 and service.kd == .5
    assert link.want_enable == ALL and link.targets[0][2:4] == (14., .5)
    cal.tick(); assert cal.phase == 'arming'
    feedback(link, [.4]*12, active=True)
    cal.tick(); assert cal.phase == 'extending'
    cal.last_tick = time.monotonic()-.02
    cal.tick()
    assert .4 - RATE_RAD_S*.03 <= service._targets[0] < .4
    assert link.targets[0][0] == service._targets[0]
    feedback(link, [.1]*12, active=True)
    cal.tick()
    assert abs(14*(service._targets[0]-.1)) <= 3.000001
    service.disable_all()
    assert (service.kp, service.kd) == (40, 1) and cal.phase == 'stopped'
    assert link.want_enable == 0

def adjusting(tmp_path, measured=.01):
    link, client, service, owner = session(tmp_path)
    feedback(link, [measured]*12, active=True)
    service.calibration.tick(); service.calibration.tick()
    assert service.calibration.phase == 'adjusting'
    return link, client, service, owner

def test_nudge_ownership_limits_and_control_exclusion(tmp_path):
    link, client, service, owner = adjusting(tmp_path)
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
    assert not service.torque_enabled and not cal.active and link.want_enable == 0

@pytest.mark.parametrize('problem', ['heartbeat', 'link deadline', 'motor', 'fault', 'stale', 'bus'])
def test_failure_stops_all_and_requires_explicit_start(tmp_path, problem):
    link, client, service, owner = adjusting(tmp_path)
    cal = service.calibration
    if problem == 'heartbeat': cal.last_heartbeat -= 2
    if problem == 'link deadline': link.timeout_latched_ = True
    if problem == 'motor': link.patch(0, mode=0)
    if problem == 'fault': link.patch(0, faults=8)
    if problem == 'stale': link.patch(0, age_ms=300.)
    if problem == 'bus': feedback(link, [.01]*12)  # the STM dropped every motor
    cal.tick()
    assert cal.phase == 'error' and not service.torque_enabled
    assert link.want_enable == 0
    cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'error' and not service.torque_enabled

def test_link_watchdog_independent_of_api_loop(tmp_path):
    link, client, service, owner = adjusting(tmp_path)
    assert link.want_enable == ALL
    client.set_control_deadline(time.monotonic_ns()-1)
    link.step()
    # The watchdog freezes the targets; it no longer cuts the torque.
    state = client.latest_state()
    assert client.control_timeout_latched and link.want_enable == ALL
    assert state.hold and state.enabled_mask == ALL

def capture_all(link, service, owner, measured=.01):
    cal = service.calibration; cal.capture(owner)
    for seq in range(10, 10+SAMPLE_COUNT):
        feedback(link, [measured]*12, active=True, seq=seq)
        cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'saving' and not service.torque_enabled

def test_measured_save_waits_off_then_roundtrips_restart(tmp_path):
    link, client, service, owner = adjusting(tmp_path)
    cal = service.calibration
    capture_all(link, service, owner)
    assert not client.calibration_path.exists()
    cal.tick(); assert cal.phase == 'saving'  # Still active in feedback.
    feedback(link, [.01]*12)
    cal.tick()
    assert cal.phase == 'saved'
    assert client.zero_offsets == pytest.approx([.01]*12)
    assert link.offsets == pytest.approx([.01]*12)
    feedback(link, [.01]*12)  # the next frame is decoded with the new offsets
    assert client.latest_state().motors[0].position_rad == pytest.approx(0)
    assert PochiClient(calibration_path=client.calibration_path).zero_offsets == pytest.approx([.01]*12)
    assert service._targets[0] == 0 and (service.kp, service.kd) == (40, 1)
    assert json.loads(client.calibration_path.read_text())['measured_samples'] == SAMPLE_COUNT

def test_repeated_calibration_accumulates_existing_offset(tmp_path):
    link, client, service, owner = adjusting(tmp_path)
    capture_all(link, service, owner); feedback(link, [.01]*12); service.calibration.tick()
    feedback(link, [.01]*12)
    service.calibration.start(owner, True)
    feedback(link, [.015]*12, active=True)
    service.calibration.tick(); service.calibration.tick()
    capture_all(link, service, owner, measured=.015)
    feedback(link, [.015]*12); service.calibration.tick()
    assert client.zero_offsets == pytest.approx([.015]*12)

def test_duplicate_samples_movement_and_cancel_do_not_save(tmp_path):
    link, client, service, owner = adjusting(tmp_path)
    cal = service.calibration; cal.capture(owner)
    for _ in range(40): cal.tick()
    assert len(cal.samples) == 1
    link.patch(0, velocity=.5)
    cal.tick(); assert len(cal.samples) == 0
    link.patch(0, velocity=0.)
    cal.phase = 'adjusting'
    capture_all(link, service, owner)
    service.disable_all(); feedback(link); cal.tick()
    assert not client.calibration_path.exists() and cal.phase == 'stopped'

def test_start_requires_support_fresh_ready_motors_and_exclusive_owner(tmp_path):
    link, client, service = bench(tmp_path)
    link._wire = None  # nothing received yet
    with pytest.raises(ValueError): service.calibration.start(object(), True)
    feedback(link)
    with pytest.raises(ValueError): service.calibration.start(object(), False)
    service.control_owner = object()
    with pytest.raises(ValueError): service.calibration.start(object(), True)
    service.control_owner = None; link.bus_off[0] = True; feedback(link)
    with pytest.raises(ValueError): service.calibration.start(object(), True)
    assert not service.torque_enabled and link.want_enable == 0


def test_firmware_without_mit_cannot_start_calibration(tmp_path):
    link, client, service = bench(tmp_path, allow_mit=False)
    with pytest.raises(ValueError, match='MAIN1_ALLOW_MIT'): service.calibration.start(object(), True)
    assert not service.calibration.active and (service.kp, service.kd) == (14., .05)
    assert link.want_enable == 0


def test_owner_websocket_disconnect_stops_even_with_another_browser(tmp_path):
    from fastapi import WebSocketDisconnect
    link, client, _ = bench(tmp_path)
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
    assert link.want_enable == 0


def test_passive_encoder_start_and_staggered_arm_wait_for_run_velocity(tmp_path):
    link, client, service, owner = session(tmp_path, [.4]*12)
    cal=service.calibration
    assert all(math.isnan(m.velocity_rad_s) for m in client.latest_state().motors)
    cal.tick()
    assert cal.phase == 'arming' and service.torque_enabled
    # Partial arming has valid motion data only for the motors already in RUN.
    link.patch(None, enabled_mask=1, selected_mask=ALL)
    link.patch(0, enabled=True, selected=True, mode=2, velocity=0.)
    cal.tick()
    assert cal.phase == 'arming'
    assert all(value == .4 for value in service._targets.values())
    feedback(link, [.4]*12, active=True)
    link.patch(6, velocity=None)
    cal.tick()
    assert cal.phase == 'arming' and service._targets[6] == .4
    link.patch(6, velocity=0.)
    cal.tick()
    assert cal.phase == 'extending'

def test_active_missing_velocity_stops_instead_of_assuming_zero(tmp_path):
    link, client, service, owner=adjusting(tmp_path)
    link.patch(6, velocity=None)
    service.calibration.tick()
    assert service.calibration.phase == 'error' and not service.torque_enabled
    assert 'CAN 6 (rear_right_calf)' in service.calibration.error
    assert 'velocity unavailable' in service.calibration.error

@pytest.mark.parametrize('problem', ['fault','age','position'])
def test_passive_start_still_rejects_bad_encoder_with_motor_details(tmp_path, problem):
    link, client, service = bench(tmp_path)
    if problem == 'fault': link.patch(3, faults=8)
    if problem == 'age': link.patch(3, age_ms=300.)
    if problem == 'position': link.patch(3, position=None)
    with pytest.raises(ValueError,match='CAN 3 \\(rear_left_calf\\)') as error:
        service.calibration.start(object(),True)
    if problem == 'fault': assert '0x00000008' in str(error.value)
    if problem == 'age': assert '300.0 ms' in str(error.value)
    if problem == 'position': assert 'position unavailable' in str(error.value)
    assert not service.torque_enabled


def test_extension_unlocks_adjustment_despite_static_tracking_error(tmp_path):
    link,client,service,owner=session(tmp_path)
    feedback(link,[math.radians(3)]*12,active=True)
    service.calibration.tick(); service.calibration.tick()
    assert service.calibration.phase == 'adjusting'
    service.calibration.nudge(owner,2,1,.1)
    assert math.degrees(service.calibration.trims[2]) == pytest.approx(.1)

def test_stationary_measured_window_accepts_noisy_velocity_and_static_deflection(tmp_path):
    link,client,service,owner=session(tmp_path)
    feedback(link,[.05]*12,active=True)
    cal=service.calibration; cal.tick(); cal.tick()
    link.patch(2, velocity=.1)
    cal.capture(owner)
    for seq in range(10,10+SAMPLE_COUNT):
        feedback(link,[.05+(.0002 if seq%2 else -.0002)]*12,active=True,seq=seq)
        for i in range(12): link.patch(i, velocity=.1 if seq%2 else -.1)
        cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'saving'
    feedback(link,[.05]*12); cal.tick()
    assert client.zero_offsets == pytest.approx([.05]*12)

def test_slow_position_drift_prevents_saving_even_with_low_velocity(tmp_path):
    link,client,service,owner=adjusting(tmp_path)
    cal=service.calibration; cal.capture(owner)
    for seq in range(10,70):
        feedback(link,[math.radians(.05*(seq-10))]*12,active=True,seq=seq)
        for i in range(12): link.patch(i, velocity=.05)
        cal.heartbeat(owner); cal.tick()
    assert cal.phase == 'capturing' and len(cal.samples)<SAMPLE_COUNT
    assert not client.calibration_path.exists()

def test_capture_waits_for_command_ramp_after_arrow_press(tmp_path):
    link,client,service,owner=adjusting(tmp_path)
    cal=service.calibration; cal.nudge(owner,0,1,1)
    with pytest.raises(ValueError,match='target movement'): cal.capture(owner)

def test_unreceived_encoder_has_clear_message(tmp_path):
    link, client, service = bench(tmp_path)
    link.patch(0, age_ms=None)
    with pytest.raises(ValueError,match='CAN 0 .*encoder feedback not yet received') as error:
        service.calibration.positions(require_velocity=False)
    assert 'inf' not in str(error.value)
