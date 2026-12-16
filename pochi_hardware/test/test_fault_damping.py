"""Fault handling without a robot: host service, control wire and the walk script.

On any error while armed the STM freezes the targets and leaves the torque
alone (HOLD). The host's own fault damping is a latch that keeps stiffness at
zero; the walk script asks for it when it aborts.
"""
import asyncio
import csv
from contextlib import nullcontext
from pathlib import Path

import pytest

from fakes import ALL, rig
from pochi_client import PochiClient
from pochi_client.sim_link import SimLink
from pochi_hardware.web.server import WebControlService
from pochi_client.control_wire import decode_control_state, encode_control_state, state_snapshot
import run_walk_hardware as walk
from test_walk_v19 import args


def running():
    link, client, service = rig()
    service.enable_all()
    link.show(active=True, rearm=False, velocity=0.1, torque=0.2, iq=0.4)
    return link, client, service


def test_abort_latches_zero_stiffness_and_never_rearms():
    link, client, service = running()
    positions = [0.2] * 12
    link.show(positions, active=True, rearm=False, velocity=0.1)
    service.enter_fault_damping()
    # The requested set is untouched: changing it would make the STM re-arm the survivors.
    assert link.want_enable == ALL and service._requested_motor_ids == set(range(12))
    for row in link.targets:
        assert row == pytest.approx((0.2, 0, 0, 3, 0))  # hold the live pose, pure damping
    service.set_gains(140, 1.5)
    assert service.kp == 0 and service.kd == 3 and link.targets[0][2:4] == (0, 3)
    with pytest.raises(ValueError, match='latched'):
        service.enable_all()
    with pytest.raises(ValueError, match='latched'):
        service.set_motor_enabled(6, True)
    assert link.want_enable == ALL


def test_firmware_that_disarmed_while_arming_is_followed_by_the_service():
    link, client, service = running()
    assert service.snapshot()['torqueEnabled']
    link.show(active=False, rearm=True)
    link.patch(6, faults=0x20002)
    snapshot = service.snapshot()
    assert not service.torque_enabled and link.want_enable == 0
    assert not snapshot['torqueEnabled'] and not snapshot['canEnableTorque']
    assert snapshot['unavailableMotorIds'] == [6]
    assert snapshot['motors'][6]['state'] == 'ERROR 0x00020002'
    with pytest.raises(ValueError, match='unavailable IDs: 6'):
        service.enable_all()


def test_latch_propagates_to_binary_and_browser_and_stop_wins():
    link, client, service = running()
    service.enter_fault_damping()
    snapshot = service.snapshot()
    assert snapshot['faultDamping'] and snapshot['safetyState'] == 'FAULT DAMPING'
    assert not snapshot['canEnableTorque']
    assert all(not m['canEnableTorque'] for m in snapshot['motors'])
    wire = encode_control_state(client.latest_state(), {}, fault_damping=service.fault_damping)
    binary = state_snapshot(*decode_control_state(wire))
    assert binary['faultDamping'] and binary['safetyState'] == 'FAULT DAMPING'
    assert not binary['canEnableTorque']
    service.disable_all()
    # Stale state after OFF must not restart the service's latch/commands.
    service._sync_firmware_safety(client.latest_state())
    assert not service.fault_damping and not service.torque_enabled and link.want_enable == 0
    assert not service._requested_motor_ids
    service.emergency_stop_all()
    assert link.stop_flag


def test_control_timeout_holds_instead_of_cutting_torque():
    link, client, service = running()
    service.enter_fault_damping()
    service.control_owner = object()
    service.control_received_at = 0
    service.check_control_timeout()
    assert link.want_enable == ALL and link.want_hold and service.torque_enabled


def simulated():
    """Like ``running``, but the link simulates the firmware instead of a script."""
    link = SimLink()
    client = PochiClient(link)
    link.step()
    service = WebControlService(client)
    service.enable_all()
    link.step()
    assert client.latest_state().enabled_mask == ALL
    return link, client, service


@pytest.mark.parametrize('failure', ['fault', 'silent', 'bus'])
def test_any_error_freezes_the_targets_and_keeps_the_torque(failure):
    link, client, service = simulated()
    service.set_targets([0.2] * 12)
    link.step()
    if failure == 'fault':
        link.faults[6] = 0x20002
    elif failure == 'silent':
        link.connected[6] = False
    else:
        link.bus_off[1] = True
    link.step()
    state = client.latest_state()
    assert state.hold and state.enabled_mask == ALL and state.selected_mask == ALL
    # The other motors stay where they were told to be; new targets are ignored.
    service.set_targets([0.5] * 12)
    link.step()
    state = client.latest_state()
    assert state.hold and state.motors[0].position_rad == pytest.approx(0.2)
    snapshot = service.snapshot()
    assert snapshot['hold'] and snapshot['safetyState'] == 'HOLD' and snapshot['torqueEnabled']
    assert not snapshot['canEnableTorque']
    with pytest.raises(ValueError, match='holding'):
        service.enable_all()
    binary = state_snapshot(*decode_control_state(encode_control_state(state, {})))
    assert binary['hold'] and binary['safetyState'] == 'HOLD' and not binary['canEnableTorque']
    # Clearing the error does not end the hold; TORQUE OFF does.
    link.faults[6] = 0; link.connected[6] = True; link.bus_off[1] = False
    link.step()
    assert client.latest_state().hold
    service.handle_message(dict(type='torque', enabled=False))
    link.step()
    state = client.latest_state()
    assert not state.hold and state.enabled_mask == 0 and not service.snapshot()['hold']


def test_a_restarted_host_does_not_end_a_hold():
    link, client, service = simulated()
    client.hold()
    link.step()
    assert client.latest_state().hold
    # What a new process sends before anyone asked for anything: plain zeros.
    link.want_enable, link.want_hold, link.want_release = 0, False, False
    link.set_command([(0.0,) * 5] * 12, 0)
    link.step()
    state = client.latest_state()
    assert state.hold and state.enabled_mask == ALL
    client.disable_all()
    link.step()
    assert not client.latest_state().hold and client.latest_state().enabled_mask == 0


def test_emergency_stop_ends_a_hold():
    link, client, service = simulated()
    client.hold()
    link.step()
    service.handle_message(dict(type='emergencyStop'))
    link.step()
    state = client.latest_state()
    assert not state.hold and state.enabled_mask == 0


@pytest.mark.parametrize('failure', [None, 'stale', 'csv'])
def test_abort_wait_keeps_heartbeat_and_log_until_explicit_quit(monkeypatch, args, failure):
    sent, rows = [], []
    keys = asyncio.Queue()
    class Link:
        calls = 0
        def fresh_snapshot(self):
            self.calls += 1
            if failure == 'stale' and self.calls > 2:
                raise RuntimeError('state stale')
            return dict(motors=[dict(id=i, positionRad=None if i == 6 else .1,
                                   velocityRadS=0., torqueNm=0.) for i in range(12)])
        async def send(self, msg):
            sent.append(msg)
    class Logger:
        def log(self, **row):
            rows.append(row)
            if failure == 'csv':
                keys.put_nowait('q')
                raise OSError('injected disk failure')
            # Motion/damping-toggle inputs must be discarded during latched wait.
            for key in ('d', 'r', '1', 'g') if len(rows) == 1 else ('q',):
                keys.put_nowait(key)
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    async def off(link, *, emergency=False):
        sent.append(dict(off=True, emergency=emergency))
    monkeypatch.setattr(walk, 'disarm', off)
    result = asyncio.run(walk._abort_damping_loop(Link(), args, list(range(12)),
                        'CAN 6 fault 0x20002', keys=keys, logger=Logger()))
    assert sent[0] == dict(type='faultDamping')
    assert any(m.get('type') == 'controlHeartbeat' for m in sent)
    assert rows and all(r['mode'] == 'fault-damping' and r['abort_reason'] == 'CAN 6 fault 0x20002' for r in rows)
    assert sent[-1] == dict(off=True, emergency=(failure == 'stale'))
    assert result == (1 if failure == 'stale' else 130)


@pytest.mark.parametrize('firmware_latched', [False, True])
def test_walk_abort_enters_wait_on_same_link_without_disarming(monkeypatch, args, firmware_latched):
    import numpy as np
    args.log_file = None
    args._loaded_actor = object()
    monkeypatch.setattr(walk.sys, 'stdin', type('Stdin', (), {'fileno': lambda self: 0})())
    class Link:
        def fresh_snapshot(self):
            if firmware_latched:
                return dict(faultDamping=True)
            raise RuntimeError('injected walking abort')
    link = Link()
    calls = []
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    monkeypatch.setattr(walk, '_open_gamepad', lambda a: None)
    async def wait(actual_link, actual_args, ids, reason, **kwargs):
        assert actual_link is link
        assert 'ABORT:' in reason
        assert kwargs['keys'] is not None
        calls.append(reason)
        return 130
    async def unexpected_off(*a, **kw):
        pytest.fail('ABORT must enter wait before torque OFF')
    monkeypatch.setattr(walk, '_abort_damping_loop', wait)
    monkeypatch.setattr(walk, 'disarm', unexpected_off)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop, 'add_reader', lambda *a: None)
        monkeypatch.setattr(loop, 'remove_reader', lambda *a: None)
        return await walk._walk_loop(link, args, walk.joint_mapping()[0], np.zeros(12))
    assert asyncio.run(run()) == 130 and len(calls) == 1


def test_fault_wait_writes_real_csv_with_fault_and_current(monkeypatch, args, tmp_path):
    link, client, service = running()
    link.patch(6, faults=0x20002)
    snapshot = service.snapshot()
    keys = asyncio.Queue()
    args.log_file = str(tmp_path/'fault.csv')
    logger = walk.TickLogger(args.log_file, metadata={})
    class Link:
        snapshot = None
        heartbeats = 0
        def fresh_snapshot(self): return snapshot
        async def send(self, msg):
            if msg['type'] == 'controlHeartbeat':
                self.heartbeats += 1
                if self.heartbeats == 2: keys.put_nowait('q')
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    async def off(*a, **kw): pass
    monkeypatch.setattr(walk, 'disarm', off)
    try:
        assert asyncio.run(walk._abort_damping_loop(Link(), args, walk.joint_mapping()[0],
                          'CAN 6 fault', keys=keys, logger=logger)) == 130
    finally:
        logger.close(elapsed=0., reason="CAN 6 fault", snapshot=snapshot)
    rows=list(csv.DictReader(Path(args.log_file).open()))
    assert len(rows) == 3 and all(r['mode']=='fault-damping' for r in rows[:-1])
    assert rows[-1]['mode'] == 'shutdown'
    assert float(rows[-1]['t']) >= float(rows[-2]['t'])
    rows = rows[:-1]
    assert all(r['abort_reason']=='CAN 6 fault' and r['event']=='fault-damping' for r in rows)
    assert rows[0]['iq_current_a_RR_knee'] == '0.4'
    assert rows[0]['error_code_RR_knee'] == '131074'
