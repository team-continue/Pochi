"""Button edges, existing pose trajectories, and one-connection walk handoff."""
import asyncio
import csv
from contextlib import nullcontext

import numpy as np
import pytest
import torch

import gamepad
import run_walk_hardware as walk
from gamepad_poses import GamepadPoseController
import test_walk_v19 as walk_tests

args = walk_tests.args
pad = walk_tests.pad


@pytest.fixture
def poses(args):
    return GamepadPoseController(args, walk.joint_mapping()[1])


def advance(controller, measured, seconds, *, tracking_ok=True):
    targets = []
    returned = False
    for _ in range(int(seconds/.02)):
        if not controller.active:
            break
        measured, done = controller.act(measured, .02, tracking_ok=tracking_ok)
        targets.append(measured.copy())
        returned |= done
    return measured, np.array(targets), returned


@pytest.mark.parametrize('index,action', [(0,'stand'), (1,'crouch'), (2,'down'),
                                         (3,'auto-squat'), (5,'walk')])
def test_face_button_edges_and_short_taps(pad, index, action):
    p, event, _ = pad
    event(1, 0x81, index)
    event(1, 1, index)
    assert not p.consume_pose_actions()
    event(0, 1, index)
    event(1, 1, index)
    event(1, 1, index)
    event(0, 1, index)
    assert p.consume_pose_actions() == [action]
    assert not p.consume_pose_actions()
    assert not p.consume_damping_toggle()


def test_overrides_and_reserved_buttons():
    mapping = gamepad.pose_button_mapping(['A=down','BACK=auto-squat','Y=none'])
    assert mapping['A'] == 'down' and mapping['BACK'] == 'auto-squat' and mapping['Y'] == 'none'
    for invalid in ['START=down','LB=stand','A=frog','A','FOO=walk']:
        with pytest.raises(ValueError):
            gamepad.pose_button_mapping([invalid])


def test_button_uses_kernel_map_and_configured_action(pad):
    p, event, _ = pad
    p._button_code = [gamepad.POSE_BUTTON_CODES['X'], gamepad.POSE_BUTTON_CODES['A']]
    p.pose_buttons = gamepad.pose_button_mapping(['A=down','X=stand'])
    event(1,1,1);event(0,1,1);event(1,1,0)
    assert p.consume_pose_actions() == ['down','stand']


def test_disconnect_discards_queued_manoeuvres(pad):
    import os
    p,event,write_fd=pad
    event(1,1,3)
    os.close(write_fd);p.poll()
    assert not p.consume_pose_actions()


def test_stand_to_down_automatically_visits_crouch_without_jumps(poses):
    q=poses.nominal['stand'].copy()
    poses.request('down',q)
    first,done=poses.act(q,.02)
    np.testing.assert_array_equal(first,q)
    assert not done
    q,trajectory,_=advance(poses,first,12)
    np.testing.assert_allclose(q,poses.nominal['down'],atol=1e-8)
    assert np.min(np.max(np.abs(trajectory-poses.nominal['crouch']),axis=1)) < .01
    assert np.max(np.abs(np.diff(trajectory,axis=0))) < .025
    assert np.all(trajectory >= poses.limits[:,0]-1e-8)
    assert np.all(trajectory <= poses.limits[:,1]+1e-8)


def test_press_during_joint_ramp_is_queued_until_adjacent_rung_finishes(poses):
    q=poses.nominal['stand'].copy()
    poses.request('down',q)
    q,_,_=advance(poses,q,7)
    assert poses._seq.state == 'down' and not poses._seq.settled
    poses.request('stand',q)
    q,trajectory,_=advance(poses,q,12)
    np.testing.assert_allclose(q,poses.nominal['stand'],atol=.0035)  # existing droop feedback
    assert np.max(np.abs(np.diff(trajectory,axis=0))) < .025


def test_down_to_walk_stands_up_before_handoff(poses):
    q=poses.nominal['down'].copy()
    poses.request('down',q)  # Already in the scripted down mode, like the real loop.
    poses.request('walk',q)
    q,trajectory,returned=advance(poses,q,12)
    assert returned and not poses.active
    np.testing.assert_allclose(q,poses.nominal['stand'],atol=.0035)  # existing droop feedback
    assert np.max(np.abs(np.diff(trajectory,axis=0))) < .025


def test_auto_squat_from_down_then_toggle_off(poses):
    q=poses.nominal['down'].copy()
    poses.request('auto-squat',q)
    q,trajectory,_=advance(poses,q,20)
    assert poses.auto
    assert np.min(np.max(np.abs(trajectory-poses.nominal['stand']),axis=1)) < .01
    assert np.min(np.max(np.abs(trajectory-poses.nominal['crouch']),axis=1)) < .01
    assert np.max(np.abs(np.diff(trajectory,axis=0))) < .025
    poses.request('auto-squat',q)
    assert not poses.auto and poses.active
    q,_,_=advance(poses,q,6)
    assert poses._seq.settled


def test_auto_waits_for_actual_tracking_before_reversing(poses):
    q=poses.nominal['stand'].copy()
    poses.request('auto-squat',q)
    q,_,_=advance(poses,q,8,tracking_ok=False)
    assert poses._seq.state == 'stand'
    q,_,_=advance(poses,q,.4,tracking_ok=True)
    assert poses._seq.state == 'crouch'


def test_disconnect_pause_freezes_target_and_cancels_auto(poses):
    q=poses.nominal['stand'].copy()
    poses.request('auto-squat',q)
    q,_,_=advance(poses,q,3)
    poses.pause()
    q2,trajectory,_=advance(poses,q,6)
    assert not poses.auto
    np.testing.assert_array_equal(q2,q)
    np.testing.assert_array_equal(trajectory,np.tile(q,(len(trajectory),1)))


def test_damping_resume_starts_at_live_pose_and_never_restarts_auto(poses):
    q=poses.nominal['stand'].copy()
    poses.request('auto-squat',q)
    q,_,_=advance(poses,q,3)
    poses.cancel_for_damping()
    live=poses.nominal['down'].copy()
    poses.resume_from_damping(live,resume_walk=False)
    target,returned=poses.act(live,.02)
    np.testing.assert_array_equal(target,live)
    assert not returned and not poses.auto and poses.active
    q,_,_=advance(poses,live,3)
    np.testing.assert_array_equal(q,poses.nominal['down'])


@pytest.mark.parametrize('option', ['--pose-entry-duration','--stand-crouch-duration',
                                    '--crouch-down-duration','--auto-squat-hold'])
def test_invalid_durations_fail_before_hardware(monkeypatch,option):
    import sys
    monkeypatch.setattr(sys,'argv',['run_walk_hardware.py',option,'nan'])
    with pytest.raises(SystemExit): walk.parse_args()


@pytest.mark.parametrize('damping_during_pose', [False, True])
def test_actual_loop_logs_pose_modes_and_resets_before_walk(args,pad,monkeypatch,tmp_path,damping_during_pose):
    p,event,_=pad
    event(0,0x81,4)
    measured=walk._DEFAULT_JOINT_POS.copy()
    observations=[]
    sends=0
    modes_at_inference=[]
    gain_calls=[]
    args.pose_entry_duration=.1
    args.stand_crouch_duration=.1
    args.crouch_down_duration=.1
    args.auto_squat_hold=.06
    args.log_file=str(tmp_path/'poses.csv')
    class Actor:
        def __call__(self,x):
            observations.append(x.numpy()[0].copy())
            modes_at_inference.append(sends)
            return torch.zeros((1,12))
    class Link:
        def fresh_snapshot(self): return {'allTorqueEnabled':True}
        async def send(self,message): gain_calls.append(message)
    def tap(index):
        event(1,1,index);event(0,1,index)
    async def send(link,ids,targets):
        nonlocal measured,sends
        sends+=1
        measured=targets.copy()
        if sends==1: tap(1)  # B: crouch
        if sends==18: tap(3)  # Y: auto squat
        if damping_during_pose and sends==24:
            tap(7);tap(2)  # START takes priority over simultaneous X (down).
        if damping_during_pose and sends==28: tap(7)
        if sends==30: tap(5)  # RB: stand, then return to walk
        if sends==65: raise KeyboardInterrupt
    async def disarm(*a,**k): pass
    async def no_sleep(*a): pass
    monkeypatch.setattr(walk,'_open_gamepad',lambda args:p)
    monkeypatch.setattr(walk,'load_walk_policy',lambda args:Actor())
    monkeypatch.setattr(walk,'_raw_terminal',nullcontext)
    monkeypatch.setattr(walk.sys,'stdin',type('Stdin',(),{'fileno':lambda self:0})())
    monkeypatch.setattr(walk,'measured_positions',lambda *a:measured.copy())
    monkeypatch.setattr(walk,'measured_velocities',lambda *a:np.zeros(12))
    monkeypatch.setattr(walk,'measured_torques',lambda *a:np.zeros(12))
    monkeypatch.setattr(walk,'imu_reading',lambda *a:(np.array([1,0,0,0]),np.zeros(3),np.array([0,0,9.81])))
    monkeypatch.setattr(walk,'watchdog',lambda *a:None)
    monkeypatch.setattr(walk,'send_targets',send)
    monkeypatch.setattr(walk,'disarm',disarm)
    monkeypatch.setattr(walk.asyncio,'sleep',no_sleep)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop,'add_reader',lambda *a:None)
        monkeypatch.setattr(loop,'remove_reader',lambda *a:None)
        return await walk._walk_loop(Link(),args,walk.joint_mapping()[0],walk._DEFAULT_JOINT_POS)
    assert asyncio.run(run()) == 130
    rows=list(csv.DictReader(open(args.log_file)))
    assert {'walk','pose-crouch','auto-squat'} <= {r['mode'] for r in rows}
    if damping_during_pose:
        assert gain_calls == [{'type':'gains','kp':0.,'kd':3.},
                              {'type':'gains','kp':140.,'kd':1.5}]
        assert 'damping' in {r['mode'] for r in rows}
        assert 'pose-down' not in {r['mode'] for r in rows}
        first_damping=next(i for i,r in enumerate(rows) if r['mode']=='damping')
        assert all(r['mode']!='auto-squat' for r in rows[first_damping:])
    assert modes_at_inference[0]==0
    assert modes_at_inference[1]>30  # no actor inference during scripted poses
    assert all(not float(r['cmd_vx']) for r in rows if r['mode']!='walk')
    np.testing.assert_array_equal(observations[1][36:48],np.zeros(12))
    assert not p.connected
