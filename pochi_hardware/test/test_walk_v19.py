"""V19 phase/actor contracts and Linux joystick events through observation IO."""
import asyncio
import json
import math
import os
import struct
import sys

import numpy as np
import pytest
import torch

import gamepad
import run_walk_hardware as walk
from walk_policy_profiles import V19, DELIBERATE, PhaseClock, phase_at, policy_action, command_ranges, load_walk_policy

@pytest.fixture
def args(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_walk_hardware.py"])
    return walk.parse_args()

@pytest.fixture
def pad():
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    p = gamepad.Gamepad.__new__(gamepad.Gamepad)
    p.fd, p.path, p.name = read_fd, "test-pipe", "F710 event replay"
    p._axis_code = [0, 1, 2, 3, 4, 5, 16, 17]
    p._button_code = [304, 305, 307, 308, 310, 311, 314, 315, 316, 317, 318]
    p._turn_code = 3
    p.axes, p.buttons = {}, {}
    p.connected, p.speed_limit, p._hat_y = True, .5, 0
    p._deadman_released = False
    p._damping_toggle_pending = False
    from collections import deque
    p.pose_buttons = gamepad.DEFAULT_POSE_BUTTONS.copy()
    p._pose_actions = deque(maxlen=16)
    def event(value, kind, number):
        os.write(write_fd, struct.pack("<IhBB", 0, value, kind, number))
        p.poll()
    yield p, event, write_fd
    p.close()
    try:
        os.close(write_fd)
    except OSError:
        pass


def test_v19_default_selects_pinned_model_and_50hz(args):
    assert args.policy_profile == "lp-acrl-v19"
    assert args.policy_joint_frame == "canonical"
    assert args.checkpoint.endswith("policy_v19_model5999.torchscript.pt")
    assert walk.POCHI_TASK_SPEC.control.policy_hz == 50
    assert command_ranges(args) == dict(vx=(-.5,.5), vy=(-.3,.3), wz=(-.6,.6))

@pytest.mark.parametrize("command", [[.1,0,0],[-.1,0,0],[0,.1,0],[0,-.1,0],[0,0,.1],[0,0,-.1]])
def test_v19_phase_advances_at_1point5hz_per_20ms(command):
    clock = PhaseClock(V19)
    np.testing.assert_allclose(clock.observation(command), [0,1], atol=1e-12)
    for tick in range(1,101):
        clock.advance(command,.02)
        np.testing.assert_allclose(clock.observation(command), [math.sin(2*math.pi*1.5*tick*.02),math.cos(2*math.pi*1.5*tick*.02)], atol=1e-12)


def test_stop_and_damping_reset_phase_before_restart():
    clock = PhaseClock(V19)
    clock.advance([.2,0,0],.18)
    assert not np.allclose(clock.observation([.2,0,0]),[0,1])
    np.testing.assert_array_equal(clock.observation([0,0,0]),[0,0])
    np.testing.assert_allclose(clock.observation([.2,0,0]),[0,1])
    clock.advance([.2,0,0],.18)
    clock.reset()
    np.testing.assert_allclose(clock.observation([.2,0,0]),[0,1])


def test_phase_threshold_is_max_abs_command():
    clock = PhaseClock(V19)
    np.testing.assert_array_equal(clock.observation([1e-6,-1e-6,1e-6]),[0,0])
    np.testing.assert_array_equal(clock.observation([0,0,2e-6]),[0,1])


def test_legacy_profile_keeps_2point8_second_phase(monkeypatch):
    monkeypatch.setattr(sys,"argv",["run_walk_hardware.py","--policy-profile","deliberate"])
    args = walk.parse_args()
    assert args.checkpoint.endswith("pochi_deliberate_walk_model_950.pt")
    assert command_ranges(args)["vx"] == (0,.14)
    np.testing.assert_allclose(phase_at(.7,[.1,0,0],DELIBERATE),[1,0],atol=1e-12)


@pytest.mark.parametrize("axis,number,raw,expected", [(0,1,-32768,.25),(0,1,32767,-.25),(1,0,-32768,.15),(1,0,32767,-.15),(2,3,-32768,.3),(2,3,32767,-.3)])
def test_linux_f710_events_reach_command_and_observation(args,pad,axis,number,raw,expected):
    p,event,_=pad
    event(0,0x81,4)  # initial LB released
    event(raw,2,number)
    teleop=walk.Teleop(ranges=command_ranges(args))
    teleop.update_gamepad(p)
    np.testing.assert_array_equal(teleop.command,[0,0,0])
    event(1,1,4)
    teleop.update_gamepad(p)
    assert teleop.command[axis] == pytest.approx(expected,abs=1e-12)
    obs=walk.build_observation(base_lin_vel=np.zeros(3),base_ang_vel=np.zeros(3),gravity_body=np.array([0,0,-1]),command=teleop.command,joint_pos=walk._DEFAULT_JOINT_POS,joint_vel=np.zeros(12),last_action=np.zeros(12),elapsed_s=0,sign=walk.frame_sign("canonical"),phase=PhaseClock(V19).observation(teleop.command))
    np.testing.assert_allclose(obs[9:12],teleop.command,atol=1e-8)
    event(0,1,4)
    teleop.update_gamepad(p)
    np.testing.assert_array_equal(teleop.command,[0,0,0])


def test_initially_held_lb_must_be_released_before_motion(args,pad):
    p,event,_=pad
    event(-32767,0x82,1)
    event(1,0x81,4)
    assert not p.deadman
    np.testing.assert_array_equal(p.command(command_ranges(args)),[0,0,0])
    event(0,1,4)
    event(1,1,4)
    assert p.deadman
    assert p.command(command_ranges(args))[0] == .25


def test_space_overrides_held_gamepad_until_lb_release(args,pad):
    p,event,_=pad
    event(0,0x81,4);event(-32767,2,1);event(1,1,4)
    teleop=walk.Teleop(ranges=command_ranges(args))
    teleop.update_gamepad(p);assert teleop.command[0]>.1
    teleop.handle_key(" ")
    for _ in range(10):
        teleop.update_gamepad(p)
        np.testing.assert_array_equal(teleop.command,[0,0,0])
    event(0,1,4);teleop.update_gamepad(p)
    event(1,1,4);teleop.update_gamepad(p)
    assert teleop.command[0]>.1


def test_disconnect_clears_held_command(args,pad):
    p,event,write_fd=pad
    event(0,0x81,4);event(-32767,2,1);event(1,1,4)
    assert p.command(command_ranges(args))[0]>.1
    os.close(write_fd);p.poll()
    assert not p.connected
    np.testing.assert_array_equal(p.command(command_ranges(args)),[0,0,0])


def test_dpad_rescales_without_counting_initial_state(pad,args):
    p,event,_=pad
    event(-32767,0x82,7)
    assert p.speed_limit==.5
    event(0,2,7);event(-32767,2,7)
    assert p.speed_limit==.6
    event(0,2,7);event(32767,2,7)
    assert p.speed_limit==.5
    for _ in range(20):
        event(0,2,7);event(32767,2,7)
    assert p.speed_limit==.1


def test_directinput_uses_abs_z_for_yaw(pad,args):
    p,event,_=pad
    p._axis_code=[0,1,2,5,16,17];p._turn_code=2
    event(0,0x81,4);event(-32768,2,2);event(1,1,4)
    assert p.command(command_ranges(args))[2]==.3


def test_pinned_torchscript_matches_reference_on_4096_observations(args):
    actor=load_walk_policy(args)
    d=torch.load("/tmp/pochi-v19-inference-check.IwPqMV/export_validation_inputs.pt",map_location="cpu",weights_only=True)
    with torch.inference_mode():
        actual=actor(d["observations"])
    torch.testing.assert_close(actual,d["actions"],rtol=1e-5,atol=1e-5)


def test_action_clipping_and_feedback_remain_in_policy_frame():
    class Actor:
        def __call__(self,x):
            return torch.linspace(-8,8,12)[None,:]
    action=policy_action(Actor(),np.zeros(50),V19)
    assert action.min()==-4 and action.max()==4
    sign=walk.frame_sign("canonical")
    obs=walk.build_observation(base_lin_vel=np.zeros(3),base_ang_vel=np.zeros(3),gravity_body=np.array([0,0,-1]),command=np.zeros(3),joint_pos=walk.joint_targets(action,sign),joint_vel=np.zeros(12),last_action=action,elapsed_s=0,sign=sign)
    np.testing.assert_allclose(obs[12:24],.25*action,atol=1e-6)
    np.testing.assert_array_equal(obs[36:48],action)


def test_command_test_never_opens_motor_transport(args,monkeypatch,tmp_path):
    class Pad:
        name="fake";connected=True;deadman=False;speed_limit=.5
        def poll(self):return []
        def command(self,ranges):return np.zeros(3)
        def consume_damping_toggle(self):return False
        def close(self):pass
    def forbidden(*args,**kwargs):
        raise AssertionError("Motor transport must not be opened")
    monkeypatch.setattr(walk,"Link",forbidden)
    monkeypatch.setattr(walk,"arm",forbidden)
    monkeypatch.setattr(walk,"send_targets",forbidden)
    monkeypatch.setattr(walk,"_open_gamepad",lambda args:Pad())
    args.mode="command-test";args.duration=.04;args.log_file=str(tmp_path/"check.json")
    assert asyncio.run(walk.main_async(args))==0
    result=json.loads((tmp_path/"check.json").read_text())
    assert result["motor_transport_opened"] is False
    assert result["samples"]


@pytest.mark.parametrize("mode",["hold","walk","standup-walk"])
def test_motion_mode_cleans_up_if_loop_setup_fails(args,monkeypatch,mode):
    calls=[]
    class FakeLink:
        def __init__(self,url): pass
        async def __aenter__(self):return self
        async def __aexit__(self,*exc):pass
    async def broken(*values,**kw):
        raise RuntimeError("reader setup failed")
    async def disarm(link):calls.append("disarm")
    monkeypatch.setattr(walk,"Link",FakeLink)
    monkeypatch.setattr(walk,"load_walk_policy",lambda args: object())
    monkeypatch.setattr(walk,"run_hold",broken)
    monkeypatch.setattr(walk,"run_walk",broken)
    monkeypatch.setattr(walk,"run_standup_then_walk",broken)
    monkeypatch.setattr(walk,"disarm",disarm)
    args.mode=mode
    with pytest.raises(RuntimeError,match="reader setup failed"):
        asyncio.run(walk.main_async(args))
    assert calls==["disarm"]


def test_walk_loop_uses_controller_command_and_resets_phase(args,monkeypatch):
    from contextlib import nullcontext
    observations=[]
    commands=iter(([.2,0,0],[.2,0,0],[0,0,0],[.2,0,0],[.2,0,0]))
    class Actor:
        def __call__(self,x): return torch.linspace(-8,8,12)[None,:]
    class Pad:
        connected=True;deadman=True;speed_limit=.5
        def fileno(self):return 0
        def command(self,ranges):return np.array(next(commands))
        def consume_damping_toggle(self):return False
        def close(self):pass
    class Link:
        def fresh_snapshot(self):return {}
    original=walk.policy_action
    def record(actor,obs,profile):
        observations.append(obs.copy())
        return original(actor,obs,profile)
    async def send(link,motor_ids,targets):
        if len(observations)==5:raise KeyboardInterrupt
    async def disarm(*a,**k):pass
    monkeypatch.setattr(walk,"load_walk_policy",lambda args:Actor())
    monkeypatch.setattr(walk,"policy_action",record)
    monkeypatch.setattr(walk,"_open_gamepad",lambda args:Pad())
    monkeypatch.setattr(walk,"_raw_terminal",nullcontext)
    monkeypatch.setattr(walk.sys,"stdin",type("Stdin",(),{"fileno":lambda self:0})())
    monkeypatch.setattr(walk,"measured_positions",lambda *a:walk._DEFAULT_JOINT_POS.copy())
    monkeypatch.setattr(walk,"measured_velocities",lambda *a:np.zeros(12))
    monkeypatch.setattr(walk,"measured_torques",lambda *a:np.zeros(12))
    monkeypatch.setattr(walk,"imu_reading",lambda *a:(np.array([1,0,0,0]),np.zeros(3),np.array([0,0,9.81])))
    monkeypatch.setattr(walk,"watchdog",lambda *a:None)
    monkeypatch.setattr(walk,"send_targets",send)
    monkeypatch.setattr(walk,"disarm",disarm)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop,"add_reader",lambda *a:None)
        monkeypatch.setattr(loop,"remove_reader",lambda *a:None)
        return await walk._walk_loop(Link(),args,list(range(12)),walk._DEFAULT_JOINT_POS)
    assert asyncio.run(run())==130
    np.testing.assert_allclose(observations[0][48:],[0,1],atol=1e-7)
    np.testing.assert_allclose(observations[1][48:],[math.sin(2*math.pi*.03),math.cos(2*math.pi*.03)],atol=1e-7)
    np.testing.assert_array_equal(observations[2][48:],[0,0])
    np.testing.assert_allclose(observations[3][48:],[0,1],atol=1e-7)
    np.testing.assert_array_equal(observations[2][9:12],[0,0,0])
    np.testing.assert_allclose(observations[1][36:48],np.clip(np.linspace(-8,8,12),-4,4),atol=1e-6)


def test_operator_requested_gains_are_defaults(args):
    assert (args.kp, args.kd, args.damping_kd) == (140., 1.5, 3.)


def test_start_press_edges_ignore_b_startup_and_held_repeats(pad):
    p, event, _ = pad
    event(1, 0x81, 7)  # START held when the reader opens
    assert not p.consume_damping_toggle()
    event(1, 1, 7)
    assert not p.consume_damping_toggle()
    event(0, 1, 7)
    event(1, 1, 1)  # B is not mapped to damping
    assert not p.consume_damping_toggle()
    event(1, 1, 7)
    event(0, 1, 7)  # a short tap survives until the next control tick
    assert p.consume_damping_toggle()
    assert not p.consume_damping_toggle()
    event(1, 1, 7)
    assert p.consume_damping_toggle()
    event(1, 1, 7)
    assert not p.consume_damping_toggle()


def test_start_uses_kernel_button_code_not_fixed_index(pad):
    p, event, _ = pad
    p._button_code = [315, 305, 310]
    event(1, 1, 1)
    assert not p.consume_damping_toggle()
    event(1, 1, 0)
    assert p.consume_damping_toggle()


def test_damping_gain_order_and_deadman_release(args, pad, monkeypatch):
    p, event, _ = pad
    event(0, 0x81, 4); event(-32767, 2, 1); event(1, 1, 4)
    teleop = walk.Teleop(ranges=command_ranges(args))
    teleop.update_gamepad(p)
    assert teleop.command[0] > 0
    calls = []
    class Link:
        def fresh_snapshot(self): return {}
        async def send(self, message): calls.append(message)
    pose = walk._DEFAULT_JOINT_POS.copy()
    monkeypatch.setattr(walk, 'measured_positions', lambda *a: pose.copy())
    async def targets(link, ids, q):
        np.testing.assert_array_equal(q, pose)
        calls.append('live-pose target')
    monkeypatch.setattr(walk, 'send_targets', targets)
    async def run():
        await walk._set_damping(Link(), args, True, gamepad=p, teleop=teleop)
        await walk._set_damping(Link(), args, False, gamepad=p, teleop=teleop)
    asyncio.run(run())
    assert calls == [{'type':'gains','kp':0.,'kd':3.}, 'live-pose target',
                     'live-pose target', {'type':'gains','kp':140.,'kd':1.5}]
    teleop.update_gamepad(p)
    np.testing.assert_array_equal(teleop.command, [0,0,0])
    assert not p.deadman
    event(0,1,4); event(1,1,4); teleop.update_gamepad(p)
    assert teleop.command[0] > 0


def test_actual_walk_loop_start_pauses_actor_and_resets_on_resume(args, pad, monkeypatch):
    from contextlib import nullcontext
    p, event, _ = pad
    event(0,0x81,4); event(-32767,2,1); event(1,1,4)
    observations, calls = [], []
    class Actor:
        def __call__(self, x):
            observations.append(x.numpy().copy()[0])
            return torch.ones((1,12))
    class Link:
        def fresh_snapshot(self): return {'allTorqueEnabled':True}
        async def send(self, message): calls.append(message)
    sent = 0
    def tap():
        event(1,1,7); event(0,1,7)
    async def targets(link, ids, q):
        nonlocal sent
        sent += 1
        if sent == 1: tap()  # walk -> damping
        if sent == 3: tap()  # damping -> walk
        if sent == 5:
            event(0,1,4); event(1,1,4)
        if sent == 6: raise KeyboardInterrupt
    async def disarm(*a,**k): pass
    monkeypatch.setattr(walk,'_open_gamepad',lambda args:p)
    monkeypatch.setattr(walk,'load_walk_policy',lambda args:Actor())
    monkeypatch.setattr(walk,'_raw_terminal',nullcontext)
    monkeypatch.setattr(walk.sys,'stdin',type('Stdin',(),{'fileno':lambda self:0})())
    monkeypatch.setattr(walk,'measured_positions',lambda *a:walk._DEFAULT_JOINT_POS.copy())
    monkeypatch.setattr(walk,'measured_velocities',lambda *a:np.zeros(12))
    monkeypatch.setattr(walk,'measured_torques',lambda *a:np.zeros(12))
    monkeypatch.setattr(walk,'imu_reading',lambda *a:(np.array([1,0,0,0]),np.zeros(3),np.array([0,0,9.81])))
    monkeypatch.setattr(walk,'watchdog',lambda *a:None)
    monkeypatch.setattr(walk,'send_targets',targets)
    monkeypatch.setattr(walk,'disarm',disarm)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop,'add_reader',lambda *a:None)
        monkeypatch.setattr(loop,'remove_reader',lambda *a:None)
        return await walk._walk_loop(Link(),args,list(range(12)),walk._DEFAULT_JOINT_POS)
    assert asyncio.run(run()) == 130
    assert calls == [{'type':'gains','kp':0.,'kd':3.}, {'type':'gains','kp':140.,'kd':1.5}]
    assert len(observations) == 3  # no inference during the damping tick
    np.testing.assert_array_equal(observations[1][9:12], [0,0,0])
    np.testing.assert_array_equal(observations[1][36:48], np.zeros(12))
    np.testing.assert_allclose(observations[2][48:], [0,1], atol=1e-7)
    assert observations[2][9] > 0


def test_standup_damping_pauses_ramp_and_restarts_from_measured_pose(args, monkeypatch):
    from types import SimpleNamespace
    modes = iter([True, False, True, False, False, False])
    calls, resets, acts = [], [], []
    live = walk._DEFAULT_JOINT_POS.copy()
    class Pad:
        def poll(self): return []
        def consume_damping_toggle(self): return next(modes)
        def require_deadman_release(self): calls.append('LB release required')
    class Controller:
        def __init__(self,cfg): pass
        def reset(self,q): resets.append(q.copy())
        def act(self,q,dt): acts.append(q.copy());return q.copy()
    class Link:
        def fresh_snapshot(self):return {'allTorqueEnabled':True}
        async def send(self,message):calls.append(message)
    async def targets(*a):pass
    monkeypatch.setattr(walk,'StandUpController',Controller)
    monkeypatch.setattr(walk,'measured_positions',lambda *a:live.copy())
    monkeypatch.setattr(walk,'preflight_trajectory',lambda *a:(None,{}))
    monkeypatch.setattr(walk,'watchdog',lambda *a:None)
    monkeypatch.setattr(walk,'send_targets',targets)
    args.hold_s=0
    cfg=SimpleNamespace(total_duration_s=.06)
    result=asyncio.run(walk._standup_loop(Link(),args,list(range(12)),[],np.zeros(12),cfg,Pad()))
    assert calls==[{'type':'gains','kp':0.,'kd':3.}, {'type':'gains','kp':140.,'kd':1.5}, 'LB release required']
    assert len(acts)==3  # the first two damping ticks never advance the ramp
    assert len(resets)==2
    np.testing.assert_array_equal(resets[1],live)
    np.testing.assert_array_equal(result,live)


def test_command_test_start_damping_never_calls_actor_or_motor_transport(args, pad, monkeypatch, tmp_path):
    p,event,_=pad
    event(0,0x81,4); event(-32767,2,1); event(1,1,4)
    event(1,1,7);event(0,1,7)
    def forbidden(*a,**k):raise AssertionError('must stay paused and not contact motors')
    monkeypatch.setattr(walk,'Link',forbidden)
    monkeypatch.setattr(walk,'arm',forbidden)
    monkeypatch.setattr(walk,'send_targets',forbidden)
    monkeypatch.setattr(walk,'_set_gains',forbidden)
    monkeypatch.setattr(walk,'load_walk_policy',lambda args:forbidden)
    monkeypatch.setattr(walk,'_open_gamepad',lambda args:p)
    args.mode='command-test';args.duration=.04;args.log_file=str(tmp_path/'damping.json')
    assert asyncio.run(walk.main_async(args))==0
    result=json.loads((tmp_path/'damping.json').read_text())
    assert result['motor_transport_opened'] is False
    for sample in result['samples']:
        assert sample['damping'] and sample['kp']==0 and sample['kd']==3
        assert sample['command']==sample['observation_command']==[0,0,0]
        assert sample['phase']==[0,0]
