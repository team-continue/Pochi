"""Browser control tests with pipes and synthetic ranges; never open motors."""
import json
import os
import sys
import time

import numpy as np
import pytest

from web_joystick import WebJoystick
from pochi_hardware.web.launcher import ProcessLauncher

RANGES = {"vx": (-0.5, 0.5), "vy": (-0.3, 0.3), "wz": (-0.6, 0.6)}

@pytest.fixture
def pipe():
    read, write = os.pipe()
    pad = WebJoystick(read)
    def frame(enabled=False, axes=(0, 0, 0), at=None, claimed=True, speed=0.2):
        os.write(write, json.dumps(dict(at=time.monotonic() if at is None else at,
                 claimed=claimed, enabled=enabled, axes=axes, speed=speed)).encode() + b"\n")
        pad.poll()
    yield pad, frame
    os.close(write)
    pad.close()


def test_on_off_and_all_axis_signs(pipe):
    pad, frame = pipe
    frame(True, (1, 1, 1))
    assert not pad.enabled  # Must see an OFF frame before any arm.
    frame()
    frame(True, (1, -1, 0.5), speed=0.5)
    np.testing.assert_allclose(pad.command(RANGES), [0.25, -0.15, 0.15])
    frame(False, (1, 1, 1))
    assert not pad.command(RANGES).any()


def test_stop_requires_off_then_on(pipe):
    pad, frame = pipe
    frame(); frame(True, (1, 1, 1))
    pad.disarm()
    frame(True, (1, 1, 1))
    assert not pad.enabled
    frame(); frame(True, (1, 0, 0))
    assert pad.enabled


def test_timeout_and_delayed_packets_cannot_restart(pipe):
    pad, frame = pipe
    frame(); frame(True, (1, 0, 0))
    pad.received_at -= 1
    assert not pad.command(RANGES).any()
    frame(True, (1, 0, 0))
    assert not pad.enabled
    frame(at=time.monotonic() - 1)
    frame(True, (1, 0, 0))
    assert not pad.enabled
    frame(); frame(True, (1, 0, 0))
    assert pad.enabled


@pytest.mark.parametrize('axes,speed', [([float('nan'), 0, 0], .2), ([2, 0, 0], .2),
    ([1, 0], .2), ([1, 0, 0], 3), ([1, 0, 0], float('inf'))])
def test_invalid_frames_disarm(pipe, axes, speed):
    pad, frame = pipe
    frame(); frame(True, (1, 0, 0))
    frame(True, axes, speed=speed)
    assert not pad.enabled and not pad.command(RANGES).any()


def test_pipe_eof_disarms():
    read, write = os.pipe()
    pad = WebJoystick(read)
    os.close(write)
    pad.claimed = pad.enabled = True
    pad.axes[:] = 1
    pad.poll()
    assert pad.claimed and not pad.enabled
    pad.close()


CHILD = """
import os, sys, tty, threading
from web_joystick import WebJoystick
pad = WebJoystick.from_environment()
tty.setcbreak(sys.stdin.fileno())
print('ready', flush=True)
while True:
    pad.poll()
    print('frame', pad.claimed, pad.enabled, pad.command({'vx':(-.5,.5),'vy':(-.3,.3),'wz':(-.6,.6)}).tolist(), flush=True)
    import time
    time.sleep(.02)
"""


def wait(predicate):
    deadline = time.monotonic() + 4
    while not predicate():
        assert time.monotonic() < deadline, 'timeout'
        time.sleep(.02)


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTHONPATH', str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'src'))
    (tmp_path / 'child.py').write_text(CHILD)
    instance = ProcessLauncher(config_path=tmp_path/'config.json', cwd=tmp_path)
    instance.start(f'{sys.executable} child.py')
    wait(lambda: 'ready' in instance.snapshot()['output'])
    yield instance
    # Synthetic child does not read q, so terminate it directly during cleanup.
    instance._process.terminate()
    instance._process.wait(timeout=3)
    wait(lambda: instance.snapshot()['exitCode'] is not None)
    instance.shutdown()


def test_launcher_transports_exact_axes_and_single_owner(launcher):
    owner, other = object(), object()
    off = dict(enabled=False, axes=[0, 0, 0], speed=.5)
    on = dict(enabled=True, axes=[1, -1, .5], speed=.5)
    with pytest.raises(ValueError, match='LB を押し直して'):
        launcher.joystick(owner, on)
    launcher.joystick(owner, off)
    wait(lambda: any('frame True False' in l for l in launcher.snapshot()['output']))
    launcher.joystick(owner, on)
    wait(lambda: any('frame True True [0.25, -0.15, 0.15]' in l for l in launcher.snapshot()['output']))
    with pytest.raises(ValueError, match='別のブラウザ'):
        launcher.joystick(other, off)
    launcher.release_joystick(other)
    assert launcher.snapshot()['joystickEnabled']
    launcher.release_joystick(owner)
    wait(lambda: any('frame False False' in l for l in launcher.snapshot()['output'][-3:]))
    assert not launcher.snapshot()['joystickClaimed']


def test_launcher_timeout_requires_rearm_and_allows_new_owner(launcher):
    owner = object()
    launcher.joystick(owner, dict(enabled=False, axes=[0,0,0], speed=.2))
    launcher.joystick(owner, dict(enabled=True, axes=[1,0,0], speed=.2))
    launcher._joystick_received_at -= 1
    launcher.check_joystick_timeout()
    assert not launcher.snapshot()['joystickEnabled']
    with pytest.raises(ValueError, match='LB を押し直して'):
        launcher.joystick(owner, dict(enabled=True, axes=[1,0,0], speed=.2))
    launcher.joystick(object(), dict(enabled=False, axes=[0,0,0], speed=.2))


def test_short_gap_keeps_lb_on(launcher):
    # A 0.4 s Wi-Fi hiccup used to drop LB; it must now survive.
    owner = object()
    launcher.joystick(owner, dict(enabled=False, axes=[0,0,0], speed=.2))
    launcher.joystick(owner, dict(enabled=True, axes=[1,0,0], speed=.2))
    launcher._joystick_received_at -= 0.4
    launcher.check_joystick_timeout()
    assert launcher.snapshot()['joystickEnabled']
    launcher.joystick(owner, dict(enabled=True, axes=[1,0,0], speed=.2))


def test_launcher_and_walk_program_share_one_timeout():
    import web_joystick
    from pochi_hardware.web import launcher as launcher_module
    assert web_joystick.TIMEOUT_S == launcher_module.JOYSTICK_TIMEOUT_S


def test_invalid_owner_frame_releases_control(launcher):
    owner = object()
    launcher.joystick(owner, dict(enabled=False, axes=[0,0,0], speed=.2))
    with pytest.raises(ValueError, match='invalid joystick'):
        launcher.joystick(owner, dict(enabled=True, axes=[float('nan'),0,0], speed=.2))
    assert not launcher.snapshot()['joystickClaimed']


from test_walk_v19 import args


def test_actual_walk_loop_uses_web_commands_and_stops_on_timeout(args, monkeypatch):
    import asyncio
    from contextlib import nullcontext
    import torch
    import run_walk_hardware as walk

    read, write = os.pipe()
    pad = WebJoystick(read)
    observations = []
    def frame(enabled=False, claimed=True):
        os.write(write, json.dumps(dict(at=time.monotonic(), claimed=claimed, enabled=enabled,
                 axes=[1, -1, .5], speed=.2)).encode() + b"\n")
    frame()
    class Actor:
        def __call__(self, obs):
            observations.append(obs.numpy()[0, 9:12].copy())
            return torch.zeros((1, 12))
    class Link:
        def fresh_snapshot(self): return {'allTorqueEnabled': True}
    calls = 0
    async def send(*_):
        nonlocal calls
        calls += 1
        if calls in (1, 3, 5): frame(True)
        elif calls == 2: pad.received_at -= 1
        elif calls == 4: frame(False)
        elif calls == 6: frame(False, claimed=False)
        elif calls == 7: raise KeyboardInterrupt
    async def off(*_, **__): pass
    monkeypatch.setattr(walk.WebJoystick, 'from_environment', lambda: pad)
    monkeypatch.setattr(walk, '_open_gamepad', lambda _: None)
    monkeypatch.setattr(walk, 'load_walk_policy', lambda _: Actor())
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    monkeypatch.setattr(walk.sys, 'stdin', type('Stdin', (), {'fileno': lambda _: 0})())
    monkeypatch.setattr(walk, 'measured_positions', lambda *_: walk._DEFAULT_JOINT_POS.copy())
    monkeypatch.setattr(walk, 'measured_velocities', lambda *_: np.zeros(12))
    monkeypatch.setattr(walk, 'measured_torques', lambda *_: np.zeros(12))
    monkeypatch.setattr(walk, 'imu_reading', lambda *_: (np.array([1,0,0,0]), np.zeros(3), np.array([0,0,9.81])))
    monkeypatch.setattr(walk, 'watchdog', lambda *_: None)
    monkeypatch.setattr(walk, 'send_targets', send)
    monkeypatch.setattr(walk, 'disarm', off)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop, 'add_reader', lambda *_: None)
        monkeypatch.setattr(loop, 'remove_reader', lambda *_: None)
        return await walk._walk_loop(Link(), args, walk.joint_mapping()[0], walk._DEFAULT_JOINT_POS)
    try:
        assert asyncio.run(run()) == 130
    finally:
        os.close(write)
    np.testing.assert_allclose(observations[1], [.1, -.06, .06])
    np.testing.assert_allclose(observations[5], [.1, -.06, .06])
    for index in (0, 2, 3, 4, 6):
        np.testing.assert_array_equal(observations[index], np.zeros(3))
