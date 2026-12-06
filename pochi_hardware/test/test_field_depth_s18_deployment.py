"""Depth student s18 integration; no motor connection is opened."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

import run_walk_hardware as walk
from walk_policy_profiles import (
    FIELD_S18, FIELD_S18_EXPORT, PhaseClock, command_ranges, load_walk_policy, policy_action,
)

EXPORT = FIELD_S18_EXPORT.parent
pytestmark = pytest.mark.skipif(not FIELD_S18_EXPORT.exists(), reason="s18 export not copied")

GOOD = ('--policy-profile', 'field-depth-s18', '--kp', '40', '--kd', '1.5',
        '--walk-estimated-torque-limit-nm', '16', '--walk-target-rate-limit-rad-s', '5',
        '--command-max-vx', '0.2', '--command-max-wz', '0.3')


def args(monkeypatch, directory=EXPORT, extra=()):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--checkpoint',
        str(directory / 'student_policy.pt'), *GOOD, *extra])
    return walk.parse_args()


def standing_obs(command=(0, 0, 0), last_action=np.zeros(12)):
    return walk.build_observation(
        base_lin_vel=np.zeros(3), base_ang_vel=np.zeros(3), gravity_body=np.array([0., 0., -1.]),
        command=np.asarray(command, float), joint_pos=walk._DEFAULT_JOINT_POS.copy(),
        joint_vel=np.zeros(12), last_action=last_action, elapsed_s=0.,
        sign=walk.frame_sign('canonical'), phase=np.zeros(0),
        joint_vel_scale=FIELD_S18.joint_vel_scale)


def test_matches_reference_loop_and_stands_quietly(monkeypatch):
    """Same answer as the export's own deploy_example loop, through our runner path."""
    actor = load_walk_policy(args(monkeypatch))
    reference = torch.jit.load(str(FIELD_S18_EXPORT)).eval()
    reference.reset()
    depth = torch.from_numpy(np.load(EXPORT / 'flat_ground_depth_1x1x48x32.npy'))
    ours, theirs = np.zeros(12), np.zeros(12, np.float32)
    default_policy = np.array([0, .8, -1.5, 0, .8, -1.5, 0, -.8, 1.5, 0, -.8, 1.5], np.float32)
    for _ in range(100):
        ours = policy_action(actor, standing_obs(last_action=ours), FIELD_S18)
        proprio = np.concatenate([np.zeros(3), np.zeros(3), [0, 0, -1.], np.zeros(3),
                                  np.zeros(12), np.zeros(12), theirs]).astype(np.float32)
        with torch.no_grad():
            theirs = reference(torch.from_numpy(proprio)[None], depth)[0].numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-5)
    assert np.abs(ours).mean() < 0.2  # contract: ~0.10 on the flat image
    # Motor-frame targets, mapped back to the policy frame, are default + 0.4 * a.
    targets = walk.joint_targets(ours, walk.frame_sign('canonical'), FIELD_S18.action_scale)
    np.testing.assert_allclose(walk.frame_sign('canonical') * targets,
                               default_policy + 0.4 * ours, atol=1e-6)


def test_observation_is_48_dims_with_scaled_joint_velocity():
    obs = walk.build_observation(
        base_lin_vel=np.zeros(3), base_ang_vel=np.zeros(3), gravity_body=np.array([0., 0., -1.]),
        command=np.zeros(3), joint_pos=walk._DEFAULT_JOINT_POS.copy(), joint_vel=np.ones(12),
        last_action=np.zeros(12), elapsed_s=0., sign=walk.frame_sign('canonical'),
        phase=PhaseClock(FIELD_S18).observation(np.array([.3, 0, 0])),
        joint_vel_scale=FIELD_S18.joint_vel_scale)
    assert obs.shape == (48,)
    np.testing.assert_allclose(obs[24:36], 0.1 * walk.frame_sign('canonical'), atol=1e-7)


def test_clock_reset_resets_gru_and_depth_refreshes_at_25hz(monkeypatch):
    actor = load_walk_policy(args(monkeypatch))
    frames = []
    source = actor.depth_source
    actor.depth_source = type('Counting', (), {
        'name': 'counting', 'frame': lambda self: frames.append(1) or source.frame()})()
    clock = PhaseClock(FIELD_S18, on_reset=actor.reset_state)
    first = [policy_action(actor, standing_obs((.2, 0, 0)), FIELD_S18) for _ in range(10)]
    assert len(frames) == 5  # every 2nd tick
    clock.reset()
    again = [policy_action(actor, standing_obs((.2, 0, 0)), FIELD_S18) for _ in range(10)]
    np.testing.assert_allclose(first, again, atol=1e-6)
    clock.advance(np.array([.2, 0, 0]), 0.02)  # no gait clock: must not reset or fail


def test_command_ranges_forward_only():
    configured = type('A', (), dict(policy_profile='field-depth-s18', command_max_vx=.2,
                                     command_max_vy=.01, command_max_wz=.3))()
    assert command_ranges(configured) == {'vx': (0.0, .2), 'vy': (0.0, 0.0), 'wz': (-.3, .3)}


def test_metadata_records_profile(monkeypatch):
    configured = args(monkeypatch)
    configured._loaded_actor = load_walk_policy(configured)
    meta = walk.run_metadata(configured, walk.frame_sign('canonical'))
    assert meta['action_scale'] == 0.4 and meta['joint_vel_obs_scale'] == 0.1
    assert sum(item['dim'] for item in meta['obs_layout']) == 48
    assert meta['gait_period_s'] is None
    assert meta['depth_source']['name'] == 'flat-ground-sim-npy'
    assert meta['walk_target_guard']['runtime_profile'] == 'field-s18-trained-16nm-5rad-s'


@pytest.mark.parametrize('extra', [
    ('--kp', '140'), ('--kd', '1'), ('--walk-estimated-torque-limit-nm', '8'),
    ('--walk-target-rate-limit-rad-s', '6'), ('--command-max-vx', '0.5'),
    ('--command-max-wz', '0.6'),
])
def test_incompatible_runtime_rejected(monkeypatch, extra):
    with pytest.raises(ValueError, match='Field s18 requires'):
        load_walk_policy(args(monkeypatch, extra=extra))


def test_motor_frame_rejected(monkeypatch):
    with pytest.raises(ValueError, match='canonical joint frame'):
        load_walk_policy(args(monkeypatch, extra=('--policy-joint-frame', 'motor')))


@pytest.mark.parametrize('name,content', [
    ('student_policy.pt', b'wrong policy'),
    ('flat_ground_depth_1x1x48x32.npy', None),
    ('policy_contract.json', None),
])
def test_altered_files_rejected(monkeypatch, tmp_path, name, content):
    for item in ('student_policy.pt', 'policy_contract.json', 'flat_ground_depth_1x1x48x32.npy'):
        shutil.copy2(EXPORT / item, tmp_path)
    if name.endswith('.npy'):
        np.save(tmp_path / name, np.zeros((1, 1, 48, 32), np.float32))  # the all-black image
    elif name.endswith('.json'):
        contract = json.loads((EXPORT / name).read_text())
        contract['action']['scale'] = 0.25
        (tmp_path / name).write_text(json.dumps(contract))
    else:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match='differs'):
        load_walk_policy(args(monkeypatch, tmp_path))
