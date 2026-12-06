"""Reversed heading (policy front = physical rear); no motor connection is opened."""
import sys

import numpy as np
import pytest
import torch

import run_walk_hardware as walk
from pochi_rl.control.leg_kinematics import forward3d
from walk_policy_profiles import (
    FIELD_S18, FIELD_S18_EXPORT, ReversedHeadingActor, load_walk_policy, policy_action,
    reverse_heading_joints,
)

LEGS = ("FL", "FR", "RL", "RR")
YAW_180 = np.array([-1.0, -1.0, 1.0])


def feet(canonical):
    return {leg: np.array(forward3d(leg, *canonical[3 * i:3 * i + 3])) for i, leg in enumerate(LEGS)}


@pytest.mark.parametrize('seed', range(20))
def test_reversed_joints_put_every_foot_where_the_turned_robot_has_it(seed):
    q = np.random.default_rng(seed).uniform(-1.2, 1.2, 12)
    physical, reversed_ = feet(q), feet(reverse_heading_joints(q))
    turned = {'FL': 'RR', 'FR': 'RL', 'RL': 'FR', 'RR': 'FL'}
    for leg in LEGS:
        np.testing.assert_allclose(reversed_[leg], YAW_180 * physical[turned[leg]], atol=1e-12)


def test_mapping_is_its_own_inverse_and_keeps_the_default_stance():
    q = np.random.default_rng(0).normal(size=12)
    np.testing.assert_array_equal(reverse_heading_joints(reverse_heading_joints(q)), q)
    default = walk.frame_sign('canonical') * walk._DEFAULT_JOINT_POS
    np.testing.assert_allclose(reverse_heading_joints(default), default, atol=1e-12)


class Recorder:
    def __init__(self, action):
        self.action, self.seen, self.resets = action, None, 0

    def reset_state(self):
        self.resets += 1

    def __call__(self, obs):
        self.seen = obs.clone()
        return self.action.clone()


def test_wrapper_turns_body_vectors_and_joints_but_not_the_command():
    obs = torch.arange(48, dtype=torch.float32)[None] + 1
    inner = Recorder(torch.arange(12, dtype=torch.float32)[None] + 1)
    out = ReversedHeadingActor(inner)(obs)
    seen = inner.seen[0].numpy()
    o = obs[0].numpy()
    for start in (0, 3, 6):
        np.testing.assert_array_equal(seen[start:start + 3], YAW_180 * o[start:start + 3])
    np.testing.assert_array_equal(seen[9:12], o[9:12])  # command stays in the policy frame
    for start in (12, 24, 36):
        np.testing.assert_array_equal(seen[start:start + 12], reverse_heading_joints(o[start:start + 12]))
    # Policy FL = physical RR, negated.
    np.testing.assert_array_equal(out[0, 9:12].numpy(), -np.array([1., 2., 3.]))
    np.testing.assert_array_equal(obs[0].numpy(), o)  # caller's observation untouched
    ReversedHeadingActor(inner).reset_state()
    assert inner.resets == 1


GOOD = ('--policy-profile', 'field-depth-s18', '--kp', '40', '--kd', '1.5',
        '--walk-estimated-torque-limit-nm', '16', '--walk-target-rate-limit-rad-s', '5',
        '--command-max-vx', '0.2', '--command-max-wz', '0.3')


def parse(monkeypatch, *extra):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--checkpoint', str(FIELD_S18_EXPORT),
                                      *GOOD, *extra])
    return walk.parse_args()


@pytest.mark.skipif(not FIELD_S18_EXPORT.exists(), reason="s18 export not copied")
def test_reversed_s18_stands_like_forward_and_is_recorded(monkeypatch):
    def stand(actor):
        actor.reset_state()
        last = np.zeros(12)
        for _ in range(60):
            obs = walk.build_observation(
                base_lin_vel=np.zeros(3), base_ang_vel=np.zeros(3), gravity_body=np.array([0., 0., -1.]),
                command=np.zeros(3), joint_pos=walk._DEFAULT_JOINT_POS.copy(), joint_vel=np.zeros(12),
                last_action=last, elapsed_s=0., sign=walk.frame_sign('canonical'), phase=np.zeros(0),
                joint_vel_scale=FIELD_S18.joint_vel_scale)
            last = policy_action(actor, obs, FIELD_S18)
        return last
    forward_args, reversed_args = parse(monkeypatch), parse(monkeypatch, '--reverse-heading')
    forward, turned = load_walk_policy(forward_args), load_walk_policy(reversed_args)
    assert isinstance(turned, ReversedHeadingActor) and turned.depth_source is not None
    # A level robot at the default stance is the same situation turned around,
    # so the physical action is the forward action with the legs swapped.
    np.testing.assert_allclose(stand(turned), reverse_heading_joints(stand(forward)), atol=1e-5)
    reversed_args._loaded_actor = turned
    assert walk.run_metadata(reversed_args, walk.frame_sign('canonical'))['policy_heading'].startswith('reversed')


def test_reverse_heading_refused_for_other_profiles(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--reverse-heading'])
    with pytest.raises(ValueError, match='only supported for the field-depth-s18'):
        load_walk_policy(walk.parse_args())
