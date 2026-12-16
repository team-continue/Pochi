"""Deployment integration: real actor and rejected mismatched runtime settings."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pytest
import run_walk_hardware as walk
from walk_policy_profiles import V19, load_walk_policy, policy_action

EXPORT = Path(__file__).resolve().parents[2] / 'pochi_rl/exports/v19_torque_margin_4000'

def args(monkeypatch, directory=EXPORT, extra=()):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--checkpoint', str(directory/'policy.torchscript.pt'), '--kp', '140', '--kd', '1.5', '--walk-estimated-torque-limit-nm', '8', '--walk-target-rate-limit-rad-s', '3', *extra])
    return walk.parse_args()

def test_export_loads_and_runs_standing_and_moving(monkeypatch):
    actor = load_walk_policy(args(monkeypatch))
    for command in ((0,0,0), (.1,0,0), (0,-.1,0), (0,0,.2)):
        obs = np.zeros(50, dtype=np.float32)
        obs[8] = -1
        obs[9:12] = command
        obs[49] = float(any(command))
        action = policy_action(actor, obs, V19)
        assert action.shape == (12,) and np.isfinite(action).all()
        assert np.abs(action).max() <= 4

@pytest.mark.parametrize('extra', [
    ('--kp','60'), ('--kd','1'),
    ('--walk-estimated-torque-limit-nm','0'), ('--walk-estimated-torque-limit-nm','17'),
    ('--walk-target-rate-limit-rad-s','0'), ('--walk-target-rate-limit-rad-s','6'),
    ('--command-max-vx','1'), ('--command-max-vy','.4'), ('--command-max-wz','1'),
])
def test_unsafe_runtime_settings_rejected_before_motor_connection(monkeypatch, extra):
    with pytest.raises(ValueError, match='torque-margin requires'):
        load_walk_policy(args(monkeypatch, extra=extra))

def test_lower_command_ceiling_allowed(monkeypatch):
    load_walk_policy(args(monkeypatch, extra=('--command-max-vx','.2')))

@pytest.mark.parametrize('field,value', [
    ('variant','noise_penalties'), ('model_sha256','0'*64),
    ('checkpoint_sha256','0'*64), ('completed_updates',1000),
    ('safety_contract',{}), ('hardware_mapping_from_remote_source',{}),
])
def test_changed_contract_rejected(monkeypatch,tmp_path,field,value):
    shutil.copy2(EXPORT/'policy.torchscript.pt', tmp_path)
    c = json.loads((EXPORT/'policy_contract.json').read_text())
    c[field] = value
    (tmp_path/'policy_contract.json').write_text(json.dumps(c))
    with pytest.raises(ValueError, match='contract differs'):
        load_walk_policy(args(monkeypatch,tmp_path))

def test_changed_model_rejected(monkeypatch,tmp_path):
    shutil.copy2(EXPORT/'policy_contract.json', tmp_path)
    (tmp_path/'policy.torchscript.pt').write_bytes(b'wrong policy')
    with pytest.raises(ValueError, match='model hash differs'):
        load_walk_policy(args(monkeypatch,tmp_path))


def test_operator_requested_16nm_6rad_s_loads_and_is_logged(monkeypatch):
    configured = args(monkeypatch, extra=("--walk-estimated-torque-limit-nm", "16",
                                        "--walk-target-rate-limit-rad-s", "6"))
    load_walk_policy(configured)
    metadata = walk.run_metadata(configured, walk.frame_sign("canonical"))
    guard = metadata["walk_target_guard"]
    assert guard["estimated_torque_limit_nm"] == 16
    assert guard["target_rate_limit_rad_s"] == 6
    assert guard["runtime_profile"] == "operator-16nm-6rad-s"
    assert guard["training_condition"] == {
        "estimated_torque_limit_nm": 8.0, "target_rate_limit_rad_s": 3.0,
        "matches_runtime": False,
    }


def test_training_profile_still_loads_and_is_logged(monkeypatch):
    configured = args(monkeypatch)
    load_walk_policy(configured)
    guard = walk.run_metadata(configured, walk.frame_sign("canonical"))["walk_target_guard"]
    assert guard["runtime_profile"] == "trained-8nm-3rad-s"
    assert guard["training_condition"]["matches_runtime"] is True


@pytest.mark.parametrize("extra", [
    ("--walk-estimated-torque-limit-nm", "16"),
    ("--walk-estimated-torque-limit-nm", "16", "--walk-target-rate-limit-rad-s", "0"),
    ("--walk-estimated-torque-limit-nm", "17", "--walk-target-rate-limit-rad-s", "6"),
])
def test_unapproved_guard_combinations_rejected(monkeypatch, extra):
    with pytest.raises(ValueError, match="torque-margin requires"):
        load_walk_policy(args(monkeypatch, extra=extra))


def test_relaxed_guard_projects_high_demand_without_exceeding_16nm():
    from walk_target_limits import limit_walk_targets
    q = np.zeros(12)
    result = limit_walk_targets(np.full(12, 0.4), q, q, q, kp=140, kd=1.5,
                                torque_limit_nm=16, rate_limit_rad_s=6, dt=.02)
    assert np.allclose(result.limited_pd_nm, 16)
    assert np.all(np.abs(result.targets) <= .12 + 1e-12)
    assert result.limited.all()
