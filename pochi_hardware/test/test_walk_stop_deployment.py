"""Pinned walk-stop export integration; no motor connection is opened."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pytest
import run_walk_hardware as walk
from walk_policy_profiles import V19, load_walk_policy, policy_action

EXPORT = Path(__file__).resolve().parents[2] / 'pochi_rl/exports/v19_walk_stop_4000'

def args(monkeypatch, directory=EXPORT, extra=()):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--checkpoint',
        str(directory/'policy.torchscript.pt'), '--kp', '140', '--kd', '1.5',
        '--walk-estimated-torque-limit-nm', '16', '--walk-target-rate-limit-rad-s', '6', *extra])
    return walk.parse_args()

def test_actor_inference_and_training_metadata(monkeypatch):
    configured = args(monkeypatch)
    actor = load_walk_policy(configured)
    for command in ((0,0,0), (.1,0,0), (-.1,0,0), (0,-.1,0), (0,0,.2)):
        obs = np.zeros(50, dtype=np.float32)
        obs[8] = -1
        obs[9:12] = command
        obs[49] = float(any(command))
        action = policy_action(actor, obs, V19)
        assert action.shape == (12,) and np.isfinite(action).all()
        assert np.abs(action).max() <= 4
    guard = walk.run_metadata(configured, walk.frame_sign('canonical'))['walk_target_guard']
    assert guard['runtime_profile'] == 'trained-16nm-6rad-s'
    assert guard['training_condition'] == {
        'estimated_torque_limit_nm': 16.0, 'target_rate_limit_rad_s': 6.0,
        'matches_runtime': True}

@pytest.mark.parametrize('extra', [
    ('--kp','60'), ('--kd','1'), ('--walk-estimated-torque-limit-nm','0'),
    ('--walk-estimated-torque-limit-nm','8'), ('--walk-estimated-torque-limit-nm','17'),
    ('--walk-target-rate-limit-rad-s','0'), ('--walk-target-rate-limit-rad-s','3'),
    ('--command-max-vx','1'), ('--command-max-vy','.4'), ('--command-max-wz','1'),
])
def test_incompatible_runtime_rejected(monkeypatch, extra):
    with pytest.raises(ValueError, match='walk-stop requires'):
        load_walk_policy(args(monkeypatch, extra=extra))

def test_lower_command_ceilings_allowed(monkeypatch):
    load_walk_policy(args(monkeypatch, extra=('--command-max-vx','.2', '--command-max-vy','.1')))

@pytest.mark.parametrize('field,value', [
    ('task','unregistered-training'), ('variant','torque_margin_8nm'),
    ('checkpoint_sha256','0'*64), ('model_sha256','0'*64), ('completed_updates',1000),
    ('safety_contract',{}), ('hardware_mapping_from_remote_source',{}),
    ('input',{}), ('last_action','guarded action'),
])
def test_altered_contract_rejected(monkeypatch,tmp_path,field,value):
    shutil.copy2(EXPORT/'policy.torchscript.pt', tmp_path)
    contract = json.loads((EXPORT/'policy_contract.json').read_text())
    contract[field] = value
    (tmp_path/'policy_contract.json').write_text(json.dumps(contract))
    with pytest.raises(ValueError, match='contract differs'):
        load_walk_policy(args(monkeypatch,tmp_path))

def test_altered_model_rejected(monkeypatch,tmp_path):
    shutil.copy2(EXPORT/'policy_contract.json', tmp_path)
    (tmp_path/'policy.torchscript.pt').write_bytes(b'wrong policy')
    with pytest.raises(ValueError, match='model hash differs'):
        load_walk_policy(args(monkeypatch,tmp_path))

def test_motor_frame_rejected(monkeypatch):
    with pytest.raises(ValueError, match='canonical joint frame'):
        load_walk_policy(args(monkeypatch, extra=('--policy-joint-frame','motor')))
