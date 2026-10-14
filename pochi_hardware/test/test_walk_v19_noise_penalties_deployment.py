"""Pinned second deployment: no motor connection is opened."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pytest
import run_walk_hardware as walk
from walk_policy_profiles import V19, load_walk_policy, policy_action
EXPORT=Path(__file__).resolve().parents[2]/'pochi_rl/exports/v19_noise_penalties_4000'
def args(monkeypatch,directory=EXPORT):
    monkeypatch.setattr(sys,'argv',['run_walk_hardware.py','--checkpoint',str(directory/'policy.torchscript.pt')])
    return walk.parse_args()
def test_noise_penalties_loads_through_real_loader(monkeypatch):
    actor=load_walk_policy(args(monkeypatch))
    obs=np.zeros(50,dtype=np.float32);obs[8]=-1
    action=policy_action(actor,obs,V19)
    assert action.shape==(12,) and np.isfinite(action).all() and np.abs(action).max()<=4
@pytest.mark.parametrize('field,value',[
    ('variant','noise'),('variant','penalties'),('checkpoint_sha256','0'*64),
    ('model_sha256','0'*64),('completed_updates',1000),('task','unregistered-training')])
def test_wrong_identity_rejected(monkeypatch,tmp_path,field,value):
    shutil.copy2(EXPORT/'policy.torchscript.pt',tmp_path)
    contract=json.loads((EXPORT/'policy_contract.json').read_text());contract[field]=value
    (tmp_path/'policy_contract.json').write_text(json.dumps(contract))
    with pytest.raises(ValueError,match='contract differs'):load_walk_policy(args(monkeypatch,tmp_path))
def test_wrong_model_rejected(monkeypatch,tmp_path):
    shutil.copy2(EXPORT/'policy_contract.json',tmp_path)
    (tmp_path/'policy.torchscript.pt').write_bytes(b'wrong model')
    with pytest.raises(ValueError,match='model hash differs'):load_walk_policy(args(monkeypatch,tmp_path))
