"""Validate deployed model/gain pairing without opening a control connection."""
import json
from pathlib import Path
import shutil
import sys

import pytest
import numpy as np

from run_kp_comparison import EXPORT_REL, KP_VALUES, ROOT, build_command, validate_policy
import run_walk_hardware as walk


@pytest.mark.parametrize("kp", KP_VALUES)
def test_model_and_gains_reach_actual_hardware_parser_together(kp, monkeypatch):
    command = build_command(kp, ["--mode", "dryrun", "--joystick", "none"])
    monkeypatch.setattr(sys, "argv", command[1:])
    args = walk.parse_args()
    assert args.kp == kp and args.kd == 1.5
    assert Path(args.checkpoint).parent.name == f"kp{kp}"
    assert args.policy_profile == "lp-acrl-v19" and args.policy_joint_frame == "canonical"
    assert args.walk_estimated_torque_limit_nm == 16
    assert args.walk_target_rate_limit_rad_s == 6
    assert args.mode == "dryrun"
    actor = walk.load_walk_policy(args)
    assert args._walk_target_guard_training["matches_runtime"]
    fixture = np.load(ROOT / EXPORT_REL / f"kp{kp}/reference.npz")
    for observation, expected in zip(fixture["inputs"], fixture["expected"], strict=True):
        action = walk.policy_action(actor, observation, walk.get_profile(args))
        np.testing.assert_allclose(action, np.clip(expected, -4, 4), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("override", [
    "--kp", "--kd=3", "--checkp=wrong.pt", "--k", "--policy-p=deliberate",
    "--policy-joint=motor", "--walk-est=0", "--walk-target=0",
])
def test_selected_pair_and_guards_cannot_be_overridden(override):
    with pytest.raises(ValueError, match="fixed by the selected policy"):
        build_command(80, [override])


@pytest.fixture
def copied_policy(tmp_path):
    export = tmp_path / EXPORT_REL
    export.mkdir(parents=True)
    shutil.copy2(ROOT / EXPORT_REL / "manifest.json", export / "manifest.json")
    shutil.copytree(ROOT / EXPORT_REL / "kp80", export / "kp80")
    baseline = tmp_path / "pochi_rl/exports/v19_walk_stop_4000"
    baseline.mkdir()
    shutil.copy2(ROOT / "pochi_rl/exports/v19_walk_stop_4000/policy_contract.json", baseline / "policy_contract.json")
    return tmp_path


def test_wrong_gain_contract_is_refused(copied_policy):
    p = copied_policy / EXPORT_REL / "kp80/policy_contract.json"
    value = json.loads(p.read_text())
    value["simulation_pd"]["kp"] = 140
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="gain mismatch"):
        validate_policy(80, copied_policy)


def test_corrupted_model_is_refused(copied_policy):
    p = copied_policy / EXPORT_REL / "kp80/policy.torchscript.pt"
    with p.open("ab") as stream:
        stream.write(b"invalid")
    with pytest.raises(ValueError, match="model hash mismatch"):
        validate_policy(80, copied_policy)


def test_changed_reference_pose_is_refused(copied_policy):
    p = copied_policy / EXPORT_REL / "kp80/policy_contract.json"
    value = json.loads(p.read_text())
    value["default_joint_pos_policy_frame"][2] += .1
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="runtime contract mismatch"):
        validate_policy(80, copied_policy)


@pytest.mark.parametrize("kp", KP_VALUES)
def test_direct_runtime_loader_rejects_wrong_gain(kp, monkeypatch):
    command = build_command(kp, ["--mode", "dryrun"])
    monkeypatch.setattr(sys, "argv", command[1:])
    args = walk.parse_args()
    args.kp += 1
    with pytest.raises(ValueError, match="requires --kp"):
        walk.load_walk_policy(args)


def test_direct_runtime_loader_rejects_disabled_guard(monkeypatch):
    command = build_command(80, ["--mode", "dryrun"])
    monkeypatch.setattr(sys, "argv", command[1:])
    args = walk.parse_args()
    args.walk_estimated_torque_limit_nm = 0
    with pytest.raises(ValueError, match="requires --walk-estimated-torque-limit-nm"):
        walk.load_walk_policy(args)
