"""Checkpoint-specific walking contracts, independent of motor communication."""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pochi_rl.policy_io import load_actor
from pochi_rl.robot import JOINT_NAMES, DEFAULT_JOINT_POS, MOTOR_SIGN

V19_CHECKPOINT_SHA = "a316a47bbcd2177730503611bddb0209dad3f161f50c1b33cc69ac48318aac36"
V19_EXPORT = Path(__file__).resolve().parents[2] / "pochi_rl/exports/lp_acrl_v19_model5999/policy_v19_model5999.torchscript.pt"
LEGACY_CHECKPOINT = Path(__file__).resolve().parents[2] / "pochi_rl/checkpoints/pochi_deliberate_walk_model_950.pt"

@dataclass(frozen=True)
class WalkProfile:
    name: str
    frequency_hz: float
    threshold: float
    reset_on_stop: bool
    action_clip: float | None

    def moving(self, command):
        c = np.asarray(command, dtype=float)
        if c.shape != (3,) or not np.isfinite(c).all():
            raise ValueError("Velocity command must be 3 finite values")
        value = np.abs(c).max() if self.reset_on_stop else math.hypot(c[0], c[1]) + abs(c[2])
        return bool(value > self.threshold)

V19 = WalkProfile("lp-acrl-v19", 1.5, 1e-6, True, 4.0)
DELIBERATE = WalkProfile("deliberate", 1 / 2.8, 0.025, False, None)
PROFILES = {p.name: p for p in (V19, DELIBERATE)}

def get_profile(args):
    return PROFILES[args.policy_profile]

def command_ranges(args):
    if get_profile(args) is DELIBERATE:
        return {"vx": (-0.14, 0.14) if args.omni else (0.0, 0.14), "vy": (-0.025, 0.025), "wz": (-0.15, 0.15)}
    return {axis: (-maximum, maximum) for axis, maximum in zip(("vx", "vy", "wz"), (args.command_max_vx, args.command_max_vy, args.command_max_wz), strict=True)}

def phase_at(elapsed_s, command, profile=V19):
    if not profile.moving(command):
        return np.zeros(2)
    angle = 2 * math.pi * profile.frequency_hz * elapsed_s
    return np.array([math.sin(angle), math.cos(angle)])

class PhaseClock:
    def __init__(self, profile=V19):
        self.profile = profile
        self.cycles = 0.0

    def reset(self):
        self.cycles = 0.0

    def observation(self, command):
        if not self.profile.moving(command):
            if self.profile.reset_on_stop:
                self.reset()
            return np.zeros(2)
        angle = 2 * math.pi * self.cycles
        return np.array([math.sin(angle), math.cos(angle)])

    def advance(self, command, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Invalid control dt")
        if self.profile.reset_on_stop and not self.profile.moving(command):
            self.reset()
        else:
            self.cycles = (self.cycles + self.profile.frequency_hz * dt) % 1.0

def policy_action(actor, observation, profile):
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape != (50,) or not np.isfinite(obs).all():
        raise ValueError("Policy observation must contain 50 finite values")
    with torch.inference_mode():
        result = actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
    if result.shape != (12,) or not np.isfinite(result).all():
        raise ValueError("Policy action must contain 12 finite values")
    return np.clip(result, -profile.action_clip, profile.action_clip) if profile.action_clip is not None else result

def load_walk_policy(args):
    if get_profile(args) is DELIBERATE:
        return load_actor(args.checkpoint)
    path = Path(args.checkpoint)
    contract = json.loads(path.with_name("policy_contract.json").read_text())
    expected = {
        "task": "Pochi-LP-ACRL-Blind-v19",
        "checkpoint_sha256": V19_CHECKPOINT_SHA,
        "policy_hz": 50.0,
        "action_scale": 0.25,
        "clip_actions": 4.0,
    }
    # Explicitly pinned retraining; keep the original V19 identity valid.
    if contract.get("task") == "Pochi-V19-Hardware-Ablation-20261010":
        pinned_exports = {
            "noise": (
                "ff945ec71c7a7ed973bcdb40c892b78542e52d66d21f5d7ac65d0517317c838a",
                "2f12887982c743622e491ee789a8989cb7ef296a7676c0f7e160cefa0f4b762e",
            ),
            "noise_penalties": (
                "d6cf6e1e40abb706dd9a9f3deb0092b4d9900e744cf0d46180f9043b42d0f631",
                "71297af3168d0587e432f7c171c027c6b8433bf505b886f49a4a39024b92183d",
            ),
        }
        variant = contract.get("variant")
        if variant not in pinned_exports:
            raise ValueError("V19 deployment contract differs")
        checkpoint_sha, model_sha = pinned_exports[variant]
        expected.update({
            "task": "Pochi-V19-Hardware-Ablation-20261010",
            "checkpoint_sha256": checkpoint_sha,
            "model_sha256": model_sha,
            "variant": variant,
            "completed_updates": 4000,
        })
    if contract.get("task") == "Pochi-V19-Torque-Margin-20261013":
        expected.update({
            "task": "Pochi-V19-Torque-Margin-20261013",
            "variant": "torque_margin_8nm",
            "checkpoint_sha256": "2631d53622f07a17b23f287c41c644e68f5e7afef24ff72868389282162b362a",
            "model_sha256": "a8d22913e6964845bca413b62758c5777a1509f12b66c286a2f7887d304f54c1",
            "completed_updates": 4000,
        })
        # Pin all training semantics, including mapping and guard priority.
        contract_sha = hashlib.sha256(json.dumps(
            contract, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if contract_sha != "9340374d06fa1b27c6693c6fa7db0d9d68ba567b3642b6b3986705ce4a82c847":
            raise ValueError("V19 torque-margin deployment contract differs")
        required = {"kp": 140.0, "kd": 1.5}
        # The operator explicitly requested a 16 Nm / 6 rad/s hardware trial.
        # Training identity stays pinned to 8 Nm / 3 rad/s; retain that profile.
        guard = (getattr(args, "walk_estimated_torque_limit_nm", None),
                 getattr(args, "walk_target_rate_limit_rad_s", None))
        profiles = {(8.0, 3.0): "trained-8nm-3rad-s",
                    (16.0, 6.0): "operator-16nm-6rad-s"}
        if guard not in profiles:
            raise ValueError("V19 torque-margin requires target guard 8 Nm / 3 rad/s "
                             "or operator-selected 16 Nm / 6 rad/s")
        args._walk_target_guard_profile = profiles[guard]
        args._walk_target_guard_training = {
            "estimated_torque_limit_nm": 8.0, "target_rate_limit_rad_s": 3.0,
            "matches_runtime": guard == (8.0, 3.0),
        }
        for key, value in required.items():
            if getattr(args, key, None) != value:
                raise ValueError(f"V19 torque-margin requires --{key.replace('_', '-')} {value:g}")
        for key, ceiling in zip(("command_max_vx", "command_max_vy", "command_max_wz"), (0.5, 0.3, 0.6)):
            value = getattr(args, key, None)
            if value is None or not math.isfinite(value) or not 0 < value <= ceiling:
                raise ValueError(f"V19 torque-margin requires --{key.replace('_', '-')} within (0, {ceiling:g}]")
    if contract.get("task") == "Pochi-V19-Walk-Stop-20261013":
        expected.update({
            "task": "Pochi-V19-Walk-Stop-20261013",
            "variant": "walk_stop_16nm",
            "checkpoint_sha256": "43cee7ac51e6a44906226c7d4fa18f923c7f0105984b50f9f78cffc65d7b2443",
            "model_sha256": "c55a9c53849d0d6a9e818da38a7dc889b81f13246afa0659de5d3adc5ba70198",
            "completed_updates": 4000,
        })
        # Pin observation, mapping, training semantics and the complete contract.
        contract_sha = hashlib.sha256(json.dumps(
            contract, sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        if contract_sha != "1fb5308e7e1cbf47fa5876a61cdcd26eabf9d864c64276b9558130be0161e529":
            raise ValueError("V19 walk-stop deployment contract differs")
        required = {"kp": 140.0, "kd": 1.5,
                    "walk_estimated_torque_limit_nm": 16.0,
                    "walk_target_rate_limit_rad_s": 6.0}
        for key, value in required.items():
            if getattr(args, key, None) != value:
                raise ValueError(f"V19 walk-stop requires --{key.replace('_', '-')} {value:g}")
        for key, ceiling in zip(("command_max_vx", "command_max_vy", "command_max_wz"), (0.5, 0.3, 0.6)):
            value = getattr(args, key, None)
            if value is None or not math.isfinite(value) or not 0 < value <= ceiling:
                raise ValueError(f"V19 walk-stop requires --{key.replace('_', '-')} within (0, {ceiling:g}]")
        args._walk_target_guard_profile = "trained-16nm-6rad-s"
        args._walk_target_guard_training = {
            "estimated_torque_limit_nm": 16.0, "target_rate_limit_rad_s": 6.0,
            "matches_runtime": True,
        }
    if any(contract.get(k) != v for k, v in expected.items()):
        raise ValueError("V19 deployment contract differs")
    if contract["input"]["shape"] != ["batch", 50] or contract["output"]["shape"] != ["batch", 12]:
        raise ValueError("V19 requires 50 input and 12 output columns")
    if contract["phase"]["frequency_hz"] != 1.5:
        raise ValueError("V19 phase must be 1.5 Hz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != contract["model_sha256"]:
        raise ValueError("V19 model hash differs")
    if args.policy_joint_frame != "canonical" or contract["joint_names"] != list(JOINT_NAMES):
        raise ValueError("V19 requires the canonical joint frame and saved joint order")
    q_canonical = np.array([MOTOR_SIGN[n] * DEFAULT_JOINT_POS[n] for n in JOINT_NAMES])
    if not np.allclose(q_canonical, contract["default_joint_pos_policy_frame"], rtol=0, atol=1e-7):
        raise ValueError("V19 default stance differs")
    # Existing pinned exports are TorchScript. Keep other warnings visible
    # and scope this exact deprecation notice to this load only.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=FutureWarning,
            message=r"^`torch\.jit\.load` is deprecated\. Please switch to `torch\.export`\.$",
            module=r"^torch\.jit\._serialization$",
        )
        model = torch.jit.load(str(path), map_location="cpu").eval()
    policy_action(model, np.zeros(50, dtype=np.float32), V19)
    return model
