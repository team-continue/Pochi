"""Select a completed Kp policy and keep its model, gains and guards paired.

Use run_kp_comparison.sh --list, or run_kp_comparison.sh 80 --mode dryrun.
--check-only validates files and prints the command without contacting hardware.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[2]
KP_VALUES = (140, 120, 100, 80, 60, 40)
EXPORT_REL = Path("pochi_rl/exports/kp_comparison_20261104")
LOCKED_OPTIONS = (
    "--kp", "--kd", "--checkpoint", "--policy-profile", "--policy-joint-frame",
    "--walk-estimated-torque-limit-nm", "--walk-target-rate-limit-rad-s",
)
CONTRACT_FIELDS = (
    "input", "output", "phase", "phase_clock", "joint_names",
    "default_joint_pos_policy_frame", "action_scale", "clip_actions", "last_action",
)


def validate_policy(kp: int, root: Path = ROOT) -> tuple[Path, dict]:
    if kp not in KP_VALUES:
        raise ValueError(f"Kp must be one of {KP_VALUES}")
    directory = root / EXPORT_REL / f"kp{kp}"
    manifest = json.loads((root / EXPORT_REL / "manifest.json").read_text())
    record = manifest["policies"][str(kp)]
    contract = json.loads((directory / "policy_contract.json").read_text())
    model = directory / "policy.torchscript.pt"
    if record["kp"] != kp or record["kd"] != 1.5 or record["training_seed"] != 42:
        raise ValueError("Policy manifest gain/seed mismatch")
    if contract["simulation_pd"] != {"kp": float(kp), "kd": 1.5}:
        raise ValueError("Policy contract gain mismatch")
    safety = contract["safety_contract"]
    if safety["kp"] != kp or safety["kd"] != 1.5 or safety["policy_hz"] != 50:
        raise ValueError("Policy safety contract gain/rate mismatch")
    guard = safety["required_target_guard"]
    if guard["walk_estimated_torque_limit_nm"] != 16 or guard["walk_target_rate_limit_rad_s"] != 6:
        raise ValueError("Policy target guard mismatch")
    actual_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    if actual_sha != record["model_sha256"] or actual_sha != contract["model_sha256"]:
        raise ValueError("Policy model hash mismatch")
    baseline = json.loads((root / "pochi_rl/exports/v19_walk_stop_4000/policy_contract.json").read_text())
    for key in CONTRACT_FIELDS:
        if contract[key] != baseline[key]:
            raise ValueError(f"Policy runtime contract mismatch: {key}")
    contract_sha = hashlib.sha256((directory / "policy_contract.json").read_bytes()).hexdigest()
    if contract_sha != record["contract_sha256"]:
        raise ValueError("Policy deployment contract hash mismatch")
    return model, record


def build_command(kp: int, extra: list[str], root: Path = ROOT) -> list[str]:
    # The existing runner permits option abbreviations. Reject those too, so a
    # trailing --checkp/--policy-p cannot silently override the selected model.
    for token in extra:
        if token.startswith("--"):
            option = token.split("=", 1)[0]
            if any(name.startswith(option) for name in LOCKED_OPTIONS):
                raise ValueError(f"{option} is fixed by the selected policy")
    model, _ = validate_policy(kp, root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log = root / "logs/kp_comparison_20261104" / f"kp{kp}_{stamp}.csv"
    return [
        str(root / ".venv/bin/python"), str(root / "pochi_hardware/src/run_walk_hardware.py"),
        "--policy-profile", "lp-acrl-v19", "--policy-joint-frame", "canonical",
        "--checkpoint", str(model), "--kp", str(kp), "--kd", "1.5",
        "--walk-estimated-torque-limit-nm", "16", "--walk-target-rate-limit-rad-s", "6",
        "--command-max-vx", "0.5", "--command-max-vy", "0.3", "--command-max-wz", "0.6",
        "--log-file", str(log), *extra,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("kp", type=int, choices=KP_VALUES, nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args, extra = parser.parse_known_args()
    if args.list:
        for kp in KP_VALUES:
            print(f"Kp {kp:3d} / Kd 1.5 / seed42 / 500 updates")
        return
    if args.kp is None:
        parser.error("select a Kp, or use --list")
    try:
        command = build_command(args.kp, extra)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Kp comparison: Kp={args.kp} Kd=1.5 seed42", flush=True)
    if args.check_only:
        print(shlex.join(command))
        print("Verified files and configuration; no hardware connection was opened.")
        return
    (ROOT / "logs/kp_comparison_20261104").mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
