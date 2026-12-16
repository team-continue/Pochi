"""Run a walking policy through the web control server.

Default: LP-ACRL V19/model5999, 50 Hz inference, 1.5 Hz phase guidance.
Use --policy-profile deliberate for the previous 2.8-second gait checkpoint.

Modes:
  dryrun       Read hardware state and infer once, without sending targets.
  command-test Read only the gamepad, build synthetic observations and infer;
               no connection to the motor control server is created.
  hold         Hold the current pose (requires --yes).
  walk         Run from the standing stance (requires --yes).
  standup-walk Stand up and hand over to walking (requires --yes).

F710: hold LB, left stick for forward/lateral, right stick for yaw.
D-pad up/down adjusts the speed fraction. Release LB to stop.
START toggles damping during stand-up and walking (same as [d] while walking).
A/B/X select stand/crouch/down; Y toggles auto squat; RB returns to walking.
Use --pose-button BUTTON=ACTION to override those mappings.
Default gains: kp=140, kd=1.5; damping: kp=0, kd=3.0.
Space stops until LB has been released; q/Ctrl-C ends the walking loop.
V19 command caps default to +/-0.5 m/s forward, +/-0.3 m/s lateral,
+/-0.6 rad/s yaw; initial gamepad speed fraction is 50 percent.

First check without motor commands:
  .venv/bin/python pochi_hardware/src/run_walk_hardware.py --mode command-test
"""

from __future__ import annotations

import argparse
import gc
from contextlib import contextmanager
import asyncio
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from dataclasses import asdict

# The controller/estimator/policy loader live in pochi_rl, a separate uv
# project; this script runs in the hardware venv, so reach into its source
# tree rather than declaring a cross-project dependency -- same as
# run_standup_hardware.py and sim2sim_standup_bridge.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pochi_rl" / "src"))

import numpy as np
import torch
from pochi_rl.control.standup import StandUpConfig, StandUpController
from pochi_rl.control.state_estimator import (
    BodyVelocityEstimator,
    StateEstimatorConfig,
    gravity_direction_body,
)
from pochi_rl.robot import DEFAULT_JOINT_POS, JOINT_NAMES, MOTOR_SIGN
from pochi_rl.task_spec import POCHI_TASK_SPEC

from walk_target_limits import limit_walk_targets, limit_columns, limit_values
from gamepad import Gamepad, pose_button_mapping
from web_joystick import WebJoystick
from gamepad_poses import GamepadPoseController
from imu_stationary_reset import StationaryImuReset
from walk_policy_profiles import (
    V19, PROFILES, V19_EXPORT, LEGACY_CHECKPOINT,
    PhaseClock, command_ranges, get_profile, load_walk_policy, phase_at, policy_action,
)
from run_standup_hardware import (
    Link,
    _raw_terminal,
    arm,
    check_ready,
    disarm,
    joint_mapping,
    measured_positions,
    preflight_trajectory,
    send_targets,
    watchdog,
)

# Default LP-ACRL V19 profile. Legacy checkpoints select their own profile.
GAIT_PERIOD_S = 1.0 / V19.frequency_hz
COMMAND_THRESHOLD = V19.threshold
COMMAND_RANGES = {"vx": (-0.5, 0.5), "vy": (-0.3, 0.3), "wz": (-0.6, 0.6)}
COMMAND_STEPS = {"vx": 0.01, "vy": 0.005, "wz": 0.01}
WALK_SLOWLY_COMMAND = (0.10, 0.0, 0.0)

GAIT_PHASE_DIM = 2
OBS_DIM = POCHI_TASK_SPEC.observations.policy_dim + GAIT_PHASE_DIM

# Walking is more dynamic than the stand-up ramp; expect to retune this at the
# held-up stage rather than trust it as-is.
DEFAULT_MAX_ERROR_DEG = 25.0
# How far any joint may sit from the default stance before "walk" refuses to
# start -- this checkpoint has no get-up behaviour of its own.
STANCE_TOLERANCE_DEG = 15.0

_DEFAULT_JOINT_POS = np.array([DEFAULT_JOINT_POS[name] for name in JOINT_NAMES])

# --- The checkpoint's joint frame is not the robot's --------------------------
# Every checkpoint that exists today was trained before 9c1f1d3, the commit
# that made a joint angle in the MJCF *be* the angle the firmware reports for
# that motor: it negated the joint axis of the six joints whose RS02 is bolted
# in backwards (`MOTOR_SIGN == -1`) and negated `DEFAULT_JOINT_POS` to match.
# Before it the model used the canonical leg frame -- all four legs about
# +x/+y, with the front/rear stance mirror spelled out in the defaults instead.
# `Pochi-Deliberate-Walk-v0` lives on origin/feature/deliberate-walk, which
# branches from 32d6ea3, i.e. from before that change.
#
# The two frames describe the same physical poses and differ by exactly
# `MOTOR_SIGN`, which is -1 on six joints:
#
#     FL_hip_roll  FL_hip_pitch  FL_knee  FR_hip_roll  RL_hip_pitch  RL_knee
#
#     q_canonical = MOTOR_SIGN * q_motor       (joint velocities the same way)
#     q_motor     = MOTOR_SIGN * q_canonical
#
# The two DEFAULT_JOINT_POS transform the same way, so the observation's
# *relative* joint position needs one multiply and no re-referencing:
#
#     (q - q0)_canonical = MOTOR_SIGN * (q - q0)_motor
#
# and an action, being a delta on the default stance, converts the same way on
# its way back out.
#
# Two things deliberately do *not* get the sign:
#
#   * `last_action`, which goes back into the observation exactly as the policy
#     emitted it -- it is the network's own output, not a joint angle.
#   * the state estimator, which takes motor-frame angles and applies
#     `MOTOR_SIGN` itself before the leg kinematics, and returns a body
#     velocity, which has no joint frame at all.
#
# Running the wrong frame is not a subtle degradation -- six of the twelve
# joints move the wrong way -- but it does not necessarily look violent, and
# walk_log2.csv is what it looks like: an upright robot with clean joint
# tracking, moving its legs, and an estimated forward velocity of zero.
_CANONICAL_SIGN = np.array([MOTOR_SIGN[name] for name in JOINT_NAMES])
_IDENTITY_SIGN = np.ones(len(JOINT_NAMES))


def frame_sign(policy_joint_frame: str) -> np.ndarray:
    """Motor frame -> the checkpoint's joint frame, per joint.  See above."""
    return _CANONICAL_SIGN if policy_joint_frame == "canonical" else _IDENTITY_SIGN


def joint_targets(action: np.ndarray, sign: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Motor-frame position targets from a policy action.  The action is a
    delta on the default stance in the *policy's* frame, so it is the delta
    that gets the sign, not the sum.  ``scale`` is the profile's action scale."""
    scale = POCHI_TASK_SPEC.control.action_scale if scale is None else scale
    return _DEFAULT_JOINT_POS + scale * (sign * action)


# What each slice of the 50-dim observation is, for the log's sidecar -- an
# offline replay needs this to take the vector apart again.
OBS_LAYOUT = (
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("joint_pos_rel", 12),
    ("joint_vel", 12),
    ("last_action", 12),
    ("gait_phase", GAIT_PHASE_DIM),
)


def obs_layout(profile) -> tuple[tuple[str, int], ...]:
    """OBS_LAYOUT for a profile: no gait_phase slice when it has no clock."""
    if profile.phase_dim == GAIT_PHASE_DIM:
        return OBS_LAYOUT
    return tuple(item for item in OBS_LAYOUT if item[0] != "gait_phase")


def imu_reading(snapshot: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(quaternion_wxyz, gyro_body, accel_body) from a Link snapshot.

    Raises if the IMU isn't reporting -- there is no safe fallback for any of
    these three.
    """
    imu = snapshot["imu"]
    if not imu.get("connected"):
        raise RuntimeError("IMU not connected -- cannot estimate base velocity")

    def _field(name: str) -> float:
        value = imu[name]
        if value is None:
            raise RuntimeError(
                f"IMU field '{name}' is missing (the STM firmware is not reporting it)"
            )
        return float(value)

    quaternion = np.array(
        [
            _field("quaternionW"),
            _field("quaternionX"),
            _field("quaternionY"),
            _field("quaternionZ"),
        ]
    )
    gyro = np.array(
        [
            _field("angularVelocityX"),
            _field("angularVelocityY"),
            _field("angularVelocityZ"),
        ]
    )
    accel = np.array(
        [_field("accelerationX"), _field("accelerationY"), _field("accelerationZ")]
    )
    if not (
        np.all(np.isfinite(quaternion))
        and np.all(np.isfinite(gyro))
        and np.all(np.isfinite(accel))
    ):
        raise RuntimeError("IMU reports non-finite values")
    return quaternion, gyro, accel



def _imu_reset(args):
    if getattr(args, "no_imu_stationary_reset", False):
        return None
    if not hasattr(args, "_imu_stationary_reset"):
        args._imu_stationary_reset = StationaryImuReset()
    return args._imu_stationary_reset


def _walk_imu_reading(snapshot, args):
    raw = imu_reading(snapshot)
    reset = _imu_reset(args)
    if reset is None:
        return raw
    snapshot["imuReset"] = dict(reset.metadata(), raw_gyro=raw[1].tolist(), raw_accel=raw[2].tolist())
    return reset.correct(*raw)


def _report_imu_reset(reset):
    print("\nIMU stationary reset: " + json.dumps(reset.last_event), flush=True)


async def _startup_imu_reset(link, args, motor_ids):
    reset = _imu_reset(args)
    if reset is None:
        return link.fresh_snapshot()
    reset.clear_window()
    print("IMU stationary reset: sampling before torque enable (about 1 s)", flush=True)
    deadline = time.monotonic()+5.0
    while time.monotonic() < deadline:
        snapshot = link.fresh_snapshot()
        q, gyro, accel = imu_reading(snapshot)
        if reset.observe(imu=snapshot["imu"], quaternion=q, gyro=gyro, accel=accel,
                         joint_vel=measured_velocities(snapshot, motor_ids),
                         now=time.monotonic(), reason="startup"):
            _report_imu_reset(reset)
            return snapshot
        await asyncio.sleep(.02)
    print("IMU stationary reset skipped: " + reset.last_rejection, flush=True)
    reset.clear_window()
    return link.fresh_snapshot()


def _down_imu_reset(args, motion, snapshot, estimator, motor_ids, tracking_ok):
    reset = _imu_reset(args)
    if reset is None:
        return False
    if not motion.settled_down:
        args._imu_down_reset_done = False
        reset.clear_window()
        return False
    if getattr(args, "_imu_down_reset_done", False):
        return False
    if not tracking_ok:
        reset.clear_window()
        return False
    try:
        q, gyro, accel = imu_reading(snapshot)
        done = reset.observe(imu=snapshot["imu"], quaternion=q, gyro=gyro, accel=accel,
                             joint_vel=measured_velocities(snapshot, motor_ids),
                             now=time.monotonic(), reason="pose-down")
    except (RuntimeError, KeyError):
        reset.clear_window()
        return False
    if done:
        estimator.reset()
        args._imu_down_reset_done = True
        _report_imu_reset(reset)
    return done


def measured_velocities(snapshot: dict, motor_ids: list[int]) -> np.ndarray:
    by_id = {motor["id"]: motor for motor in snapshot["motors"]}
    out = np.zeros(len(motor_ids))
    for i, motor_id in enumerate(motor_ids):
        velocity = by_id[motor_id]["velocityRadS"]
        out[i] = 0.0 if velocity is None else float(velocity)
    return out


def measured_torques(snapshot: dict, motor_ids: list[int]) -> np.ndarray:
    by_id = {motor["id"]: motor for motor in snapshot["motors"]}
    out = np.zeros(len(motor_ids))
    for i, motor_id in enumerate(motor_ids):
        torque = by_id[motor_id]["torqueNm"]
        out[i] = 0.0 if torque is None else float(torque)
    return out


def gait_phase(elapsed_s: float, command: np.ndarray) -> np.ndarray:
    """Default V19 phase at a specified moving time; the loop uses PhaseClock."""
    return phase_at(elapsed_s, command)


def build_observation(
    *,
    base_lin_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    gravity_body: np.ndarray,
    command: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    last_action: np.ndarray,
    elapsed_s: float,
    sign: np.ndarray,
    phase: np.ndarray | None = None,
    joint_vel_scale: float = 1.0,
) -> np.ndarray:
    """The 50-dim actor input, in exactly the order the training env built it:
    base_lin_vel, base_ang_vel, projected_gravity, velocity_commands,
    joint_pos_rel, joint_vel_rel, last_action, gait_phase.

    ``joint_pos``/``joint_vel`` arrive in motor coordinates; ``sign`` carries
    them into the frame the checkpoint was trained in (see ``frame_sign``)."""
    joint_pos_rel = sign * (joint_pos - _DEFAULT_JOINT_POS)
    phase = gait_phase(elapsed_s, command) if phase is None else phase
    return np.concatenate(
        [
            base_lin_vel,
            base_ang_vel,
            gravity_body,
            command,
            joint_pos_rel,
            joint_vel_scale * (sign * joint_vel),
            last_action,
            phase,
        ]
    ).astype(np.float32)


class Teleop:
    """Live (vx, vy, wz) command, nudged by keypresses. See the module
    docstring for the key legend; bounds/steps match the sim playback GUI."""

    def __init__(self, *, vx_range: tuple[float, float] = COMMAND_RANGES["vx"], ranges=None) -> None:
        self.command = np.zeros(3)
        # Only vx varies by checkpoint (forward-only vs. --omni's symmetric
        # range) -- vy and wz are already symmetric and shared by all of them.
        self.ranges = dict(ranges) if ranges is not None else {**COMMAND_RANGES, "vx": vx_range}
        self.gamepad_stop_latched = False

    def handle_key(self, key: str) -> None:
        if key == "i":
            self._nudge("vx", +COMMAND_STEPS["vx"])
        elif key == "k":
            self._nudge("vx", -COMMAND_STEPS["vx"])
        elif key == "o":
            self._nudge("vy", +COMMAND_STEPS["vy"])
        elif key == "u":
            self._nudge("vy", -COMMAND_STEPS["vy"])
        elif key == "l":
            self._nudge("wz", +COMMAND_STEPS["wz"])
        elif key == "j":
            self._nudge("wz", -COMMAND_STEPS["wz"])
        elif key == "g":
            self.command = np.array(WALK_SLOWLY_COMMAND)
        elif key == " ":
            self.command = np.zeros(3)
            self.gamepad_stop_latched = True

    def update_gamepad(self, gamepad):
        if not gamepad.deadman:
            self.gamepad_stop_latched = False
        self.command = np.zeros(3) if self.gamepad_stop_latched else gamepad.command(self.ranges)

    def _nudge(self, axis: str, delta: float) -> None:
        index = {"vx": 0, "vy": 1, "wz": 2}[axis]
        low, high = self.ranges[axis]
        self.command[index] = min(max(self.command[index] + delta, low), high)


async def run_dryrun(link: Link, args: argparse.Namespace) -> int:
    motor_ids, _ = joint_mapping()
    snapshot = await link.wait_for_snapshot()

    problems = check_ready(snapshot, motor_ids)
    if problems:
        print("not ready:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    snapshot = await _startup_imu_reset(link, args, motor_ids)

    actor = getattr(args, "_loaded_actor", None)
    if actor is None:
        actor = load_walk_policy(args)
    estimator = BodyVelocityEstimator(
        StateEstimatorConfig(contact_torque_threshold_nm=args.contact_torque_threshold)
    )

    positions = measured_positions(snapshot, motor_ids)
    velocities = measured_velocities(snapshot, motor_ids)
    torques = measured_torques(snapshot, motor_ids)
    quaternion, gyro, accel = _walk_imu_reading(snapshot, args)

    v_body = estimator.step(
        accel_body=accel,
        gyro_body=gyro,
        quaternion_wxyz=quaternion,
        joint_pos=positions,
        joint_vel=velocities,
        joint_torque=torques,
        dt=1.0 / POCHI_TASK_SPEC.control.policy_hz,
    )
    g_body = gravity_direction_body(quaternion)
    command = np.zeros(3)
    last_action = np.zeros(12)
    sign = frame_sign(args.policy_joint_frame)
    obs = build_observation(
        base_lin_vel=v_body,
        base_ang_vel=gyro,
        gravity_body=g_body,
        command=command,
        joint_pos=positions,
        joint_vel=velocities,
        last_action=last_action,
        elapsed_s=0.0,
        sign=sign,
        phase=PhaseClock(get_profile(args)).observation(command),
        joint_vel_scale=get_profile(args).joint_vel_scale,
    )
    action = policy_action(actor, obs, get_profile(args))
    targets = joint_targets(action, sign, get_profile(args).action_scale)
    limited = limit_walk_targets(
        targets, positions, velocities, positions, kp=args.kp, kd=args.kd,
        torque_limit_nm=args.walk_estimated_torque_limit_nm,
        rate_limit_rad_s=args.walk_target_rate_limit_rad_s,
        dt=1.0/POCHI_TASK_SPEC.control.policy_hz, joint_limits=joint_mapping()[1],
    )
    targets = limited.targets
    if args.walk_estimated_torque_limit_nm or args.walk_target_rate_limit_rad_s:
        print(f"walk target guard dryrun: estimated limit={args.walk_estimated_torque_limit_nm:g} Nm, "
              f"rate={args.walk_target_rate_limit_rad_s:g} rad/s, "
              f"limited={int(limited.limited.sum())}/12, "
              f"max estimated PD={np.max(np.abs(limited.limited_pd_nm)):.3f} Nm")

    print(f"checkpoint:             {args.checkpoint}")
    print(f"policy heading:         {'REVERSED (camera side = front)' if getattr(args, 'reverse_heading', False) else 'forward'}")
    dry_depth = getattr(actor, "depth_source", None)
    if dry_depth is not None:
        frame = dry_depth.frame()
        status = getattr(dry_depth, "last_status", {})
        print(f"depth source:           {dry_depth.name} {getattr(dry_depth, 'info', '')}")
        print(f"depth frame:            range [{float(frame.min()):.3f}, {float(frame.max()):.3f}] "
              f"mean {float(frame.mean()):.3f}  age {status.get('depth_age_ms', '-')} ms  "
              f"fallback {status.get('depth_fallback', '-')}")
    print(
        f"policy joint frame:     {args.policy_joint_frame} "
        f"(sign {' '.join(f'{value:+.0f}' for value in sign)})"
    )
    print(f"estimated base_lin_vel: {v_body}")
    print(f"projected_gravity:      {g_body}")
    print(f"observation ({obs.shape[0]} dims): {obs}")
    print(f"raw action:              {action}")
    print("resulting joint targets (deg), by name:")
    for name, target in zip(JOINT_NAMES, targets, strict=True):
        print(f"  {name:14s} {math.degrees(target):7.1f}")
    print("\ndryrun: nothing was sent. Re-run with --mode hold, then --mode walk.")
    return 0


async def run_hold(link: Link, args: argparse.Namespace) -> int:
    motor_ids, _ = joint_mapping()
    snapshot = await link.wait_for_snapshot()
    problems = check_ready(snapshot, motor_ids)
    if problems:
        print("not ready:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    targets = measured_positions(snapshot, motor_ids)
    try:
        await arm(link, args.kp, args.kd)
    except Exception as exc:  # noqa: BLE001 - already disarmed by arm()
        print(f"could not arm: {exc}", file=sys.stderr)
        return 1
    print(f"holding the measured pose for {args.duration:.1f}s -- Ctrl-C to stop")
    max_error_rad = math.radians(args.max_error_deg)
    deadline = time.monotonic() + args.duration
    try:
        while time.monotonic() < deadline:
            snapshot = link.fresh_snapshot()
            watchdog(snapshot, motor_ids, targets, max_error_rad)
            await asyncio.sleep(0.1)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"\nABORT: {exc}", file=sys.stderr)
        await disarm(link, emergency=True)
        return 1
    print("\ndropping torque")
    await disarm(link)
    return 0


def run_metadata(args: argparse.Namespace, sign: np.ndarray) -> dict:
    """Everything an offline replay of the log needs and cannot recover from
    the rows: which network produced the actions, in which joint frame, under
    which gains, against which stance."""
    checkpoint = Path(args.checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "policy_joint_frame": args.policy_joint_frame,
        "omni": get_profile(args) is V19 or bool(args.omni),
        "policy_profile": args.policy_profile,
        "policy_heading": ("reversed: policy front = physical rear; FL<->RR, FR<->RL, "
                           "angles negated, body x/y negated; obs/action logged physical, "
                           "command in policy frame") if getattr(args, "reverse_heading", False)
                          else "forward",
        "command_ranges": command_ranges(args),
        "vx_range": list(command_ranges(args)["vx"]),
        "joint_sign": [float(value) for value in sign],
        "joint_names": list(JOINT_NAMES),
        "default_joint_pos_motor_frame": [float(q) for q in _DEFAULT_JOINT_POS],
        "action_scale": float(get_profile(args).action_scale),
        "joint_vel_obs_scale": float(get_profile(args).joint_vel_scale),
        "policy_hz": float(POCHI_TASK_SPEC.control.policy_hz),
        "obs_layout": [{"name": name, "dim": dim} for name, dim in obs_layout(get_profile(args))],
        "kp": float(args.kp),
        "kd": float(args.kd),
        "damping_kd": float(args.damping_kd),
        "walk_target_guard": {
            "version": 1, "scope": "walk policy targets only",
            "runtime_profile": getattr(args, "_walk_target_guard_profile", "custom"),
            "training_condition": getattr(args, "_walk_target_guard_training", None),
            "estimated_torque_limit_nm": float(args.walk_estimated_torque_limit_nm),
            "target_rate_limit_rad_s": float(args.walk_target_rate_limit_rad_s),
            "formula": "kp*(target-q)-kd*qdot; zero target velocity and feedforward",
            "conflict_priority": "estimated torque band over target slew band",
            "hardware_current_limit": False,
        },
        "max_error_deg": float(args.max_error_deg),
        "contact_torque_threshold": float(args.contact_torque_threshold),
        "imu_stationary_reset": (_imu_reset(args).metadata() if _imu_reset(args) is not None
                                 else {"enabled": False}),
        "state_estimator_version": BodyVelocityEstimator.version,
        "state_estimator_config": asdict(StateEstimatorConfig(
            contact_torque_threshold_nm=args.contact_torque_threshold)),
        "gait_period_s": (1 / get_profile(args).frequency_hz
                          if get_profile(args).frequency_hz else None),
        "depth_source": _depth_source_metadata(getattr(args, "_loaded_actor", None)),
        "phase_reset_on_stop": get_profile(args).reset_on_stop,
        "action_clip": get_profile(args).action_clip,
        "pose_buttons": pose_button_mapping(args.pose_button),
        "pose_durations_s": {"entry": args.pose_entry_duration,
                             "stand_crouch": args.stand_crouch_duration,
                             "crouch_down": args.crouch_down_duration,
                             "auto_hold": args.auto_squat_hold},
        "started_unix": time.time(),
    }


def _depth_source_metadata(actor) -> dict | None:
    source = getattr(actor, "depth_source", None)
    if source is None:
        return None
    meta = {"name": source.name, "path": str(getattr(source, "path", "")),
            "refresh_every_ticks": actor.refresh_every}
    if hasattr(source, "depth_scale"):  # live camera
        meta.update(camera=source.info, depth_scale_m=source.depth_scale,
                    max_age_s=source.max_age_s,
                    fallback=source.fallback.name, preprocessing="deploy_example.preprocess_realsense_depth, rot90 k=+1")
    return meta


from async_csv import AsyncCsvWriter
from fault_diagnostics import diagnostic_columns, diagnostic_values

TIMING_COLUMNS = ("sequence", "created_ns", "received_ns", "spi_sent_ns", "echo_ns",
                  "state_rx_ns", "server_sent_ns", "policy_received_ns")


class TickLogger:
    """Per-tick CSV log of the walk loop -- one row per 50 Hz control tick,
    for diagnosing things a 0.5s status line can't show (a single-tick
    tracking-error spike, exactly what tripped the watchdog above)."""

    def __init__(self, path: str, *, metadata: dict) -> None:
        # Everything that is constant for the run goes in a sidecar rather than
        # into every row: which checkpoint, which joint frame, which gains.
        # A log that does not say those cannot be replayed offline, which is
        # the whole point of having it.
        Path(path).with_suffix(".meta.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
        # Held open for the loop's lifetime and closed in its `finally`, not a
        # `with` block -- the loop calls `.log()` many times before `.close()`.
        self._file = open(path, "w", newline="")  # noqa: SIM115
        self._writer = AsyncCsvWriter(self._file)
        self._last_elapsed = 0.0
        self._columns = (
            ["t", "wall_clock", "mode", "cmd_vx", "cmd_vy", "cmd_wz"]
            + ["v_est_x", "v_est_y", "v_est_z"]
            + ["gyro_x", "gyro_y", "gyro_z"]
            + ["gravity_x", "gravity_y", "gravity_z"]
            + ["max_tracking_error_deg"]
            + [f"pos_{name}" for name in JOINT_NAMES]
            + [f"vel_{name}" for name in JOINT_NAMES]
            + [f"torque_{name}" for name in JOINT_NAMES]
            + [f"target_{name}" for name in JOINT_NAMES]
            + [f"action_{name}" for name in JOINT_NAMES]
            + [f"obs_{index}" for index in range(OBS_DIM)]
            + [f"accel_{axis}" for axis in "xyz"]
            + [f"quat_{axis}" for axis in "wxyz"]
            + [f"v_raw_{axis}" for axis in "xyz"]
            + [f"contact_{leg}" for leg in ("FL", "FR", "RL", "RR")]
            + [f"odom_used_{leg}" for leg in ("FL", "FR", "RL", "RR")]
            + ["odom_candidates", "odom_innovation_m_s", "odom_disagreement_m_s",
               "odom_age_s", "state_age_ms"]
            + [f"motor_age_ms_{name}" for name in JOINT_NAMES]
            + [f"ack_{key}" for key in TIMING_COLUMNS]
            + ["estimator_compute_ms", "policy_compute_ms"]
            + ["depth_age_ms", "depth_fallback"]
            + diagnostic_columns(JOINT_NAMES)
            + limit_columns(JOINT_NAMES)
            + ["imu_reset_count", "imu_reset_reason"]
            + [f"imu_raw_gyro_{axis}" for axis in "xyz"]
            + [f"imu_raw_accel_{axis}" for axis in "xyz"]
            + [f"imu_gyro_bias_{axis}" for axis in "xyz"]
            + [f"imu_accel_bias_{axis}" for axis in "xyz"]
            + [f"iq_current_a_{name}" for name in JOINT_NAMES]
        )
        self._writer.writerow(self._columns)

    def log(
        self,
        *,
        elapsed: float,
        mode: str,
        command: np.ndarray,
        v_body: np.ndarray,
        gyro: np.ndarray,
        gravity_body: np.ndarray,
        positions: np.ndarray,
        velocities: np.ndarray,
        torques: np.ndarray,
        previous_targets: np.ndarray,
        new_targets: np.ndarray,
        action: np.ndarray | None,
        obs: np.ndarray | None,
        accel: np.ndarray | None = None,
        quaternion: np.ndarray | None = None,
        estimator: BodyVelocityEstimator | None = None,
        snapshot: dict | None = None,
        limit_result=None,
        event="",
        abort_reason="",
    ) -> None:
        """One row per tick, including damping ticks -- a gap in `t` used to be
        the only trace those left, which made a log impossible to line up with
        wall-clock events.  `action`/`obs` are None on those (no policy ran);
        the columns stay, empty."""
        self._last_elapsed = elapsed
        max_error_deg = float(np.degrees(np.abs(positions - previous_targets)).max())
        diag = estimator.diagnostics if estimator is not None else {}
        motor_ids, _ = joint_mapping()
        by_id = {m["id"]: m for m in (snapshot or {}).get("motors", [])}
        extra = (
            list(accel) if accel is not None else [""] * 3
        ) + (list(quaternion) if quaternion is not None else [""] * 4)
        extra += list(diag.get("raw_velocity", [""] * 3))
        extra += [int(x) if x != "" else "" for x in diag.get("contacts", [""] * 4)]
        extra += [int(x) if x != "" else "" for x in diag.get("used_legs", [""] * 4)]
        extra += [diag.get(k, "") for k in (
            "candidate_count", "innovation_norm_m_s", "leg_disagreement_m_s",
            "last_correction_age_s")]
        extra += [(snapshot or {}).get("stateAgeMs", "")]
        extra += [by_id.get(i, {}).get("ageMs", "") for i in motor_ids]
        extra += [(snapshot or {}).get("controlTiming", {}).get(key, "") for key in TIMING_COLUMNS]
        extra += [(snapshot or {}).get("tickTiming", {}).get(key, "") for key in ("estimator_ms", "policy_ms")]
        extra += [(snapshot or {}).get("depthStatus", {}).get(key, "") for key in ("depth_age_ms", "depth_fallback")]
        faults = diagnostic_values(snapshot, motor_ids, JOINT_NAMES)
        faults.update(event=event, abort_reason=abort_reason)
        extra += [faults.get(key, "") for key in diagnostic_columns(JOINT_NAMES)]
        extra += limit_values(limit_result) if limit_result is not None else [""] * len(limit_columns(JOINT_NAMES))
        reset = (snapshot or {}).get("imuReset", {})
        extra += [reset.get("count", ""), (reset.get("last_event") or {}).get("reason", "")]
        for field in ("raw_gyro", "raw_accel", "gyro_bias_rad_s", "accel_bias_m_s2"):
            extra += reset.get(field, [""]*3)
        extra += [by_id.get(i, {}).get("iqCurrentA") for i in motor_ids]
        self._writer.writerow(
            [elapsed, time.time(), mode, *command, *v_body, *gyro, *gravity_body]
            + [max_error_deg]
            + list(positions)
            + list(velocities)
            + list(torques)
            + list(new_targets)
            + (list(action) if action is not None else [""] * len(JOINT_NAMES))
            + (list(obs) + [""] * (OBS_DIM - len(obs)) if obs is not None else [""] * OBS_DIM)
            + extra
        )
        # Row serialization and flush run on a bounded background writer.
        # Normal abort cleanup drains the queue after torque has been disabled.

    def close(self, *, elapsed=None, reason="", snapshot=None, received_faults=None) -> None:
        final_row = None
        if elapsed is not None:
            elapsed = max(elapsed, self._last_elapsed)
            motor_ids, _ = joint_mapping()
            values = diagnostic_values(snapshot, motor_ids, JOINT_NAMES, received_faults)
            values.update(t=elapsed, wall_clock=time.time(), mode="shutdown",
                          cmd_vx=0.0, cmd_vy=0.0, cmd_wz=0.0,
                          event="shutdown", abort_reason=reason)
            by_id = {m["id"]: m for m in (snapshot or {}).get("motors", [])}
            values.update({f"iq_current_a_{name}": by_id.get(i, {}).get("iqCurrentA")
                           for i, name in zip(motor_ids, JOINT_NAMES, strict=True)})
            final_row = [values.get(key, "") for key in self._columns]
        self._writer.close(final_row=final_row)
        if self._writer.dropped_rows or self._writer.error:
            print(f"CSV output: dropped={self._writer.dropped_rows} error={self._writer.error}", file=sys.stderr)


async def _set_gains(link: Link, kp: float, kd: float) -> None:
    """Change the MIT-mode gains on already-armed motors, live -- the same
    message ``arm()`` sends before its own enable step, without touching
    torque-enable state. Used to drop into/out of damping mode (kp=0) inside
    the walk loop without a disarm/rearm cycle."""
    await link.send({"type": "gains", "kp": kp, "kd": kd})


async def _set_damping(link, args, enabled, *, gamepad=None, teleop=None):
    """Switch gains without disarming; restore stiffness only on a live-pose target."""
    if enabled:
        await _set_gains(link, 0.0, args.damping_kd)
    motor_ids, _ = joint_mapping()
    targets = measured_positions(link.fresh_snapshot(), motor_ids)
    await send_targets(link, motor_ids, targets)
    if not enabled:
        await _set_gains(link, args.kp, args.kd)
        if gamepad:
            gamepad.require_deadman_release()
    if teleop:
        teleop.handle_key(" ")
    print(
        f"\ndamping mode {'ON' if enabled else 'OFF'} "
        f"(kp={0 if enabled else args.kp:g}, "
        f"kd={args.damping_kd if enabled else args.kd:g})"
    )
    return targets


async def _abort_damping_loop(link, args, motor_ids, reason, *, keys=None,
                              logger=None, elapsed=0.0):
    """Keep the controller and diagnostics alive after abort; q is the only action.

    Motor survival / no-reenable are enforced independently by the STM firmware. Loss of
    this control link makes the server ask the STM to hold the targets.
    """
    loop = asyncio.get_running_loop()
    own_keys = keys is None
    own_logger = logger is None and bool(args.log_file)
    if own_keys:
        keys = asyncio.Queue()
        loop.add_reader(sys.stdin.fileno(), lambda: keys.put_nowait(sys.stdin.read(1)))
    try:
        link.fresh_snapshot()  # Do not attempt continued operation on a dead link.
        await link.send({"type": "faultDamping"})
        if own_logger:
            try:
                logger = TickLogger(args.log_file, metadata=run_metadata(args, frame_sign(args.policy_joint_frame)))
            except Exception as exc:
                print(f"fault damping CSV unavailable: {exc}", file=sys.stderr)
                own_logger = False
        log_failed = False
        print("\nABORT -> FAULT DAMPING: kp=0, kd=3; walking/poses locked. "
              "[q] / Ctrl-C: torque OFF and quit", flush=True)
        with _raw_terminal():
            while True:
                while not keys.empty():
                    if keys.get_nowait().lower() in ("q", "\x03"):
                        await disarm(link)
                        return 130
                snapshot = link.fresh_snapshot()
                await link.send({"type": "controlHeartbeat"})
                if logger and not log_failed:
                    by_id = {m['id']: m for m in snapshot.get('motors', [])}
                    def values(field):
                        return np.array([by_id.get(i, {}).get(field)
                                         if by_id.get(i, {}).get(field) is not None else np.nan
                                         for i in motor_ids])
                    positions = values('positionRad')
                    try:
                        logger.log(elapsed=elapsed, mode="fault-damping", command=np.zeros(3),
                                   v_body=np.full(3, np.nan), gyro=np.full(3, np.nan),
                                   gravity_body=np.full(3, np.nan), positions=positions,
                                   velocities=values('velocityRadS'), torques=values('torqueNm'),
                                   previous_targets=positions, new_targets=positions,
                                   action=None, obs=None, snapshot=snapshot,
                                   event="fault-damping", abort_reason=reason)
                    except Exception as exc:
                        log_failed = True
                        print(f"fault damping CSV disabled: {exc}", file=sys.stderr)
                elapsed += .02
                await asyncio.sleep(.02)
    except KeyboardInterrupt:
        await disarm(link)
        return 130
    except Exception as exc:
        print(f"\nfault damping unavailable: {exc} -- torque OFF", file=sys.stderr)
        await disarm(link, emergency=True)
        return 1
    finally:
        if own_keys:
            loop.remove_reader(sys.stdin.fileno())
        if own_logger:
            received = getattr(link, 'received_faults', None)
            logger.close(elapsed=elapsed, reason=reason, snapshot=getattr(link, 'snapshot', None),
                         received_faults=received.by_motor if received is not None else None)


async def _walk_loop(
    link: Link,
    args: argparse.Namespace,
    motor_ids: list[int],
    initial_targets: np.ndarray,
    gamepad: Gamepad | None = None,
) -> int:
    """The policy loop itself, at 50 Hz. Shared by ``run_walk`` (robot already
    standing when this is called) and ``run_standup_then_walk`` (robot has
    just finished standing up, on the *same* armed connection -- torque is
    never dropped between the two)."""
    actor = getattr(args, "_loaded_actor", None)
    if actor is None:
        actor = load_walk_policy(args)
    estimator = BodyVelocityEstimator(
        StateEstimatorConfig(contact_torque_threshold_nm=args.contact_torque_threshold)
    )
    profile = get_profile(args)
    # Constructing the clock also resets a recurrent policy at the hand-over.
    clock = PhaseClock(profile, on_reset=getattr(actor, "reset_state", None))
    ranges = command_ranges(args)
    vx_range = ranges["vx"]
    teleop = Teleop(ranges=ranges)
    web_joystick = WebJoystick.from_environment()
    control_dt = 1.0 / POCHI_TASK_SPEC.control.policy_hz
    max_error_rad = math.radians(args.max_error_deg)
    sign = frame_sign(args.policy_joint_frame)

    print(
        f"policy joint frame: {args.policy_joint_frame} "
        f"(sign {' '.join(f'{value:+.0f}' for value in sign)})"
    )
    if getattr(args, "reverse_heading", False):
        print("policy heading: REVERSED -- the camera side (physical rear) is the front")
    depth_source = getattr(actor, "depth_source", None)
    depth_stale = False
    if depth_source is not None:
        print(f"depth source: {depth_source.name}")
    print(f"vx range: {vx_range[0]:+.2f} to {vx_range[1]:+.2f} m/s")
    if args.walk_estimated_torque_limit_nm or args.walk_target_rate_limit_rad_s:
        print(f"walk target guard: estimated PD limit={args.walk_estimated_torque_limit_nm:g} Nm, "
              f"target rate={args.walk_target_rate_limit_rad_s:g} rad/s; "
              "torque band wins conflicts; not a hardware current limit")
        guard_training = getattr(args, "_walk_target_guard_training", None)
        if guard_training is not None and not guard_training["matches_runtime"]:
            print("walk target guard: operator-selected runtime profile; "
                  "model was trained at 8 Nm / 3 rad/s")
    print(
        "[i]/[k] forward +/-   [u]/[o] sideways +/-   [j]/[l] turn +/-\n"
        "[g] walk slowly (0.10 m/s fwd)   [space] stop   [d] damping   [q] quit\n"
        "[1] stand [2] crouch [3] down [4] auto squat [r] return to walking"
    )
    logger = (
        TickLogger(args.log_file, metadata=run_metadata(args, sign))
        if args.log_file
        else None
    )
    if logger:
        print(f"logging every tick to {args.log_file}")

    loop = asyncio.get_event_loop()
    keys: asyncio.Queue[str] = asyncio.Queue()
    loop.add_reader(sys.stdin.fileno(), lambda: keys.put_nowait(sys.stdin.read(1)))
    gamepad = gamepad if gamepad is not None else _open_gamepad(args)
    if gamepad:

        def _read_gamepad() -> None:
            for notice in gamepad.poll():
                print(f"\n{notice}")
            if not gamepad.connected:
                loop.remove_reader(gamepad.fileno())

        loop.add_reader(gamepad.fileno(), _read_gamepad)

    last_action = np.zeros(12)
    targets = initial_targets.copy()
    elapsed = 0.0
    next_tick = time.monotonic()
    last_report = 0.0
    damping = False
    shutdown_reason = "loop exited"
    shutdown_snapshot = None
    _, pose_limits = joint_mapping()
    motion = GamepadPoseController(args, pose_limits)
    try:
        with _raw_terminal():
            while True:
                snapshot = link.fresh_snapshot()
                if snapshot.get("faultDamping", False):
                    raise RuntimeError("firmware entered fault damping")
                if snapshot.get("hold", False):
                    raise RuntimeError("the STM is holding the targets after an error")
                if web_joystick:
                    web_joystick.poll()
                    if web_joystick.changed:
                        teleop.handle_key(" ")
                        if gamepad:
                            gamepad.require_deadman_release()
                pose_actions = (getattr(gamepad, "consume_pose_actions", lambda: [])()
                                if gamepad else [])
                if gamepad and gamepad.consume_damping_toggle():
                    keys.put_nowait("d")
                    pose_actions.clear()  # START takes priority over simultaneous face buttons.
                damping_changed = False
                while not keys.empty():
                    key = keys.get_nowait()
                    if key.lower() == "q" or key == "\x03":
                        raise KeyboardInterrupt
                    if web_joystick and key.lower() in ("d", " ", "1", "2", "3", "4", "r"):
                        web_joystick.disarm()
                    if key.lower() == "d":
                        damping = not damping
                        damping_changed = True
                        motion.cancel_for_damping()
                        targets = await _set_damping(
                            link, args, damping, gamepad=gamepad, teleop=teleop
                        )
                        last_action = np.zeros(12)
                        clock.reset()
                        estimator.reset()
                        if not damping and motion.active:
                            motion.resume_from_damping(targets, resume_walk=False)
                        continue
                    pose_action = {"1": "stand", "2": "crouch", "3": "down",
                                   "4": "auto-squat", "r": "walk"}.get(key.lower())
                    if pose_action:
                        pose_actions.append(pose_action)
                    elif key == " " and motion.active:
                        motion.pause()
                    elif not motion.active:
                        teleop.handle_key(key.lower() if key != " " else " ")
                if not damping and not damping_changed:
                    for action in pose_actions:
                        print("\n-> " + motion.request(action, targets))
                        teleop.handle_key(" ")
                        if web_joystick:
                            web_joystick.disarm()
                        if gamepad:
                            gamepad.require_deadman_release()
                        last_action = np.zeros(12)
                        clock.reset()
                        estimator.reset()
                if motion.active:
                    teleop.command = np.zeros(3)
                    if gamepad and not gamepad.connected:
                        motion.pause()
                elif web_joystick and web_joystick.claimed:
                    teleop.command = web_joystick.command(ranges)
                    if gamepad:
                        gamepad.require_deadman_release()
                elif gamepad:
                    teleop.update_gamepad(gamepad)

                if damping:
                    teleop.command = np.zeros(3)
                    clock.reset()
                    snapshot = link.fresh_snapshot()
                    positions = measured_positions(snapshot, motor_ids)
                    await send_targets(link, motor_ids, positions)
                    targets = positions
                    if logger:
                        # Damping mode is the fallback the operator reaches
                        # for when something is already wrong, so logging it
                        # must not be able to abort it: a dead IMU here costs
                        # three columns, not the robot's torque.
                        try:
                            quaternion, gyro, _ = _walk_imu_reading(snapshot, args)
                            gravity = gravity_direction_body(quaternion)
                        except RuntimeError:
                            gyro = gravity = np.full(3, np.nan)
                        logger.log(
                            elapsed=elapsed,
                            mode="damping",
                            command=teleop.command,
                            v_body=np.zeros(3),
                            gyro=gyro,
                            gravity_body=gravity,
                            positions=positions,
                            velocities=measured_velocities(snapshot, motor_ids),
                            torques=measured_torques(snapshot, motor_ids),
                            previous_targets=positions,
                            new_targets=positions,
                            action=None,
                            obs=None,
                        )
                    now = time.monotonic()
                    if now - last_report >= 0.5:
                        last_report = now
                        print(f"  t={elapsed:6.2f}s  DAMPING (kp=0)", end="\r")
                    elapsed += control_dt
                    next_tick += control_dt
                    sleep_for = next_tick - time.monotonic()
                    if sleep_for > 0:
                        await asyncio.sleep(sleep_for)
                    else:
                        next_tick = time.monotonic()
                    continue

                if motion.active:
                    snapshot = link.fresh_snapshot()
                    if not snapshot.get("allTorqueEnabled", False):
                        raise RuntimeError("torque lost during scripted pose")
                    positions = measured_positions(snapshot, motor_ids)
                    watchdog(snapshot, motor_ids, targets, max_error_rad)
                    previous_targets = targets.copy()
                    tracking_ok = np.max(np.abs(positions-targets)) < math.radians(5)
                    targets, returned = motion.act(positions, control_dt, tracking_ok=tracking_ok)
                    _down_imu_reset(args, motion, snapshot, estimator, motor_ids, tracking_ok)
                    if logger:
                        try:
                            quaternion, gyro, accel = _walk_imu_reading(snapshot, args)
                            gravity = gravity_direction_body(quaternion)
                        except RuntimeError:
                            quaternion = accel = None
                            gyro = gravity = np.full(3, np.nan)
                        logger.log(
                            elapsed=elapsed, mode=motion.label, command=np.zeros(3),
                            v_body=np.zeros(3), gyro=gyro, gravity_body=gravity,
                            positions=positions, velocities=measured_velocities(snapshot, motor_ids),
                            torques=measured_torques(snapshot, motor_ids),
                            previous_targets=previous_targets, new_targets=targets,
                            action=None, obs=None, accel=accel, quaternion=quaternion, snapshot=snapshot,
                        )
                    await send_targets(link, motor_ids, targets)
                    if returned:
                        last_action = np.zeros(12)
                        clock.reset()
                        estimator.reset()
                        teleop.handle_key(" ")
                        if web_joystick:
                            web_joystick.disarm()
                        if gamepad:
                            gamepad.require_deadman_release()
                        print("\nstanding -- walk policy resumed; release LB before moving")
                    now = time.monotonic()
                    if now-last_report >= 0.5:
                        last_report = now
                        print(f"  t={elapsed:6.2f}s  {motion.label}", end="\r")
                    elapsed += control_dt
                    next_tick += control_dt
                    sleep_for = next_tick-time.monotonic()
                    if sleep_for > 0:
                        await asyncio.sleep(sleep_for)
                    else:
                        next_tick = time.monotonic()
                    continue

                snapshot = link.fresh_snapshot()

                positions = measured_positions(snapshot, motor_ids)
                velocities = measured_velocities(snapshot, motor_ids)
                torques = measured_torques(snapshot, motor_ids)
                quaternion, gyro, accel = _walk_imu_reading(snapshot, args)

                estimator_started = time.monotonic_ns()
                v_body = estimator.step(
                    accel_body=accel,
                    gyro_body=gyro,
                    quaternion_wxyz=quaternion,
                    joint_pos=positions,
                    joint_vel=velocities,
                    joint_torque=torques,
                    dt=control_dt,
                )
                estimator_ms = (time.monotonic_ns() - estimator_started) / 1e6
                g_body = gravity_direction_body(quaternion)
                obs = build_observation(
                    base_lin_vel=v_body,
                    base_ang_vel=gyro,
                    gravity_body=g_body,
                    command=teleop.command,
                    joint_pos=positions,
                    joint_vel=velocities,
                    last_action=last_action,
                    elapsed_s=elapsed,
                    sign=sign,
                    phase=clock.observation(teleop.command),
                    joint_vel_scale=profile.joint_vel_scale,
                )
                policy_started = time.monotonic_ns()
                action = policy_action(actor, obs, profile)
                snapshot["tickTiming"] = dict(estimator_ms=estimator_ms, policy_ms=(time.monotonic_ns()-policy_started)/1e6)
                depth_status = getattr(depth_source, "last_status", None)
                if depth_status is not None:
                    snapshot["depthStatus"] = depth_status
                    if depth_status["depth_fallback"] != "" and bool(depth_status["depth_fallback"]) != depth_stale:
                        depth_stale = bool(depth_status["depth_fallback"])
                        print("depth camera STALE -- feeding the flat-ground image" if depth_stale
                              else "depth camera frames back", flush=True)
                last_action = action
                previous_targets = targets
                policy_targets = joint_targets(action, sign, profile.action_scale)
                limited = limit_walk_targets(
                    policy_targets, positions, velocities, previous_targets,
                    kp=args.kp, kd=args.kd,
                    torque_limit_nm=args.walk_estimated_torque_limit_nm,
                    rate_limit_rad_s=args.walk_target_rate_limit_rad_s,
                    dt=control_dt, joint_limits=pose_limits,
                )
                targets = limited.targets

                if logger:
                    logger.log(
                        elapsed=elapsed,
                        mode="walk",
                        command=teleop.command,
                        v_body=v_body,
                        gyro=gyro,
                        gravity_body=g_body,
                        positions=positions,
                        velocities=velocities,
                        torques=torques,
                        previous_targets=previous_targets,
                        new_targets=targets,
                        action=action,
                        obs=obs,
                        accel=accel,
                        quaternion=quaternion,
                        estimator=estimator,
                        snapshot=snapshot,
                        limit_result=limited,
                    )

                # Checked here, after everything above is already computed
                # (and logged) for this tick, rather than at the top of the
                # loop -- the only effect of the ordering is that the tick
                # that trips it still gets logged, for exactly this kind of
                # after-the-fact diagnosis.
                watchdog(snapshot, motor_ids, previous_targets, max_error_rad)
                await send_targets(link, motor_ids, targets)
                clock.advance(teleop.command, control_dt)

                now = time.monotonic()
                if now - last_report >= 0.5:
                    last_report = now
                    print(
                        f"  t={elapsed:6.2f}s  cmd=({teleop.command[0]:+.3f},"
                        f"{teleop.command[1]:+.3f},{teleop.command[2]:+.3f})  "
                        + (
                            f"pad={'ON ' if gamepad.deadman else 'off'} "
                            f"lim={gamepad.speed_limit * 100:3.0f}%  "
                            if gamepad
                            else ""
                        )
                        + f"v_est=({v_body[0]:+.3f},{v_body[1]:+.3f},{v_body[2]:+.3f})"
                        + (f" guard={int(limited.limited.sum())}/12"
                           f" rate_override={int(limited.rate_overridden.sum())}"
                           if args.walk_estimated_torque_limit_nm or args.walk_target_rate_limit_rad_s else ""),
                        end="\r",
                    )

                elapsed += control_dt
                next_tick += control_dt
                sleep_for = next_tick - time.monotonic()
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)
                else:
                    next_tick = time.monotonic()
    except KeyboardInterrupt:
        shutdown_reason = "interrupted"
        shutdown_snapshot = getattr(link, "snapshot", None) or locals().get("snapshot")
        print("\ninterrupted -- dropping torque")
        await disarm(link)
        return 130
    except Exception as exc:  # noqa: BLE001 - any surprise means stop the robot
        shutdown_reason = f"ABORT: {exc}"
        shutdown_snapshot = getattr(link, "snapshot", None) or locals().get("snapshot")
        print(f"\nABORT: {exc}", file=sys.stderr)
        return await _abort_damping_loop(link, args, motor_ids, shutdown_reason,
                                         keys=keys, logger=logger, elapsed=elapsed)
    finally:
        loop.remove_reader(sys.stdin.fileno())
        if web_joystick:
            web_joystick.close()
        if gamepad:
            if gamepad.connected:
                loop.remove_reader(gamepad.fileno())
            gamepad.close()
        if logger:
            received = getattr(link, "received_faults", None)
            logger.close(elapsed=elapsed, reason=shutdown_reason,
                         snapshot=getattr(link, "snapshot", None) or shutdown_snapshot,
                         received_faults=received.by_motor if received is not None else None)


def _open_gamepad(args: argparse.Namespace) -> Gamepad | None:
    if args.joystick == "none":
        return None
    if not Path(args.joystick).exists():
        print(f"no gamepad at {args.joystick} -- keyboard only")
        return None
    try:
        gamepad = Gamepad(args.joystick, speed_limit=args.joystick_speed_limit,
                          pose_buttons=pose_button_mapping(args.pose_button))
    except OSError as exc:
        print(f"cannot open gamepad {args.joystick} ({exc}) -- keyboard only")
        return None
    print(
        f"gamepad: {gamepad.name} ({args.joystick}) -- owns the velocity command; "
        "hold [LB] to move, [START] = damping ON/OFF, D-pad up/down = speed limit "
        f"(now {gamepad.speed_limit * 100:.0f} %)"
    )
    print("pose buttons: " + ", ".join(f"[{b}]={a}" for b, a in gamepad.pose_buttons.items()))
    return gamepad


async def run_command_test(args):
    """Read the controller and infer on synthetic stance; no motor connection."""
    actor = getattr(args, "_loaded_actor", None)
    if actor is None:
        actor = load_walk_policy(args)
    profile = get_profile(args)
    clock = PhaseClock(profile, on_reset=getattr(actor, "reset_state", None))
    gamepad = _open_gamepad(args)
    if gamepad is None:
        print("command-test requires an available joystick", file=sys.stderr)
        return 1
    teleop = Teleop(ranges=command_ranges(args))
    dt = 1 / POCHI_TASK_SPEC.control.policy_hz
    sign = frame_sign(args.policy_joint_frame)
    last_action = np.zeros(12)
    start = next_tick = time.monotonic()
    report_at = 0.0
    samples = []
    damping = False
    print("COMMAND TEST: synthetic robot state; motor transport is not opened", flush=True)
    print(f"profile={profile.name} inference_hz={1/dt:g} phase_hz={profile.frequency_hz or 0:g}", flush=True)
    try:
        while time.monotonic() - start < args.duration:
            for notice in gamepad.poll():
                print(notice, flush=True)
            if gamepad.consume_damping_toggle():
                damping = not damping
                teleop.handle_key(" ")
                clock.reset()
                last_action = np.zeros(12)
                if not damping:
                    gamepad.require_deadman_release()
                print(f"SIMULATED damping {'ON' if damping else 'OFF'}", flush=True)
            teleop.update_gamepad(gamepad)
            if damping:
                teleop.command = np.zeros(3)
            phase = clock.observation(teleop.command)
            obs = build_observation(
                base_lin_vel=np.zeros(3), base_ang_vel=np.zeros(3),
                gravity_body=np.array([0., 0., -1.]), command=teleop.command,
                joint_pos=_DEFAULT_JOINT_POS.copy(), joint_vel=np.zeros(12),
                last_action=last_action, elapsed_s=0., sign=sign, phase=phase,
                joint_vel_scale=profile.joint_vel_scale,
            )
            inference_start = time.monotonic()
            last_action = np.zeros(12) if damping else policy_action(actor, obs, profile)
            pose_actions = getattr(gamepad, "consume_pose_actions", lambda: [])()
            if pose_actions:
                print("INPUT ONLY pose actions: " + ", ".join(pose_actions), flush=True)
            sample = dict(pose_actions=pose_actions, damping=damping, kp=0.0 if damping else args.kp,
                kd=args.damping_kd if damping else args.kd, t=time.monotonic()-start, connected=gamepad.connected,
                deadman=gamepad.deadman, speed_limit=gamepad.speed_limit,
                command=teleop.command.tolist(), observation_command=obs[9:12].tolist(),
                phase=phase.tolist(), inference_ms=(time.monotonic()-inference_start)*1000)
            samples.append(sample)
            if sample["t"] - report_at >= .25:
                report_at = sample["t"]
                print(json.dumps(sample), flush=True)
            clock.advance(teleop.command, dt)
            next_tick += dt
            await asyncio.sleep(max(0, next_tick-time.monotonic()))
        return 0
    finally:
        gamepad.close()
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(dict(
                mode="command-test", motor_transport_opened=False,
                policy_profile=profile.name, gamepad=gamepad.name,
                command_ranges=teleop.ranges, samples=samples), indent=2) + "\n")


async def run_walk(link: Link, args: argparse.Namespace) -> int:
    motor_ids, _ = joint_mapping()
    snapshot = await link.wait_for_snapshot()
    problems = check_ready(snapshot, motor_ids)
    if problems:
        print("not ready:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    snapshot = await _startup_imu_reset(link, args, motor_ids)

    start = measured_positions(snapshot, motor_ids)
    offset_deg = np.degrees(np.abs(start - _DEFAULT_JOINT_POS))
    if offset_deg.max() > STANCE_TOLERANCE_DEG:
        worst = JOINT_NAMES[int(offset_deg.argmax())]
        print(
            f"refusing to walk: {worst} is {offset_deg.max():.1f} deg from the default "
            f"stance (tolerance {STANCE_TOLERANCE_DEG:.0f} deg). This checkpoint has no "
            "get-up behaviour -- stand the robot up first (run_standup_hardware.py), or "
            "use --mode standup-walk to do both in one connection."
        )
        return 1

    try:
        await arm(link, args.kp, args.kd)
    except Exception as exc:  # noqa: BLE001 - already disarmed by arm()
        print(f"could not arm: {exc}", file=sys.stderr)
        return 1

    return await _walk_loop(link, args, motor_ids, initial_targets=start)


async def _standup_loop(link, args, motor_ids, limits, start, standup_cfg, gamepad):
    """START pauses the standing ramp in damping; another press restarts from live pose."""
    controller = StandUpController(standup_cfg)
    controller.reset(start)
    control_dt = 1.0 / POCHI_TASK_SPEC.control.policy_hz
    max_error_rad = math.radians(args.max_error_deg)
    targets = start.copy()
    elapsed = 0.0
    next_tick = time.monotonic()
    damping = False
    while elapsed < standup_cfg.total_duration_s + args.hold_s:
        if gamepad:
            for notice in gamepad.poll():
                print(notice)
            pending = getattr(gamepad, "consume_pose_actions", lambda: [])()
            if pending:
                print("pose buttons are available after initial stand-up; ignored: " + ", ".join(pending))
            if gamepad.consume_damping_toggle():
                if damping:
                    live_pose = measured_positions(link.fresh_snapshot(), motor_ids)
                    _, worst = preflight_trajectory(live_pose, standup_cfg, motor_ids, limits)
                    if worst and not args.allow_clamp:
                        raise RuntimeError("cannot resume stand-up: live-pose trajectory exceeds joint limits")
                damping = not damping
                targets = await _set_damping(link, args, damping, gamepad=gamepad)
                if not damping:
                    controller.reset(targets)
                    elapsed = 0.0
                    print("restarting stand-up from measured pose")
        snapshot = link.fresh_snapshot()
        if snapshot.get("faultDamping", False):
            raise RuntimeError("firmware entered fault damping during stand-up")
        if snapshot.get("hold", False):
            raise RuntimeError("the STM is holding the targets after an error")
        measured = measured_positions(snapshot, motor_ids)
        if damping:
            if not snapshot.get("allTorqueEnabled", False):
                raise RuntimeError("torque lost during stand-up damping")
            targets = measured
        else:
            watchdog(snapshot, motor_ids, targets, max_error_rad)
            targets = controller.act(measured, control_dt)
            elapsed += control_dt
        await send_targets(link, motor_ids, targets)
        next_tick += control_dt
        sleep_for = next_tick - time.monotonic()
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)
        else:
            next_tick = time.monotonic()
    return targets


async def run_standup_then_walk(link: Link, args: argparse.Namespace) -> int:
    """Stand up, then hand off straight into the walk policy -- one
    connection, one ``arm()``, torque never dropped in between.

    This exists for testing on the floor without a second operator to lift
    the robot for the held-up stage: it skips straight from a proven,
    slow manoeuvre (``run_standup_hardware.py``'s own ``StandUpController``)
    into the untested walk policy, with no gap where the robot could be
    unpowered mid-transition. It does *not* replace the held-up test's
    purpose -- the first walk targets this sends are still the first ones
    this checkpoint has ever sent to real motors. Start with the command at
    zero (the default) and watch a few seconds of standing-still tracking
    before touching a forward-speed key.
    """
    motor_ids, limits = joint_mapping()
    snapshot = await link.wait_for_snapshot()
    problems = check_ready(snapshot, motor_ids)
    if problems:
        print("not ready:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    snapshot = await _startup_imu_reset(link, args, motor_ids)

    start = measured_positions(snapshot, motor_ids)
    standup_cfg = StandUpConfig(
        settle_duration_s=args.settle_duration,
        approach_duration_s=args.approach_duration,
        rise_duration_s=args.rise_duration,
    )
    _, worst = preflight_trajectory(start, standup_cfg, motor_ids, limits)
    if worst and not args.allow_clamp:
        print("targets that the firmware would clamp:")
        for name, (over, value) in worst.items():
            print(
                f"  {name:14s} reaches {math.degrees(value):7.1f} deg, "
                f"{math.degrees(over):.2f} deg outside"
            )
        print(
            "\nrefusing to stand up: see the clamped targets above "
            "(--allow-clamp to override)"
        )
        return 1

    try:
        await arm(link, args.kp, args.kd)
    except Exception as exc:  # noqa: BLE001 - already disarmed by arm()
        print(f"could not arm: {exc}", file=sys.stderr)
        return 1
    print(
        f"standing up over {standup_cfg.total_duration_s:.2f}s -- Ctrl-C drops torque"
    )

    gamepad = None
    try:
        gamepad = _open_gamepad(args)
        targets = await _standup_loop(
            link, args, motor_ids, limits, start, standup_cfg, gamepad
        )
        print("standing -- handing off to the walk policy (same connection, torque held on)")
        return await _walk_loop(link, args, motor_ids, initial_targets=targets, gamepad=gamepad)
    except KeyboardInterrupt:
        print("\ninterrupted during stand-up -- dropping torque")
        await disarm(link)
        return 130
    except Exception as exc:  # noqa: BLE001 - any surprise means stop the robot
        print(f"\nABORT during stand-up: {exc}", file=sys.stderr)
        return await _abort_damping_loop(link, args, motor_ids, f"ABORT during stand-up: {exc}")

    finally:
        if gamepad:
            gamepad.close()


def parse_args() -> argparse.Namespace:
    standup_cfg = StandUpConfig()
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--mode",
        choices=("dryrun", "command-test", "hold", "walk", "standup-walk"),
        default="dryrun",
    )
    p.add_argument("--url", default="ws://127.0.0.1:8765/control")
    p.add_argument(
        "--yes", action="store_true", help="required for anything that moves"
    )
    p.add_argument("--policy-profile", choices=tuple(PROFILES), default=V19.name)
    p.add_argument("--checkpoint", default=None)
    p.add_argument(
        "--reverse-heading", action="store_true",
        help="field-depth-s18 only: treat the physical rear as the policy's front "
        "(camera mounted at the rear). Legs swap FL<->RR, FR<->RL; forward "
        "commands move towards the camera.")
    p.add_argument(
        "--depth-source", choices=("flat", "realsense"), default="flat",
        help="field-depth-s18 only: 'flat' feeds the simulator's flat-ground image, "
        "'realsense' the live D435 (falls back to the flat image if frames stop).")
    p.add_argument("--command-max-vx", type=float, default=0.5)
    p.add_argument("--command-max-vy", type=float, default=0.3)
    p.add_argument("--command-max-wz", type=float, default=0.6)
    p.add_argument(
        "--omni",
        action="store_true",
        help="legacy deliberate profile only: enable backward commands; "
        "LP-ACRL V19 always supports forward/backward/lateral/yaw commands",
    )
    p.add_argument(
        "--policy-joint-frame",
        choices=("canonical", "motor"),
        default="canonical",
        help="which joint frame the checkpoint speaks. 'canonical' for one "
        "trained before 9c1f1d3 -- which is every checkpoint in "
        "pochi_rl/checkpoints/, and the default; 'motor' for one retrained "
        "since, whose joint angles are already the ones the firmware reports. "
        "Getting this wrong inverts six of the twelve joints and the robot "
        "will not walk (see _CANONICAL_SIGN)",
    )
    # Hardware gains requested by the operator; CLI options still override.
    p.add_argument("--kp", type=float, default=140.0)
    p.add_argument("--kd", type=float, default=1.5)
    p.add_argument("--walk-estimated-torque-limit-nm", type=float, default=0.0,
                   help="walk targets only: sampled-state MIT PD estimate cap (0=off); not a hardware current cap")
    p.add_argument("--walk-target-rate-limit-rad-s", type=float, default=0.0,
                   help="walk target slew cap (0=off); torque band takes priority if both constraints cannot fit")
    p.add_argument("--max-error-deg", type=float, default=DEFAULT_MAX_ERROR_DEG)
    p.add_argument("--contact-torque-threshold", type=float, default=3.0)
    p.add_argument("--no-imu-stationary-reset", action="store_true",
                   help="disable host gyro/accel zeroing at startup and settled down pose; orientation is always preserved")
    p.add_argument(
        "--damping-kd",
        type=float,
        default=3.0,
        help="walk/standup-walk only: kd used while damping mode (START / [d]) is on "
        "(kp forced to 0 -- a viscous damper toward zero joint velocity, not "
        "a hard stop and not a full disarm)",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="walk/standup-walk only: CSV path, one row per 50 Hz tick "
        "(command, estimated velocity, gyro, gravity, per-joint position/"
        "velocity/torque/target/action, the full 50-dim observation, and the "
        "tracking error the watchdog checks). A <name>.meta.json sidecar gets "
        "the checkpoint, its hash, the joint frame and the gains",
    )
    p.add_argument(
        "--joystick",
        default="/dev/input/js0",
        help="command-test/walk/standup-walk: joystick device for velocity commands "
        "('none' for keyboard only; skipped with a notice if it does not exist)",
    )
    p.add_argument(
        "--joystick-speed-limit",
        type=float,
        default=0.5,
        help="initial gamepad speed limit, as a fraction of the trained "
        "command range (D-pad up/down changes it live in 10%% steps)",
    )
    p.add_argument("--pose-button", action="append", default=[], metavar="BUTTON=ACTION",
                   help="override A/B/X/Y/RB/BACK with stand/crouch/down/auto-squat/walk/none; "
                        "repeatable; START damping and LB deadman stay reserved")
    p.add_argument("--stand-crouch-duration", type=float, default=standup_cfg.rise_duration_s)
    p.add_argument("--crouch-down-duration", type=float, default=standup_cfg.approach_duration_s)
    p.add_argument("--pose-entry-duration", type=float, default=1.0)
    p.add_argument("--auto-squat-hold", type=float, default=0.3)
    p.add_argument("--duration", type=float, default=10.0, help="hold mode only")
    # standup-walk mode only -- same defaults/meaning as run_standup_hardware.py.
    p.add_argument(
        "--settle-duration", type=float, default=standup_cfg.settle_duration_s
    )
    p.add_argument(
        "--approach-duration", type=float, default=standup_cfg.approach_duration_s
    )
    p.add_argument("--rise-duration", type=float, default=standup_cfg.rise_duration_s)
    p.add_argument("--hold-s", type=float, default=2.0)
    p.add_argument("--allow-clamp", action="store_true")
    args = p.parse_args()
    try:
        pose_button_mapping(args.pose_button)
    except ValueError as exc:
        p.error(str(exc))
    for name in ("stand_crouch_duration", "crouch_down_duration", "pose_entry_duration", "auto_squat_hold"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.checkpoint is None:
        args.checkpoint = str(V19_EXPORT if get_profile(args) is V19 else LEGACY_CHECKPOINT)
    for name, upper in (("kp", 500.0), ("kd", 5.0), ("damping_kd", 5.0)):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= upper:
            p.error(f"--{name.replace('_', '-')} must be finite and within [0, {upper}]")
    for name, upper in (("walk_estimated_torque_limit_nm", 17.0), ("walk_target_rate_limit_rad_s", 25.0)):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= upper:
            p.error(f"--{name.replace('_', '-')} must be finite and within [0, {upper}]")
    if args.walk_estimated_torque_limit_nm and args.kp <= 0:
        p.error("--walk-estimated-torque-limit-nm requires positive --kp")
    for name, upper in (("command_max_vx", 4.0), ("command_max_vy", 1.5), ("command_max_wz", 4.0)):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= upper:
            p.error(f"--{name.replace('_', '-')} must be finite and within (0, {upper}]")
    if not math.isfinite(args.contact_torque_threshold) or args.contact_torque_threshold <= 0:
        p.error("--contact-torque-threshold must be positive and finite")
    if not math.isfinite(args.duration) or args.duration <= 0:
        p.error("--duration must be positive and finite")
    if not math.isfinite(args.joystick_speed_limit) or not 0.1 <= args.joystick_speed_limit <= 1:
        p.error("--joystick-speed-limit must be within [0.1, 1]")
    return args


@contextmanager
def _defer_cyclic_gc():
    """Keep cyclic collection pauses out of motor control, restoring the caller's state.

    Reference-counted memory still gets freed normally. The caller must keep
    its disarm/connection cleanup inside this scope, including error paths.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


async def main_async(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    if args.mode == "command-test":
        return await run_command_test(args)
    if args.mode != "hold":
        args._loaded_actor = load_walk_policy(args)  # Validate before arming.
    gc.collect()  # Expensive cyclic cleanup happens before any torque request.
    with _defer_cyclic_gc():
        async with Link(args.url) as link:
            if args.mode == "dryrun":
                return await run_dryrun(link, args)
            try:
                if args.mode == "hold":
                    return await run_hold(link, args)
                if args.mode == "walk":
                    return await run_walk(link, args)
                return await run_standup_then_walk(link, args)
            finally:
                # Also covers failures in reader/logger setup before the loop's try.
                await disarm(link)


def main() -> int:
    args = parse_args()
    if args.mode not in ("dryrun", "command-test") and not args.yes:
        print(f"--mode {args.mode} moves the robot; pass --yes to confirm")
        return 2
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
