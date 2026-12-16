"""Checkpoint-specific walking contracts, independent of motor communication."""
from __future__ import annotations

import atexit
import hashlib
import json
import math
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pochi_rl.policy_io import load_actor
from pochi_rl.robot import JOINT_NAMES, DEFAULT_JOINT_POS, MOTOR_SIGN
from pochi_rl.task_spec import POCHI_TASK_SPEC

V19_CHECKPOINT_SHA = "a316a47bbcd2177730503611bddb0209dad3f161f50c1b33cc69ac48318aac36"
V19_EXPORT = Path(__file__).resolve().parents[2] / "pochi_rl/exports/lp_acrl_v19_model5999/policy_v19_model5999.torchscript.pt"
LEGACY_CHECKPOINT = Path(__file__).resolve().parents[2] / "pochi_rl/checkpoints/pochi_deliberate_walk_model_950.pt"

# Depth-camera student s18 (iteration 1000), trained in the cloud field-walking
# session and copied here by hand; simulation only, never run on hardware.
FIELD_S18_EXPORT = Path(__file__).resolve().parents[2] / "pochi_rl/exports/student_general_s18_1000/student_policy.pt"
FIELD_S18_MODEL_SHA = "dd916ee0274a2ceae7c72413e40d5fe7895c48beba23a52bfa1b40c497f3a3c9"
FIELD_S18_CONTRACT_SHA = "853d6637a2177ede7fa08bd019b2ed354bfdcbc731df6bd651424916ee820613"
FIELD_S18_FLAT_DEPTH_SHA = "cd5a309c2668c47a97bbc2f04f9295cd2f5aa4f1871067124eb9bb85a1d50078"
FIELD_S18_DEPTH_SHAPE = (1, 1, 48, 32)

@dataclass(frozen=True)
class WalkProfile:
    name: str
    frequency_hz: float | None
    threshold: float
    reset_on_stop: bool
    action_clip: float | None
    action_scale: float = POCHI_TASK_SPEC.control.action_scale
    phase_dim: int = 2
    joint_vel_scale: float = 1.0

    @property
    def obs_dim(self) -> int:
        return POCHI_TASK_SPEC.observations.policy_dim + self.phase_dim

    def moving(self, command):
        c = np.asarray(command, dtype=float)
        if c.shape != (3,) or not np.isfinite(c).all():
            raise ValueError("Velocity command must be 3 finite values")
        value = np.abs(c).max() if self.reset_on_stop else math.hypot(c[0], c[1]) + abs(c[2])
        return bool(value > self.threshold)

V19 = WalkProfile("lp-acrl-v19", 1.5, 1e-6, True, 4.0)
DELIBERATE = WalkProfile("deliberate", 1 / 2.8, 0.025, False, None)
# No gait clock, joint velocity x0.1, target = default + 0.4 * raw action
# (unclipped), recurrent state reset whenever walking (re)starts.
FIELD_S18 = WalkProfile("field-depth-s18", None, 1e-6, False, None,
                        action_scale=0.4, phase_dim=0, joint_vel_scale=0.1)
PROFILES = {p.name: p for p in (V19, DELIBERATE, FIELD_S18)}

def get_profile(args):
    return PROFILES[args.policy_profile]

def command_ranges(args):
    if get_profile(args) is FIELD_S18:
        # Trained forward 0.2-0.4 m/s, vy = 0, |wz| <= 0.5: no backward or sideways.
        return {"vx": (0.0, args.command_max_vx), "vy": (0.0, 0.0),
                "wz": (-args.command_max_wz, args.command_max_wz)}
    if get_profile(args) is DELIBERATE:
        return {"vx": (-0.14, 0.14) if args.omni else (0.0, 0.14), "vy": (-0.025, 0.025), "wz": (-0.15, 0.15)}
    return {axis: (-maximum, maximum) for axis, maximum in zip(("vx", "vy", "wz"), (args.command_max_vx, args.command_max_vy, args.command_max_wz), strict=True)}

def phase_at(elapsed_s, command, profile=V19):
    if profile.phase_dim == 0:
        return np.zeros(0)
    if not profile.moving(command):
        return np.zeros(2)
    angle = 2 * math.pi * profile.frequency_hz * elapsed_s
    return np.array([math.sin(angle), math.cos(angle)])

class PhaseClock:
    """Gait clock. Every place that (re)starts walking calls ``reset()`` --
    hand-over, after damping, after a pose -- so a recurrent policy hooks its
    hidden-state reset here as ``on_reset``; constructing the clock resets it."""

    def __init__(self, profile=V19, on_reset=None):
        self.profile = profile
        self.on_reset = on_reset
        self.reset()

    def reset(self):
        self.cycles = 0.0
        if self.on_reset is not None:
            self.on_reset()

    def observation(self, command):
        if self.profile.phase_dim == 0:
            return np.zeros(0)
        if not self.profile.moving(command):
            if self.profile.reset_on_stop:
                self.reset()
            return np.zeros(2)
        angle = 2 * math.pi * self.cycles
        return np.array([math.sin(angle), math.cos(angle)])

    def advance(self, command, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("Invalid control dt")
        if self.profile.phase_dim == 0:
            return
        if self.profile.reset_on_stop and not self.profile.moving(command):
            self.reset()
        else:
            self.cycles = (self.cycles + self.profile.frequency_hz * dt) % 1.0

def policy_action(actor, observation, profile):
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape != (profile.obs_dim,) or not np.isfinite(obs).all():
        raise ValueError(f"Policy observation must contain {profile.obs_dim} finite values")
    with torch.inference_mode():
        result = actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
    if result.shape != (12,) or not np.isfinite(result).all():
        raise ValueError("Policy action must contain 12 finite values")
    return np.clip(result, -profile.action_clip, profile.action_clip) if profile.action_clip is not None else result

class FlatGroundDepth:
    """Camera stand-in until the RealSense is connected: the simulator's view
    of flat floor from the standing pose. NOT an all-zero image -- zero means
    an obstacle at the lens, which the student never saw (|a| 0.38 vs 0.10)."""

    name = "flat-ground-sim-npy"

    def __init__(self, path: Path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != FIELD_S18_FLAT_DEPTH_SHA:
            raise ValueError("Field s18 flat-ground depth image hash differs")
        depth = np.load(path)
        if (depth.shape != FIELD_S18_DEPTH_SHAPE or depth.dtype != np.float32
                or not np.isfinite(depth).all() or depth.min() < 0.075 or depth.max() > 1.0):
            raise ValueError("Field s18 depth image must be finite float32 [1,1,48,32] in [0.075, 1]")
        self.path = path
        self._frame = torch.from_numpy(depth)

    def frame(self) -> torch.Tensor:
        return self._frame


def preprocess_realsense_depth(raw_z16: np.ndarray, depth_scale: float) -> torch.Tensor:
    """Raw D435 Z16 frame (H, W uint16) -> [1,1,48,32] float32 in [0.075, 1].

    Line for line the export's deploy_example.preprocess_realsense_depth (what
    the student was trained on): metres, rot90 k=+1 to portrait, invalid or
    nearer than 0.15 m -> 2 m (far), clip 2 m, nearest-exact resize to 48x32,
    3x3 [1,2,1]/16 blur with replicate padding, /2."""
    d = torch.as_tensor(raw_z16.astype(np.float32))[None] * depth_scale
    d = torch.rot90(d, 1, dims=(-2, -1))
    d = torch.where((d < 0.15) | ~torch.isfinite(d), 2.0, d).clamp_max(2.0)
    d = torch.nn.functional.interpolate(d[:, None], FIELD_S18_DEPTH_SHAPE[2:], mode="nearest-exact")
    return torch.nn.functional.conv2d(
        torch.nn.functional.pad(d, (1, 1, 1, 1), mode="replicate"), _DEPTH_BLUR) / 2.0


_DEPTH_BLUR = (torch.tensor([1.0, 2.0, 1.0])[:, None] * torch.tensor([1.0, 2.0, 1.0])[None, :] / 16)[None, None]


class D435Camera:
    """The RealSense D435 depth stream at the resolution s18 expects (16:9,
    full field of view; rotated to portrait in preprocessing)."""

    WIDTH, HEIGHT, FPS = 480, 270, 30

    def __init__(self):
        import pyrealsense2 as rs

        self._rs = rs
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, self.WIDTH, self.HEIGHT, rs.format.z16, self.FPS)
        try:
            profile = self._pipeline.start(config)
        except RuntimeError as exc:
            raise ValueError(f"RealSense depth stream could not start: {exc}") from exc
        device = profile.get_device()
        sensor = device.first_depth_sensor()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1)  # projector on: textureless floor
        self.depth_scale = float(sensor.get_depth_scale())
        self.info = {
            key: device.get_info(getattr(rs.camera_info, key))
            for key in ("name", "serial_number", "firmware_version", "usb_type_descriptor")
            if device.supports(getattr(rs.camera_info, key))
        }
        self.info["stream"] = f"{self.WIDTH}x{self.HEIGHT} z16 @ {self.FPS} fps"

    def read(self, timeout_ms: int) -> np.ndarray:
        frames = self._pipeline.wait_for_frames(timeout_ms)
        return np.asanyarray(frames.get_depth_frame().get_data())

    def close(self):
        self._pipeline.stop()


class RealSenseDepth:
    """Live depth for the s18 student.

    A background thread reads every camera frame (30 fps) and preprocesses it,
    so the 50 Hz control tick only picks up the newest tensor. If the newest
    frame is older than ``max_age_s`` (camera unplugged, USB stall) the
    flat-ground image is fed instead -- never zeros -- and ``last_status``
    says so for the tick log."""

    name = "realsense-d435-live"

    def __init__(self, fallback: FlatGroundDepth, camera=None, *, max_age_s: float = 0.15,
                 first_frame_timeout_s: float = 5.0, clock=time.monotonic):
        self.fallback = fallback
        self.max_age_s = max_age_s
        self._clock = clock
        self._camera = camera if camera is not None else D435Camera()
        self.depth_scale = self._camera.depth_scale
        self.info = dict(getattr(self._camera, "info", {}))
        self.frames_read = 0
        self.read_errors = 0
        self.fallback_ticks = 0
        self.last_status = {"depth_age_ms": "", "depth_fallback": ""}
        self._latest = None  # (tensor, arrival time, sequence)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._first = threading.Event()
        self._thread = threading.Thread(target=self._run, name="realsense-depth", daemon=True)
        self._thread.start()
        if not self._first.wait(first_frame_timeout_s):
            self.close()
            raise ValueError(f"RealSense gave no depth frame within {first_frame_timeout_s:g} s")
        atexit.register(self.close)

    def _run(self):
        while not self._stop.is_set():
            try:
                raw = self._camera.read(1000)
            except RuntimeError:
                self.read_errors += 1
                continue
            tensor = preprocess_realsense_depth(raw, self.depth_scale)
            with self._lock:
                self.frames_read += 1
                self._latest = (tensor, self._clock(), self.frames_read)
            self._first.set()

    def frame(self) -> torch.Tensor:
        with self._lock:
            latest = self._latest
        age = math.inf if latest is None else self._clock() - latest[1]
        stale = age > self.max_age_s
        self.fallback_ticks += stale
        self.last_status = {"depth_age_ms": round(age * 1e3, 1) if math.isfinite(age) else "",
                            "depth_fallback": int(stale)}
        return self.fallback.frame() if stale else latest[0]

    def close(self):
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._camera.close()
        except RuntimeError:
            pass


class DepthStudentActor:
    """Stateful wrapper: actor(proprio[1,48]) -> action[1,12], feeding the
    depth image refreshed every 2nd 50 Hz tick (25 Hz) and held in between."""

    def __init__(self, model, depth_source, refresh_every: int = 2):
        self.model = model
        self.depth_source = depth_source
        self.refresh_every = refresh_every
        self.reset_state()

    def reset_state(self):
        self.model.reset()
        self.ticks = 0
        self.depth = None

    def __call__(self, proprio):
        if self.depth is None or self.ticks % self.refresh_every == 0:
            self.depth = self.depth_source.frame()
        self.ticks += 1
        return self.model(proprio, self.depth)


def _require_field_s18_runtime(args):
    required = {"kp": 40.0, "kd": 1.5, "walk_estimated_torque_limit_nm": 16.0,
                "walk_target_rate_limit_rad_s": 5.0}
    for key, value in required.items():
        if getattr(args, key, None) != value:
            raise ValueError(f"Field s18 requires --{key.replace('_', '-')} {value:g}")
    for key, ceiling in (("command_max_vx", 0.4), ("command_max_wz", 0.5)):
        value = getattr(args, key, None)
        if value is None or not math.isfinite(value) or not 0 < value <= ceiling:
            raise ValueError(f"Field s18 requires --{key.replace('_', '-')} within (0, {ceiling:g}]")
    if args.policy_joint_frame != "canonical":
        raise ValueError("Field s18 requires the canonical joint frame")


def load_field_s18_policy(args):
    _require_field_s18_runtime(args)
    path = Path(args.checkpoint)
    contract_path = path.with_name("policy_contract.json")
    if hashlib.sha256(contract_path.read_bytes()).hexdigest() != FIELD_S18_CONTRACT_SHA:
        raise ValueError("Field s18 deployment contract differs")
    if hashlib.sha256(path.read_bytes()).hexdigest() != FIELD_S18_MODEL_SHA:
        raise ValueError("Field s18 model hash differs")
    contract = json.loads(contract_path.read_text())
    q_canonical = np.array([MOTOR_SIGN[n] * DEFAULT_JOINT_POS[n] for n in JOINT_NAMES])
    if (contract["joint_order"] != list(JOINT_NAMES)
            or not np.allclose(q_canonical, contract["default_joint_pos"], rtol=0, atol=1e-7)):
        raise ValueError("Field s18 joint order or default stance differs from the canonical frame")
    if (contract["policy_hz"] != POCHI_TASK_SPEC.control.policy_hz
            or contract["action"]["scale"] != FIELD_S18.action_scale
            or contract["motor"]["kp"] != 40.0 or contract["motor"]["kd"] != 1.5):
        raise ValueError("Field s18 deployment contract differs")
    depth = FlatGroundDepth(path.with_name("flat_ground_depth_1x1x48x32.npy"))
    source = getattr(args, "depth_source", "flat")
    if source == "realsense":
        depth = RealSenseDepth(depth)
    elif source != "flat":
        raise ValueError(f"unknown --depth-source {source!r}")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=FutureWarning,
            message=r"^`torch\.jit\.load` is deprecated\. Please switch to `torch\.export`\.$",
            module=r"^torch\.jit\._serialization$",
        )
        model = torch.jit.load(str(path), map_location="cpu").eval()
    actor = DepthStudentActor(model, depth)
    probe = np.zeros(FIELD_S18.obs_dim, dtype=np.float32)
    probe[8] = -1.0
    policy_action(actor, probe, FIELD_S18)
    actor.reset_state()
    args._walk_target_guard_profile = "field-s18-trained-16nm-5rad-s"
    args._walk_target_guard_training = {
        "estimated_torque_limit_nm": 16.0, "target_rate_limit_rad_s": 5.0,
        "matches_runtime": True,
    }
    return actor


# Reversed heading: the policy's front is the robot's physical rear (camera
# mounted at the rear). In the canonical frame every hip_roll axis is +x and
# every hip_pitch/knee axis is +y, and the legs sit symmetrically, so a 180 deg
# yaw turns the physical RR leg into the policy's FL with all three angles
# negated (FR<->RL likewise), and negates body x/y of every body vector.
_OPPOSITE_LEG_JOINT = [9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2]
_YAW_180 = np.array([-1.0, -1.0, 1.0])


def reverse_heading_joints(values):
    """Twelve canonical-frame joint values, physical <-> reversed (its own inverse)."""
    return -values[..., _OPPOSITE_LEG_JOINT]


class ReversedHeadingActor:
    """Run ``actor`` with the body turned 180 deg about z.

    Takes the observation the runner builds from the physical robot and
    returns a physical action, so logs, the target guard and the motors stay
    physical. The velocity command (obs 9:12) is NOT turned: the operator's
    "forward" is the policy's forward, i.e. towards the camera."""

    def __init__(self, actor):
        self.actor = actor

    def __getattr__(self, name):  # reset_state, depth_source, refresh_every, ...
        return getattr(self.__dict__["actor"], name)

    def __call__(self, obs):
        x = obs.clone()
        flip = torch.as_tensor(_YAW_180, dtype=x.dtype)
        for start in (0, 3, 6):  # base_lin_vel, base_ang_vel, projected_gravity
            x[:, start:start + 3] = x[:, start:start + 3] * flip
        for start in (12, 24, 36):  # joint_pos_rel, joint_vel, last_action
            x[:, start:start + 12] = reverse_heading_joints(x[:, start:start + 12])
        return reverse_heading_joints(self.actor(x))


def load_walk_policy(args):
    reverse = bool(getattr(args, "reverse_heading", False))
    if reverse and get_profile(args) is not FIELD_S18:
        raise ValueError("--reverse-heading is only supported for the field-depth-s18 profile")
    if getattr(args, "depth_source", "flat") != "flat" and get_profile(args) is not FIELD_S18:
        raise ValueError("--depth-source is only supported for the field-depth-s18 profile")
    actor = _load_walk_policy(args)
    return ReversedHeadingActor(actor) if reverse else actor


def _load_walk_policy(args):
    if get_profile(args) is FIELD_S18:
        return load_field_s18_policy(args)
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
    if contract.get("task") == "Pochi-Kp-Comparison-20261104":
        from run_kp_comparison import validate_policy
        trained_kp = contract["simulation_pd"]["kp"]
        kp = int(trained_kp)
        if trained_kp != kp:
            raise ValueError("Kp comparison requires a deployed integer gain")
        selected_path, record = validate_policy(kp)
        if path.resolve() != selected_path.resolve():
            raise ValueError("Kp comparison requires its registered deployment path")
        expected.update({
            "task": "Pochi-Kp-Comparison-20261104", "variant": f"kp{kp}",
            "checkpoint_sha256": record["checkpoint_sha256"],
            "model_sha256": record["model_sha256"],
            "completed_updates": record["completed_updates"],
        })
        required = {"kp": float(kp), "kd": 1.5,
                    "walk_estimated_torque_limit_nm": 16.0,
                    "walk_target_rate_limit_rad_s": 6.0}
        for key, value in required.items():
            if getattr(args, key, None) != value:
                raise ValueError(f"Kp comparison requires --{key.replace('_', '-')} {value:g}")
        for key, ceiling in zip(("command_max_vx", "command_max_vy", "command_max_wz"), (0.5, 0.3, 0.6)):
            value = getattr(args, key, None)
            if value is None or not math.isfinite(value) or not 0 < value <= ceiling:
                raise ValueError(f"Kp comparison requires --{key.replace('_', '-')} within (0, {ceiling:g}]")
        args._walk_target_guard_profile = "kp-comparison-trained-16nm-6rad-s"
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
