"""Live RealSense depth for s18, with a fake camera; no camera or motor is opened."""
import importlib.util
import sys
import threading

import numpy as np
import pytest
import torch

import run_walk_hardware as walk
from walk_policy_profiles import (
    FIELD_S18_EXPORT, FlatGroundDepth, RealSenseDepth, load_walk_policy,
    preprocess_realsense_depth,
)

EXPORT = FIELD_S18_EXPORT.parent
pytestmark = pytest.mark.skipif(not FIELD_S18_EXPORT.exists(), reason="s18 export not copied")


def raw_frames(count=6, seed=0):
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 4000, (count, 270, 480)).astype(np.uint16)
    frames[:, :40] = 0         # invalid -> far
    frames[:, 40:60] = 120     # nearer than 0.15 m -> far
    if count >= 3:
        frames[1] = 0          # a fully invalid frame
        frames[2] = 650        # flat wall
    return frames


def test_preprocessing_matches_the_exported_reference():
    spec = importlib.util.spec_from_file_location("deploy_example", EXPORT / "deploy_example.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    for raw in raw_frames():
        ours = preprocess_realsense_depth(raw, 0.001)
        theirs = reference.preprocess_realsense_depth(raw, 0.001, rotation_quadrants=1)
        assert ours.shape == (1, 1, 48, 32) and ours.dtype == torch.float32
        torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
        assert 0.075 - 1e-6 <= float(ours.min()) and float(ours.max()) <= 1.0 + 1e-6


class FakeCamera:
    depth_scale = 0.001
    info = {"name": "fake D435"}

    def __init__(self, frames=(), fail_first=0):
        self.frames, self.fail_first = list(frames), fail_first
        self.released = threading.Event()
        self.closed = False

    def read(self, timeout_ms):
        if self.fail_first:
            self.fail_first -= 1
            raise RuntimeError("Frame didn't arrive")
        if not self.frames:
            self.released.wait(timeout_ms / 1000)
            raise RuntimeError("Frame didn't arrive")
        return self.frames.pop(0)

    def close(self):
        self.closed = True
        self.released.set()


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def flat():
    return FlatGroundDepth(EXPORT / "flat_ground_depth_1x1x48x32.npy")


def test_live_frame_then_flat_fallback_when_stale():
    clock = Clock()
    raw = raw_frames(1)[0]
    camera = FakeCamera([raw], fail_first=2)
    source = RealSenseDepth(flat(), camera, clock=clock)
    try:
        assert source.read_errors >= 2
        torch.testing.assert_close(source.frame(), preprocess_realsense_depth(raw, 0.001))
        assert source.last_status == {"depth_age_ms": 0.0, "depth_fallback": 0}
        clock.now += 0.2  # camera stopped delivering
        assert torch.equal(source.frame(), source.fallback.frame())
        assert source.last_status == {"depth_age_ms": 200.0, "depth_fallback": 1}
        assert source.fallback_ticks == 1
    finally:
        source.close()
    assert camera.closed


def test_no_first_frame_refuses_to_start():
    camera = FakeCamera()
    with pytest.raises(ValueError, match="no depth frame"):
        RealSenseDepth(flat(), camera, first_frame_timeout_s=0.05)
    assert camera.closed


GOOD = ('--policy-profile', 'field-depth-s18', '--kp', '40', '--kd', '1.5',
        '--walk-estimated-torque-limit-nm', '16', '--walk-target-rate-limit-rad-s', '5',
        '--command-max-vx', '0.2', '--command-max-wz', '0.3')


def parse(monkeypatch, *extra):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--checkpoint', str(FIELD_S18_EXPORT),
                                      *GOOD, *extra])
    return walk.parse_args()


def test_loader_uses_the_camera_and_records_it(monkeypatch):
    import walk_policy_profiles
    camera = FakeCamera([raw_frames(1)[0]] * 3)
    monkeypatch.setattr(walk_policy_profiles, "D435Camera", lambda: camera)
    args = parse(monkeypatch, '--depth-source', 'realsense', '--reverse-heading')
    assert parse(monkeypatch).depth_source == 'flat'
    args._loaded_actor = actor = load_walk_policy(args)
    try:
        assert actor.depth_source.name == 'realsense-d435-live'
        meta = walk.run_metadata(args, walk.frame_sign('canonical'))['depth_source']
        assert meta['camera'] == {"name": "fake D435"} and meta['fallback'] == 'flat-ground-sim-npy'
        assert meta['depth_scale_m'] == 0.001
    finally:
        actor.depth_source.close()


def test_live_depth_refused_for_other_profiles(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--depth-source', 'realsense'])
    with pytest.raises(ValueError, match='only supported for the field-depth-s18'):
        load_walk_policy(walk.parse_args())


def test_tick_log_has_depth_columns(tmp_path):
    logger = walk.TickLogger(str(tmp_path / "log.csv"), metadata={})
    try:
        columns = logger._columns
    finally:
        logger.close()
    assert columns[columns.index("policy_compute_ms") + 1:][:2] == ["depth_age_ms", "depth_fallback"]
