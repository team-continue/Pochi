"""Scripted pose modes sharing one armed connection with the walk policy.

PoseSequencer retains the existing crouch/stand IK and down/crouch trajectory.
Finish each adjacent rung before starting another so a command mid-ramp never
switches from a partly completed joint ramp into a height ramp.
"""
from __future__ import annotations

import numpy as np

from pochi_rl.control.standup import (
    COLLAPSED_JOINT_POS, PoseSequencer, PoseSequencerConfig, StandUpConfig,
)
from pochi_rl.robot import JOINT_NAMES

RUNGS = ("down", "crouch", "stand")


class GamepadPoseController:
    def __init__(self, args, limits):
        cfg = StandUpConfig()
        self.limits = np.asarray(limits, dtype=float)
        self.cfg = PoseSequencerConfig(
            down_joint_pos={name: float(np.clip(COLLAPSED_JOINT_POS[name], *limit))
                            for name, limit in zip(JOINT_NAMES, limits, strict=True)},
            crouch_height=cfg.crouch_height, stand_height=cfg.stand_height,
            hip_roll=cfg.hip_roll,
            crouch_stand_duration_s=args.stand_crouch_duration,
            down_crouch_duration_s=args.crouch_down_duration,
            droop_gain=cfg.droop_gain, droop_limit=cfg.droop_limit,
        )
        self.entry_duration = args.pose_entry_duration
        self.auto_hold = args.auto_squat_hold
        self.nominal = {state: PoseSequencer(self.cfg, start=state).act(
            np.zeros(12), 0.0) for state in ("crouch", "stand")}
        self.nominal["down"] = np.array([self.cfg.down_joint_pos[n] for n in JOINT_NAMES])
        self.mode = "walk"
        self.auto = False
        self.goal = "stand"
        self.return_to_walk = False
        self._seq = None
        self._targets = None
        self._entry_elapsed = 0.0
        self._entry_from = None
        self._hold = 0.0
        self._paused = False

    @property
    def active(self):
        return self.mode == "pose"

    @property
    def label(self):
        if self._paused:
            return "pose-paused"
        if self.auto:
            return "auto-squat"
        return "pose-" + self.goal

    @property
    def settled_down(self):
        """Trajectory finished at down; actual tracking/stillness checked by caller."""
        return (self.active and not self._paused and not self.auto
                and self.goal == "down" and self._entry_from is None
                and self._seq is not None and self._seq.state == "down"
                and self._seq.settled)

    def _enter(self, targets, *, restart=False):
        if self.active and not restart:
            self._paused = False
            return
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (12,) or not np.isfinite(targets).all():
            raise ValueError("pose entry requires twelve finite motor-frame targets")
        if np.any(targets < self.limits[:, 0]) or np.any(targets > self.limits[:, 1]):
            raise ValueError("pose entry is outside joint limits")
        nearest = min(RUNGS, key=lambda state: np.linalg.norm(targets-self.nominal[state]))
        self._seq = PoseSequencer(self.cfg, start="crouch" if nearest == "down" else nearest)
        if nearest == "down":
            # PoseSequencer's down endpoint uses its joint ramp, not its height
            # controller. Initialize that ramp fully settled at the down pose.
            self._seq.command("down")
            self._seq.act(targets, self.cfg.down_crouch_duration_s)
            self._seq.act(targets, 0.0)
        self.mode = "pose"
        self._targets = targets.copy()
        self._entry_from = targets.copy()
        self._entry_elapsed = 0.0
        self._hold = 0.0
        self._paused = False

    def request(self, action, targets):
        if action not in (*RUNGS, "auto-squat", "walk"):
            raise ValueError(f"unknown pose action: {action}")
        if action == "walk" and not self.active:
            return "already walking"
        self._enter(targets)
        if action == "auto-squat":
            self.auto = not self.auto
            self.return_to_walk = False
            # Down -> crouch completes before the first squat.
            if self.auto:
                self.goal = "crouch" if self._seq.state == "down" else self._seq.state
            else:
                self.goal = self._seq.state
        else:
            self.auto = False
            self.goal = "stand" if action == "walk" else action
            self.return_to_walk = action == "walk"
        self._hold = 0.0
        return self.label

    def cancel_for_damping(self):
        self.auto = False
        self.return_to_walk = False
        self._hold = 0.0

    def resume_from_damping(self, live_targets, *, resume_walk):
        self.cancel_for_damping()
        self._enter(live_targets, restart=True)
        self.goal = "stand" if resume_walk else self._seq.state
        self.return_to_walk = resume_walk

    def pause(self):
        """Disconnect stops automatic motion while retaining the current target."""
        self.cancel_for_damping()
        self._paused = True

    def act(self, measured, dt, *, tracking_ok=True):
        if not self.active:
            raise RuntimeError("scripted pose controller is inactive")
        if self._paused:
            return self._targets.copy(), False
        if self._entry_from is not None:
            u = min(self._entry_elapsed / self.entry_duration, 1.0)
            smooth = u*u*(3.0-2.0*u)
            self._targets = (1.0-smooth)*self._entry_from + smooth*self.nominal[self._seq.state]
            self._entry_elapsed += dt
            if u >= 1.0:
                self._entry_from = None
            return self._targets.copy(), False

        if self._seq.settled and tracking_ok:
            if self._seq.state != self.goal:
                current, goal = RUNGS.index(self._seq.state), RUNGS.index(self.goal)
                next_state = RUNGS[current + (1 if goal > current else -1)]
                refusal = self._seq.command(next_state)
                if refusal:
                    raise RuntimeError(refusal)
                self._hold = 0.0
            elif self.auto:
                self._hold += dt
                if self._hold >= self.auto_hold:
                    self.goal = "crouch" if self._seq.state == "stand" else "stand"
                    self._seq.command(self.goal)
                    self._hold = 0.0
            elif self.return_to_walk and self._seq.state == "stand":
                self._hold += dt
                if self._hold >= self.auto_hold:
                    self.mode = "walk"
                    self.return_to_walk = False
                    return self._targets.copy(), True
        elif self._seq.settled:
            self._hold = 0.0
        self._targets = self._seq.act(measured, dt)
        if not np.isfinite(self._targets).all():
            raise RuntimeError("nonfinite scripted pose target")
        # The old collapsed stance slightly exceeds calf/thigh stops; cfg clamps
        # that endpoint first, and this guard covers feedback droop as well.
        if np.any(self._targets < self.limits[:, 0]-1e-8) or np.any(self._targets > self.limits[:, 1]+1e-8):
            raise RuntimeError("scripted pose target exceeds a joint limit")
        return self._targets.copy(), False
