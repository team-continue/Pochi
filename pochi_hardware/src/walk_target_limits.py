"""Opt-in walking target guard, using measured motor-frame state.

Bounds the *estimated* zero-velocity, zero-feedforward MIT PD demand at the
sampled state. It is not a hardware current limiter: state changes between
feedback and motor execution can still cause peaks.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class TargetLimitResult:
    targets: np.ndarray
    policy_targets: np.ndarray
    requested_pd_nm: np.ndarray
    limited_pd_nm: np.ndarray
    limited: np.ndarray
    rate_overridden: np.ndarray


def limit_walk_targets(policy_targets, positions, velocities, previous_targets,
                       *, kp, kd, torque_limit_nm=0.0, rate_limit_rad_s=0.0,
                       dt=0.02, joint_limits=None):
    """Project onto the sampled-state PD band and optional target slew band.

    tau_est = kp * (target - q) - kd * qdot. If the slew band cannot satisfy
    the torque band, prioritize the torque band and report that explicitly.
    Reject a torque band outside joint travel instead of sending an unsafe
    or partial command. A zero limit disables that specific constraint.
    """
    arrays = [np.asarray(a, dtype=float) for a in
              (policy_targets, positions, velocities, previous_targets)]
    desired, q, qdot, previous = arrays
    if desired.ndim != 1 or not desired.size or any(a.shape != desired.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Walk target limit requires matching finite joint vectors')
    for name, value in [('kp', kp), ('kd', kd), ('torque limit', torque_limit_nm),
                        ('rate limit', rate_limit_rad_s), ('dt', dt)]:
        if not math.isfinite(value) or value < 0 or (name == 'dt' and value == 0):
            raise ValueError(f'Invalid walk target limit {name}')
    if torque_limit_nm and kp <= 0:
        raise ValueError('Walk torque estimate limit requires positive kp')
    requested = kp * (desired-q) - kd*qdot
    overridden = np.zeros(desired.shape, dtype=bool)
    if not torque_limit_nm and not rate_limit_rad_s:
        return TargetLimitResult(desired.copy(), desired.copy(), requested, requested.copy(), overridden.copy(), overridden)
    if joint_limits is None:
        lower, upper = np.full(desired.shape, -np.inf), np.full(desired.shape, np.inf)
    else:
        bounds = np.asarray(joint_limits, dtype=float)
        if bounds.shape != (desired.size, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError('Invalid walk target joint limits')
        lower, upper = bounds[:, 0].copy(), bounds[:, 1].copy()
    if torque_limit_nm:
        # This also limits viscous demand by offsetting the target toward
        # measured velocity; assume commanded velocity and feedforward = 0.
        center = q + kd*qdot/kp
        lower = np.maximum(lower, center-torque_limit_nm/kp)
        upper = np.minimum(upper, center+torque_limit_nm/kp)
    if np.any(lower > upper):
        raise RuntimeError('Walk torque estimate limit cannot fit inside joint travel')
    if rate_limit_rad_s:
        step = rate_limit_rad_s*dt
        both_lower = np.maximum(lower, previous-step)
        both_upper = np.minimum(upper, previous+step)
        overridden = both_lower > both_upper
        lower = np.where(overridden, lower, both_lower)
        upper = np.where(overridden, upper, both_upper)
    targets = np.clip(desired, lower, upper)
    limited_pd = kp*(targets-q)-kd*qdot
    return TargetLimitResult(targets, desired.copy(), requested, limited_pd,
                             np.abs(targets-desired)>1e-10, overridden)


def limit_columns(names):
    return [f'{field}_{name}' for field in
            ('policy_target', 'requested_pd_nm', 'limited_pd_nm',
             'target_limited', 'target_rate_override') for name in names]


def limit_values(result):
    if result is None:
        return None
    return (result.policy_targets.tolist()+result.requested_pd_nm.tolist()
            +result.limited_pd_nm.tolist()+result.limited.astype(int).tolist()
            +result.rate_overridden.astype(int).tolist())
