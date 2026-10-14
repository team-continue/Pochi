"""Body-frame base linear-velocity estimator for hardware deployment.

The velocity task's policy observes ``base_lin_vel`` (see
``pochi_rl.task_spec.ObservationSpec``), which in simulation is read straight
off the physics state. Real hardware has no sensor for it: the IMU
(``pochi_hardware``'s ``ImuState``) reports orientation, angular velocity and
acceleration only. This estimates it instead, by fusing the IMU with
leg-odometry from the joint encoders under a no-slip assumption -- the
standard approach for legged robots without a body-velocity sensor (see e.g.
Bloesch et al., "State Estimation for Legged Robots", and the MIT Cheetah
estimator it inspired).

Both halves of the model are linear in the filter's own state for a given IMU
reading, so this is an ordinary time-varying linear Kalman filter, not an
EKF -- nothing here needs the filter's own dynamics linearized. The only
Jacobian involved is a geometric one, `leg_kinematics.forward3d_jacobian`,
used to turn joint velocities into a foot velocity.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from pochi_rl.control import leg_kinematics as lk
from pochi_rl.robot import JOINT_KINDS, LEGS, MOTOR_SIGN

GRAVITY = 9.81


def quat_conjugate(q: np.ndarray) -> np.ndarray:
  w, x, y, z = q
  return np.array([w, -x, -y, -z])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Rotate ``v`` by the quaternion ``q = (w, x, y, z)``."""
  w = q[0]
  qv = q[1:]
  t = 2.0 * np.cross(qv, v)
  return v + w * t + np.cross(qv, t)


def projected_gravity(quaternion_wxyz: np.ndarray) -> np.ndarray:
  """True gravitational acceleration, in the body frame -- what the filter's
  own process model needs (``v_dot = ... + g_body``, a real Newton's-second-law
  term, so it has to be in m/s^2).

  This is *not* what the policy's ``projected_gravity`` observation wants --
  mjlab's ``EntityData.gravity_vec_w`` is the unit vector ``[0, 0, -1]``
  (`mjlab.entity.entity.EntityArticulationInfoCfg` /
  `Entity.__init__`), not one scaled by 9.81. Feeding this function's output
  to the policy overstates the tilt signal by 9.81x -- use
  `gravity_direction_body` for that instead.

  ``quaternion_wxyz`` is the IMU's body-to-world orientation, the convention
  both ``ImuState`` and mjlab use.
  """
  world_gravity = np.array([0.0, 0.0, -GRAVITY])
  return quat_rotate(
    quat_conjugate(np.asarray(quaternion_wxyz, dtype=float)), world_gravity
  )


def gravity_direction_body(quaternion_wxyz: np.ndarray) -> np.ndarray:
  """Unit gravity direction in the body frame -- the actual quantity behind
  the policy's ``projected_gravity`` observation term. See `projected_gravity`
  for why that name is reserved for the (differently scaled) physical one the
  filter needs instead."""
  return projected_gravity(quaternion_wxyz) / GRAVITY


def skew(v: np.ndarray) -> np.ndarray:
  return np.array(
    [
      [0.0, -v[2], v[1]],
      [v[2], 0.0, -v[0]],
      [-v[1], v[0], 0.0],
    ]
  )


@dataclass(frozen=True)
class StateEstimatorConfig:
  """Hardware velocity estimation with persistent contacts and robust leg fusion.

  Torque is a contact proxy, not a force sensor. Pairwise leg agreement and
  innovation checks prevent that proxy from giving one vibrating leg full
  authority over the policy's body-velocity observation.
  """

  process_noise_velocity: float = 0.5
  process_noise_bias: float = 1.0e-4
  measurement_noise: float = 0.02
  contact_torque_threshold_nm: float = 3.0
  contact_off_threshold_ratio: float = 0.6
  contact_on_duration_s: float = 0.06
  contact_off_duration_s: float = 0.04
  leg_consensus_tolerance_m_s: float = 0.25
  single_leg_duration_s: float = 0.12
  single_leg_noise_multiplier: float = 4.0
  innovation_mahalanobis_limit: float = 11.34
  max_leg_correction_acceleration_m_s2: float = 2.0
  velocity_smoothing_hz: float = 4.0
  max_output_acceleration_m_s2: float = 3.0
  initial_velocity_variance: float = 1.0
  initial_bias_variance: float = 0.1

  def __post_init__(self) -> None:
    for name in self.__dataclass_fields__:
      value = getattr(self, name)
      if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    if self.contact_off_threshold_ratio >= 1:
      raise ValueError("contact_off_threshold_ratio must be less than 1")


class BodyVelocityEstimator:
  """IMU + persistent-contact leg odometry; ``step`` returns policy velocity.

  Internal state is [body velocity, accelerometer bias]. Multiple consistent
  stance legs are fused as one observation. A lone stance leg is allowed
  after persistence, with lower confidence. Output smoothing is time-based
  and reset together with contacts, covariance and bias.
  """

  version = "robust-contact-v1"

  def __init__(self, cfg: StateEstimatorConfig | None = None) -> None:
    self.cfg = cfg or StateEstimatorConfig()
    self._signs = np.array([
      [MOTOR_SIGN[f"{leg}_{kind}"] for kind in JOINT_KINDS] for leg in LEGS
    ])
    self.reset()

  def reset(self, initial_velocity: np.ndarray | None = None) -> None:
    self.x = np.zeros(6)
    if initial_velocity is not None:
      self.x[:3] = self._vector(initial_velocity, 3, "initial_velocity")
    self.P = np.diag(
      [self.cfg.initial_velocity_variance] * 3 + [self.cfg.initial_bias_variance] * 3
    )
    self._policy_velocity = self.x[:3].copy()
    self._contacts = np.zeros(len(LEGS), dtype=bool)
    self._contact_transition_time = np.zeros(len(LEGS))
    self._contact_age = np.zeros(len(LEGS))
    self._used = np.zeros(len(LEGS), dtype=bool)
    self._last_correction_age_s = 0.0
    self._innovation_norm = 0.0
    self._disagreement = 0.0
    self._candidates = 0

  @staticmethod
  def _vector(value, size, name):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
      raise ValueError(f"{name} must contain {size} finite values")
    return vector

  @property
  def velocity(self) -> np.ndarray:
    return self._policy_velocity.copy()

  @property
  def raw_velocity(self) -> np.ndarray:
    return self.x[:3].copy()

  @property
  def bias(self) -> np.ndarray:
    return self.x[3:].copy()

  @property
  def diagnostics(self) -> dict:
    return {
      "contacts": self._contacts.copy(), "used_legs": self._used.copy(),
      "candidate_count": self._candidates,
      "innovation_norm_m_s": self._innovation_norm,
      "leg_disagreement_m_s": self._disagreement,
      "last_correction_age_s": self._last_correction_age_s,
      "raw_velocity": self.raw_velocity,
    }

  def predict(self, accel_body, gyro_body, gravity_body, dt) -> None:
    v = self.x[:3]
    bias = self.x[3:]
    self.x[:3] = v + dt * (accel_body - bias - np.cross(gyro_body, v) + gravity_body)
    jacobian = np.eye(6)
    jacobian[:3, :3] -= dt * skew(gyro_body)
    jacobian[:3, 3:] -= dt * np.eye(3)
    process_noise = np.diag(
      [self.cfg.process_noise_velocity * dt] * 3
      + [self.cfg.process_noise_bias * dt] * 3
    )
    self.P = jacobian @ self.P @ jacobian.T + process_noise

  def _update_contacts(self, joint_torque, dt):
    load = np.abs(joint_torque.reshape(len(LEGS), 3)[:, 1:]).sum(axis=1)
    for leg, value in enumerate(load):
      threshold = self.cfg.contact_torque_threshold_nm
      if self._contacts[leg]:
        threshold *= self.cfg.contact_off_threshold_ratio
        switch = value < threshold
        duration = self.cfg.contact_off_duration_s
      else:
        switch = value >= threshold
        duration = self.cfg.contact_on_duration_s
      self._contact_transition_time[leg] = (
        self._contact_transition_time[leg] + dt if switch else 0.0
      )
      if switch and self._contact_transition_time[leg] + 1e-12 >= duration:
        self._contacts[leg] = not self._contacts[leg]
        self._contact_transition_time[leg] = 0.0
        self._contact_age[leg] = 0.0
      self._contact_age[leg] = self._contact_age[leg] + dt if self._contacts[leg] else 0.0

  def _consistent_legs(self, candidates):
    ids = np.flatnonzero(self._contacts)
    self._candidates = len(ids)
    self._disagreement = 0.0
    if not len(ids):
      return ids
    if len(ids) == 1:
      return ids if self._contact_age[ids[0]] >= self.cfg.single_leg_duration_s else ids[:0]
    distances = np.linalg.norm(candidates[ids, None] - candidates[None, ids], axis=-1)
    self._disagreement = float(distances.max())
    # A clique, not just neighbours of a median: every selected pair must agree.
    for count in range(len(ids), 1, -1):
      groups = [np.array(group) for group in combinations(ids, count)
                if all(np.linalg.norm(candidates[a] - candidates[b]) <=
                       self.cfg.leg_consensus_tolerance_m_s for a, b in combinations(group, 2))]
      if groups:
        return min(groups, key=lambda group: float(np.linalg.norm(
          candidates[group].mean(axis=0) - self.x[:3])))
    return ids[:0]

  def update_leg(self, foot_velocity_measured, *, variance=None, dt=0.02) -> bool:
    """Gate and bound one fused velocity correction; preserve covariance consistency."""
    measured = self._vector(foot_velocity_measured, 3, "foot_velocity_measured")
    variance = self.cfg.measurement_noise if variance is None else variance
    innovation = measured - self.x[:3]
    self._innovation_norm = float(np.linalg.norm(innovation))
    S = self.P[:3, :3] + variance * np.eye(3)
    mahalanobis = float(innovation @ np.linalg.solve(S, innovation))
    if mahalanobis > self.cfg.innovation_mahalanobis_limit:
      return False
    # Inflate R instead of clipping a Kalman state while shrinking its covariance
    # as though the full observation had been trusted.
    limit = self.cfg.max_leg_correction_acceleration_m_s2 * dt
    if self._innovation_norm > limit:
      pmax = max(float(np.linalg.eigvalsh(self.P[:3, :3]).max()), 0.0)
      variance = max(variance, pmax * (self._innovation_norm / limit - 1.0))
    H = np.zeros((3, 6)); H[:, :3] = np.eye(3)
    R = variance * np.eye(3)
    K = np.linalg.solve((H @ self.P @ H.T + R), (self.P @ H.T).T).T
    self.x += K @ innovation
    residual = np.eye(6) - K @ H
    self.P = residual @ self.P @ residual.T + K @ R @ K.T
    self.P = (self.P + self.P.T) * 0.5
    return True

  def step(self, *, accel_body, gyro_body, quaternion_wxyz,
           joint_pos, joint_vel, joint_torque, dt) -> np.ndarray:
    if not np.isfinite(dt) or not 0 < dt <= 0.1:
      raise ValueError("dt must be finite and within (0, 0.1]")
    accel = self._vector(accel_body, 3, "accel_body")
    gyro = self._vector(gyro_body, 3, "gyro_body")
    quat = self._vector(quaternion_wxyz, 4, "quaternion_wxyz")
    norm = np.linalg.norm(quat)
    if not 0.9 <= norm <= 1.1:
      raise ValueError("quaternion_wxyz must have unit norm")
    quat = quat / norm
    q = self._vector(joint_pos, 12, "joint_pos").reshape(len(LEGS), 3) * self._signs
    qdot = self._vector(joint_vel, 12, "joint_vel").reshape(len(LEGS), 3) * self._signs
    torque = self._vector(joint_torque, 12, "joint_torque")
    self.predict(accel, gyro, projected_gravity(quat), dt)
    self._update_contacts(torque, dt)
    candidates = np.zeros((len(LEGS), 3))
    for i in np.flatnonzero(self._contacts):
      r_foot, J = lk.forward3d_with_jacobian(LEGS[i], *q[i])
      candidates[i] = -(np.cross(gyro, r_foot) + J @ qdot[i])
    selected = self._consistent_legs(candidates)
    self._used[:] = False
    self._innovation_norm = 0.0
    self._last_correction_age_s += dt
    if len(selected):
      variance = self.cfg.measurement_noise / len(selected)
      if len(selected) == 1:
        variance *= self.cfg.single_leg_noise_multiplier
      if self.update_leg(candidates[selected].mean(axis=0), variance=variance, dt=dt):
        self._used[selected] = True
        self._last_correction_age_s = 0.0
    alpha = -np.expm1(-2 * np.pi * self.cfg.velocity_smoothing_hz * dt)
    delta = alpha * (self.x[:3] - self._policy_velocity)
    length = np.linalg.norm(delta)
    limit = self.cfg.max_output_acceleration_m_s2 * dt
    self._policy_velocity += delta * min(1.0, limit / max(length, 1e-15))
    if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.P)):
      raise RuntimeError("non-finite velocity estimator state")
    return self.velocity
