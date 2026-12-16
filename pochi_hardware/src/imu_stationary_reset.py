"""Host-side stationary IMU zeroing; preserve physical orientation and gravity.

No device restart, frame rotation, low-pass filtering, or motor command occurs.
Only a complete fresh stationary window can replace the previous offsets.
"""
from dataclasses import asdict, dataclass
import numpy as np
from pochi_rl.control.state_estimator import projected_gravity


@dataclass(frozen=True)
class StationaryResetConfig:
    duration_s: float = 1.0
    min_samples: int = 30
    max_sample_gap_s: float = .08
    max_age_ms: float = 50.0
    max_gyro_rad_s: float = .08
    max_joint_speed_rad_s: float = .10
    max_gyro_bias_rad_s: float = .04
    max_accel_bias_m_s2: float = .75
    max_gyro_std_rad_s: float = .015
    max_accel_std_m_s2: float = .12
    max_gravity_variation: float = .02


class StationaryImuReset:
    def __init__(self):
        self.cfg = StationaryResetConfig()
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
        self.count = 0
        self.last_event = None
        self.last_rejection = 'waiting for fresh stationary samples'
        self.clear_window()

    def clear_window(self):
        self._samples = []
        self._last_counter = None

    def _reject(self, reason):
        self.last_rejection = reason
        self.clear_window()
        return False

    def observe(self, *, imu, quaternion, gyro, accel, joint_vel, now, reason):
        cfg = self.cfg
        age = imu.get('ageMs')
        counter = imu.get('sampleCounter')
        if (not imu.get('connected') or age is None or not np.isfinite(age)
                or not 0 <= age <= cfg.max_age_ms or counter is None):
            return self._reject('missing or stale IMU sample')
        q, g, a, v = [np.asarray(x, dtype=float) for x in (quaternion, gyro, accel, joint_vel)]
        if (q.shape != (4,) or g.shape != (3,) or a.shape != (3,) or v.shape != (12,)
                or not all(np.isfinite(x).all() for x in (q,g,a,v)) or not np.isfinite(now)):
            return self._reject('invalid IMU or encoder values')
        norm = np.linalg.norm(q)
        if not .99 <= norm <= 1.01:
            return self._reject('invalid orientation quaternion')
        gravity = projected_gravity(q/norm)
        residual = a+gravity
        if (np.linalg.norm(g) > cfg.max_gyro_rad_s
                or np.max(np.abs(v)) > cfg.max_joint_speed_rad_s
                or np.linalg.norm(residual) > cfg.max_accel_bias_m_s2):
            return self._reject('robot moving or acceleration inconsistent with gravity')
        if self._samples and (now-self._samples[-1][0] > cfg.max_sample_gap_s
                              or now < self._samples[-1][0]):
            self._reject('IMU sample gap')
        if counter == self._last_counter:
            return False  # Re-reading a cached frame cannot complete calibration.
        self._last_counter = counter
        self._samples.append((now, g.copy(), residual.copy(), gravity/9.81))
        if len(self._samples) < cfg.min_samples or now-self._samples[0][0] < cfg.duration_s:
            return False
        gyros = np.array([s[1] for s in self._samples])
        residuals = np.array([s[2] for s in self._samples])
        gravities = np.array([s[3] for s in self._samples])
        gb, ab = gyros.mean(axis=0), residuals.mean(axis=0)
        if (np.linalg.norm(gb) > cfg.max_gyro_bias_rad_s
                or np.linalg.norm(ab) > cfg.max_accel_bias_m_s2
                or np.max(gyros.std(axis=0)) > cfg.max_gyro_std_rad_s
                or np.max(residuals.std(axis=0)) > cfg.max_accel_std_m_s2
                or np.max(np.linalg.norm(gravities-gravities.mean(axis=0), axis=1)) > cfg.max_gravity_variation):
            return self._reject('stationary window not stable enough')
        self.gyro_bias, self.accel_bias = gb, ab
        self.count += 1
        self.last_event = dict(reason=reason, count=self.count, samples=len(self._samples),
                               duration_s=now-self._samples[0][0],
                               gyro_bias_rad_s=gb.tolist(), accel_bias_m_s2=ab.tolist())
        self.last_rejection = ''
        self.clear_window()
        return True

    def correct(self, quaternion, gyro, accel):
        return quaternion, gyro-self.gyro_bias, accel-self.accel_bias

    def metadata(self):
        return dict(version='stationary-host-zero-v1', config=asdict(self.cfg),
                    orientation_preserved=True, hardware_restarted=False,
                    gyro_bias_rad_s=self.gyro_bias.tolist(), accel_bias_m_s2=self.accel_bias.tolist(),
                    count=self.count, last_event=self.last_event)
