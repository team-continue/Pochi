"""Browser-owned, slow manual calibration; idle until an explicit start."""
from __future__ import annotations
import math
import time
from pochi_client import STATE_CAN_READY, STATE_TORQUE_ACTIVE, JOINT_BY_ID
from pochi_client.calibration import wrap, validate_offsets

HEARTBEAT_TIMEOUT_S = 1.0
RATE_RAD_S = math.radians(10.)
TRIM_LIMIT_RAD = math.radians(15.)
CALIBRATION_KP, CALIBRATION_KD = 14., .5
ESTIMATED_TORQUE_LIMIT_NM = 3.
SAMPLE_COUNT = 30
TARGET_SETTLE_RAD = math.radians(.05)
STATIONARY_VELOCITY_RAD_S = .3
POSITION_SETTLE_RANGE_RAD = math.radians(.5)

class CalibrationSession:
    def __init__(self, service):
        self.service = service
        self.phase = 'idle'
        self.owner = None
        self.trims = [0.]*12
        self.error = ''
        self.samples = []
        self.previous_gains = None
        self.last_tick = time.monotonic()
        self.last_heartbeat = 0.
        self.phase_started = 0.
        self.last_sequence = None
        self.pending_offsets = None
        self.saved_at = getattr(service.client, 'calibration_saved_at', None)

    @property
    def active(self):
        return self.phase in ('arming', 'extending', 'adjusting', 'capturing', 'saving')

    def positions(self, *, require_velocity=True):
        client = self.service.client
        state = client.latest_state()
        if state is None or not client.connected or client.state_age() > .25:
            raise ValueError('live encoder feedback is required from all 12 motors')
        by_id = {m.motor_id: m for m in state.motors}
        if len(state.motors) != 12 or set(by_id) != set(range(12)):
            raise ValueError('all 12 motors are required for calibration')
        motors = [by_id[i] for i in range(12)]
        problems = []
        for motor in motors:
            reasons = []
            if not motor.flags & (1 << 1):
                reasons.append('encoder disconnected')
            if motor.flags & (1 << 6) or motor.error_code:
                reasons.append(f'fault 0x{motor.error_code:08X}')
            if motor.last_rx_age_us == 0xFFFFFFFF:
                reasons.append('encoder feedback not yet received')
            elif motor.last_rx_age_us > 250000:
                reasons.append(f'encoder age {motor.last_rx_age_us/1000.:.1f} ms > 250 ms')
            if not math.isfinite(motor.position_rad):
                reasons.append('position unavailable')
            # Passive encoder polling intentionally has no motion telemetry.
            # Require measured velocity only once targets may move; never
            # substitute zero for missing velocity in the PD guard or capture.
            if require_velocity and not math.isfinite(motor.velocity_rad_s):
                reasons.append('velocity unavailable during active calibration')
            if reasons:
                name = JOINT_BY_ID[motor.motor_id].name
                problems.append(f'CAN {motor.motor_id} ({name}): '+', '.join(reasons))
        if problems:
            raise ValueError('calibration stopped: '+'; '.join(problems))
        return state, motors

    def heartbeat(self, owner):
        if self.active and owner is self.owner:
            self.last_heartbeat = time.monotonic()
            if self.phase != 'saving':
                self.service.client.set_control_deadline(time.monotonic_ns()+int(HEARTBEAT_TIMEOUT_S*1e9))

    def start(self, owner, supported):
        service = self.service
        if owner is None or supported is not True:
            raise ValueError('support the body with all feet clear before starting calibration')
        if self.active or service.control_owner is not None:
            raise ValueError('another control/calibration session is active')
        state, _ = self.positions(require_velocity=False)
        if service.torque_enabled or state.header.flags & STATE_TORQUE_ACTIVE:
            raise ValueError('turn torque OFF before starting calibration')
        if not state.header.flags & STATE_CAN_READY:
            raise ValueError('wait for all motors to become READY')
        old_gains = (service.kp, service.kd)
        service.kp, service.kd = CALIBRATION_KP, CALIBRATION_KD
        try:
            service.enable_all()  # Existing staggered arm holds each live position.
        except BaseException:
            service.kp, service.kd = old_gains
            raise
        self.previous_gains = old_gains
        self.owner, self.phase = owner, 'arming'
        self.trims = [0.]*12
        self.samples = []
        self.error = ''
        self.pending_offsets = None
        self.phase_started = self.last_tick = time.monotonic()
        self.heartbeat(owner)

    def torque_off(self, *, preserve_save=False):
        if not self.active and self.previous_gains is None:
            return
        if self.active and not (preserve_save and self.phase == 'saving'):
            self.phase = 'stopped'
            self.owner = None
            self.samples = []
        if self.previous_gains is not None:
            self.service.kp, self.service.kd = self.previous_gains
            self.previous_gains = None
        if self.service.control_owner is None:
            self.service.client.set_control_deadline(None)

    def nudge(self, owner, motor_id, direction, step_deg):
        if owner is not self.owner or self.phase != 'adjusting':
            raise ValueError('wait for extension to finish before adjusting')
        if (type(motor_id) is not int or motor_id not in range(12) or type(direction) is not int or
            direction not in (-1, 1) or isinstance(step_deg, bool) or step_deg not in (.1, .5, 1.)):
            raise ValueError('use motor 0..11, direction ±1 and step 0.1/0.5/1 degrees')
        self.positions()
        value = self.trims[motor_id] + direction*math.radians(step_deg)
        if abs(value) > TRIM_LIMIT_RAD + 1e-9:
            raise ValueError('manual trim is limited to ±15 degrees')
        self.trims[motor_id] = value
        self.heartbeat(owner)

    def targets_settled(self):
        return all(abs(self.service._targets[i]-self.trims[i]) <= TARGET_SETTLE_RAD for i in range(12))

    def capture(self, owner):
        if owner is not self.owner or self.phase != 'adjusting':
            raise ValueError('finish adjustment before saving the zero pose')
        _, motors = self.positions()
        if not self.targets_settled() or any(abs(m.velocity_rad_s) > STATIONARY_VELOCITY_RAD_S for m in motors):
            raise ValueError('wait until target movement finishes and the joints settle before saving')
        self.phase = 'capturing'
        self.samples = []
        self.last_sequence = None
        self.phase_started = time.monotonic()
        self.heartbeat(owner)

    def tick(self, now=None):
        if not self.active:
            return
        now = time.monotonic() if now is None else now
        dt = min(.05, max(0., now-self.last_tick))
        self.last_tick = now
        service, client = self.service, self.service.client
        try:
            if now-self.last_heartbeat > HEARTBEAT_TIMEOUT_S:
                raise ValueError('calibration stopped: browser heartbeat expired')
            if getattr(client, 'control_timeout_latched', False):
                raise ValueError('calibration stopped: command heartbeat expired')
            state, motors = self.positions(require_velocity=self.phase not in ('arming', 'saving'))
            if self.phase == 'saving':
                if (not state.header.flags & STATE_TORQUE_ACTIVE and
                    not any(m.flags & (1 << 3 | 1 << 7) for m in motors)):
                    self.saved_at = client.save_joint_zero(self.pending_offsets, measured_samples=len(self.samples))
                    service._targets = {i: 0. for i in range(12)}
                    self.phase, self.owner = 'saved', None
                    self.trims = [0.]*12
                elif now-self.phase_started > 3.:
                    raise ValueError('firmware did not confirm torque OFF; calibration was not saved')
                return
            if not service.torque_enabled:
                raise ValueError('calibration stopped: torque was disabled; start explicitly again')
            all_run = (bool(state.header.flags & STATE_TORQUE_ACTIVE) and
                       all(m.status == 2 and m.flags & (1 << 3) for m in motors))
            if self.phase == 'arming':
                if all_run and all(math.isfinite(m.velocity_rad_s) for m in motors):
                    self.phase, self.phase_started = 'extending', now
                elif now-self.phase_started > 30.:
                    missing = [str(m.motor_id) for m in motors if m.status != 2 or
                               not m.flags & (1 << 3) or not math.isfinite(m.velocity_rad_s)]
                    raise ValueError('calibration arming timed out: waiting for RUN/velocity from CAN '+', '.join(missing))
                return
            if not all_run:
                raise ValueError('calibration stopped: a motor left RUN')
            targets = []
            for i, motor in enumerate(motors):
                previous = service._targets[i]
                desired = self.trims[i]
                target = max(previous-RATE_RAD_S*dt, min(previous+RATE_RAD_S*dt, desired))
                # Bound sampled PD demand; motor current is not inferred from this.
                center = motor.position_rad + service.kd*motor.velocity_rad_s/service.kp
                low, high = service.joint_limits(i)
                low = max(low, center-ESTIMATED_TORQUE_LIMIT_NM/service.kp)
                high = min(high, center+ESTIMATED_TORQUE_LIMIT_NM/service.kp)
                if low > high:
                    raise ValueError(f'calibration stopped: CAN {i} has no feasible target')
                targets.append(max(low, min(high, target)))
            service.set_targets(targets)
            # Low gains intentionally permit static load-dependent tracking
            # error. Unlock manual alignment when the commanded ramp finishes.
            if self.phase == 'extending' and self.targets_settled():
                self.phase = 'adjusting'
            if self.phase == 'capturing':
                if not self.targets_settled() or any(abs(m.velocity_rad_s) > STATIONARY_VELOCITY_RAD_S for m in motors):
                    self.samples = []
                elif self.last_sequence != state.header.sequence:
                    row = [m.position_rad for m in motors]
                    self.samples.append(row)
                    self.last_sequence = state.header.sequence
                    # Reported velocity jitters even at a fixed physical angle.
                    # Require a stable measured position window, while retaining
                    # a velocity ceiling to reject large transient motion.
                    if any(max(sample[i] for sample in self.samples)-min(sample[i] for sample in self.samples)
                           > POSITION_SETTLE_RANGE_RAD for i in range(12)):
                        self.samples = [row]
                if now-self.phase_started > 5. and len(self.samples) < SAMPLE_COUNT:
                    self.phase = 'adjusting'
                    self.error = '姿勢が動いたため保存していません。静止させて再度保存してください。'
                if len(self.samples) >= SAMPLE_COUNT:
                    measured = [math.atan2(sum(math.sin(row[i]) for row in self.samples),
                                          sum(math.cos(row[i]) for row in self.samples)) for i in range(12)]
                    self.pending_offsets = validate_offsets([wrap(old+value) for old, value in
                                                             zip(client.zero_offsets, measured)])
                    self.phase, self.phase_started = 'saving', now
                    service.disable_all(preserve_calibration_save=True)  # Wait for OFF before relabeling.
        except (ValueError, OSError) as exc:
            service.disable_all()
            self.phase, self.owner, self.error = 'error', None, str(exc)

    def snapshot(self):
        client = self.service.client
        offsets = getattr(client, 'zero_offsets', (0.,)*12)
        return dict(phase=self.phase, active=self.active, trimDeg=[math.degrees(v) for v in self.trims],
                    offsetDeg=[math.degrees(v) for v in offsets], savedAt=self.saved_at,
                    sampleCount=len(self.samples), requiredSamples=SAMPLE_COUNT, error=self.error,
                    stepOptionsDeg=[.1, .5, 1.], trimLimitDeg=15., kp=CALIBRATION_KP,
                    kd=CALIBRATION_KD, targetRateDegS=10., estimatedTorqueLimitNm=3.)
