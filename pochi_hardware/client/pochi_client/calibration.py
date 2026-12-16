"""Persistent host joint-zero corrections relative to the firmware reference.

Calibration never writes the actuator's mechanical zero. A shared host transform
converts both JSON telemetry and binary controller feedback, and every MIT goal.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from datetime import datetime, timezone

REFERENCE_ENCODER_RAD = (2.9789050, 5.4445298, 1.0083539, 3.2805416, .9617540,
                        .1628750, 4.7653043, .0347014, 6.1671015, 2.9602377,
                        2.2337207, 3.1243120)
REFERENCE_SIGNATURE = hashlib.sha256(json.dumps(REFERENCE_ENCODER_RAD).encode()).hexdigest()
MAX_ZERO_CORRECTION_RAD = math.radians(30.)

def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle)) if math.isfinite(angle) else angle

def validate_offsets(values):
    if not isinstance(values, (list, tuple)) or len(values) != 12:
        raise ValueError('calibration requires exactly 12 CAN-order offsets')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or abs(v) > MAX_ZERO_CORRECTION_RAD for v in values):
        raise ValueError('calibration offsets must be finite and within ±30 degrees')
    return tuple(float(v) for v in values)

def load_calibration(path):
    if path is None or not Path(path).exists():
        return (0.,)*12, None
    data = json.loads(Path(path).read_text())
    if (data.get('version') != 1 or data.get('reference_signature') != REFERENCE_SIGNATURE or
        data.get('motor_ids') != list(range(12))):
        raise ValueError('joint-zero calibration reference/version differs; review calibration file')
    return validate_offsets(data['offsets_rad']), data.get('saved_at')

def save_calibration(path, values, *, measured_samples):
    offsets = validate_offsets(values)
    if path is None:
        raise ValueError('persistent calibration path is not configured')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat()
    data = dict(version=1, reference_signature=REFERENCE_SIGNATURE,
                reference_encoder_rad=REFERENCE_ENCODER_RAD, motor_ids=list(range(12)),
                offsets_rad=offsets, saved_at=stamp, measured_samples=measured_samples,
                zero_pose='CAD: hip roll 0, thigh and shank straight down; manually aligned')
    temporary = path.with_name(path.name+'.tmp')
    if path.exists():
        shutil.copy2(path, path.with_name(path.name+f'.{time.time_ns()}.bak'))
    with temporary.open('w') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return stamp
