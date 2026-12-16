"""Keep received motor fault codes even after torque-off clears telemetry."""
from __future__ import annotations

import time


class ReceivedFaults:
    """Bounded by motor count; accumulated bits describe faults seen this run."""

    def __init__(self):
        self.by_motor = {}

    def observe(self, snapshot):
        now = time.time()
        for motor in snapshot.get('motors', []):
            motor_id = motor.get('id')
            code = int(motor.get('errorCode') or 0)
            if not code or not isinstance(motor_id, int) or not 0 <= motor_id < 12:
                continue
            previous = self.by_motor.get(motor_id)
            self.by_motor[motor_id] = {
                'errorCode': code | (previous['errorCode'] if previous else 0),
                'firstSeenWallClock': previous['firstSeenWallClock'] if previous else now,
                'lastSeenWallClock': now,
                'flags': motor.get('flags', ''),
                'status': motor.get('status', ''),
            }


def diagnostic_columns(names):
    return ['event', 'abort_reason', 'torque_enabled', 'all_torque_enabled',
            'active_torque_count', 'requested_torque_count', 'rearm_required',
            'safety_state'] + [
                f'{prefix}_{name}'
                for prefix in ('motor_id', 'motor_status', 'motor_flags',
                               'error_code', 'error_code_hex', 'received_error_code_hex',
                               'fault_first_seen_wall_clock', 'fault_last_seen_wall_clock',
                               'fault_received_status', 'fault_received_flags')
                for name in names]


def diagnostic_values(snapshot, motor_ids, names, received=None):
    snapshot = snapshot or {}
    by_id = {m['id']: m for m in snapshot.get('motors', [])}
    received = received or {}
    values = {}
    for column, key in (('torque_enabled', 'torqueEnabled'),
                        ('all_torque_enabled', 'allTorqueEnabled'),
                        ('active_torque_count', 'activeTorqueCount'),
                        ('requested_torque_count', 'requestedTorqueCount'),
                        ('rearm_required', 'rearmRequired'), ('safety_state', 'safetyState')):
        value = snapshot.get(key, '')
        values[column] = int(value) if isinstance(value, bool) else value
    for motor_id, name in zip(motor_ids, names, strict=True):
        motor = by_id.get(motor_id, {})
        fault = received.get(motor_id, {})
        code = motor.get('errorCode')
        values.update({
            f'motor_id_{name}': motor_id,
            f'motor_status_{name}': motor.get('status', ''),
            f'motor_flags_{name}': motor.get('flags', ''),
            f'error_code_{name}': '' if code is None else code,
            f'error_code_hex_{name}': '' if code is None else f'0x{int(code):08X}',
            f'received_error_code_hex_{name}': f"0x{fault.get('errorCode', 0):08X}",
            f'fault_first_seen_wall_clock_{name}': fault.get('firstSeenWallClock', ''),
            f'fault_last_seen_wall_clock_{name}': fault.get('lastSeenWallClock', ''),
            f'fault_received_status_{name}': fault.get('status', ''),
            f'fault_received_flags_{name}': fault.get('flags', ''),
        })
    return values
