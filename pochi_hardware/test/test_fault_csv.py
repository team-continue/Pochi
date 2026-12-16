"""Transient fault capture and final CSV records, with no hardware commands."""
import asyncio
from contextlib import nullcontext
import csv
import io
import json
import sys
import threading

import numpy as np
import pytest
import torch

from async_csv import AsyncCsvWriter
from fault_diagnostics import ReceivedFaults
import run_standup_hardware as standup
import run_walk_hardware as walk


def snapshot(code=0):
    return {'type': 'state', 'allTorqueEnabled': False, 'torqueEnabled': False,
            'activeTorqueCount': 0, 'requestedTorqueCount': 0, 'rearmRequired': True,
            'safetyState': 'READY / TORQUE OFF', 'motors': [
                {'id': i, 'errorCode': code if i == 7 else 0, 'flags': 64 if code and i == 7 else 2,
                 'status': 0, 'positionRad': 0.0} for i in range(12)]}


def test_fault_capture_survives_clear_and_keeps_multiple_codes(monkeypatch):
    clock = iter([10.0, 11.0, 12.0])
    monkeypatch.setattr('fault_diagnostics.time.time', lambda: next(clock))
    faults = ReceivedFaults()
    faults.observe(snapshot(1 << 17)); faults.observe(snapshot(1 << 14)); faults.observe(snapshot())
    fault = faults.by_motor[7]
    assert fault['errorCode'] == (1 << 17) | (1 << 14)
    assert fault['firstSeenWallClock'] == 10 and fault['lastSeenWallClock'] == 11


def test_link_reader_remembers_fault_that_clears_before_next_tick():
    class Socket:
        def __aiter__(self):
            async def frames():
                yield json.dumps(snapshot(1 << 17))
                yield json.dumps(snapshot())
            return frames()
    link = standup.Link('ws://localhost/ws'); link.socket = Socket()
    asyncio.run(link._read_loop())
    assert link.snapshot['motors'][7]['errorCode'] == 0
    assert link.received_faults.by_motor[7]['errorCode'] == 1 << 17


def test_final_fault_row_is_last_and_preserves_cleared_code(tmp_path):
    path = tmp_path / 'walk.csv'
    faults = ReceivedFaults(); faults.observe(snapshot(1 << 17)); faults.observe(snapshot())
    logger = walk.TickLogger(str(path), metadata={'test': True})
    logger.log(elapsed=15.14, mode='walk', command=np.zeros(3), v_body=np.zeros(3),
               gyro=np.zeros(3), gravity_body=np.array([0, 0, -1]), positions=np.zeros(12),
               velocities=np.zeros(12), torques=np.zeros(12), previous_targets=np.zeros(12),
               new_targets=np.zeros(12), action=np.zeros(12), obs=np.zeros(50), snapshot=snapshot(1 << 17))
    logger.close(elapsed=15.16, reason='ABORT: torque was disabled -- explicit re-arm required',
                 snapshot=snapshot(), received_faults=faults.by_motor)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 2 and all(None not in row for row in rows)
    assert rows[0]['error_code_hex_RR_hip_pitch'] == '0x00020000'
    final = rows[-1]
    assert final['event'] == 'shutdown' and final['mode'] == 'shutdown'
    assert 'torque was disabled' in final['abort_reason']
    assert final['error_code_hex_RR_hip_pitch'] == '0x00000000'
    assert final['received_error_code_hex_RR_hip_pitch'] == '0x00020000'
    assert final['motor_id_RR_hip_pitch'] == '7'
    assert final['fault_first_seen_wall_clock_RR_hip_pitch']
    assert final['all_torque_enabled'] == '0'


def test_final_row_bypasses_full_tick_queue():
    entered = threading.Event(); release = threading.Event()
    class SlowFile(io.StringIO):
        def write(self, text):
            entered.set(); release.wait(2)
            return super().write(text)
        def close(self):
            self.saved = self.getvalue(); super().close()
    file = SlowFile(); writer = AsyncCsvWriter(file, capacity=1)
    writer.writerow(['first']); assert entered.wait(1)
    writer.writerow(['queued']); writer.writerow(['dropped'])
    assert writer.dropped_rows == 1
    release.set(); writer.close(final_row=['FAULT', '0x00020000'])
    assert list(csv.reader(io.StringIO(file.saved)))[-1] == ['FAULT', '0x00020000']
    assert writer.error is None and not writer.thread.is_alive()


@pytest.mark.parametrize('failure', ['torque', 'stale', 'interrupt'])
def test_actual_walk_shutdown_disarms_before_csv_and_retains_received_fault(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(sys, 'argv', ['run_walk_hardware.py', '--joystick', 'none'])
    args = walk.parse_args(); args.log_file = str(tmp_path / (failure + '.csv'))
    events = []
    class Actor:
        def __call__(self, obs): return torch.zeros((1, 12))
    class Link:
        def __init__(self):
            self.snapshot = snapshot()
            self.received_faults = ReceivedFaults(); self.received_faults.observe(snapshot(1 << 17))
        def fresh_snapshot(self):
            if failure == 'stale': raise RuntimeError('state is stale')
            if failure == 'interrupt': raise KeyboardInterrupt
            return self.snapshot
    async def disarm(link, **kwargs): events.append('disarmed')
    async def forbidden(*a, **k): raise AssertionError('No motor targets should be sent')
    original_close = walk.TickLogger.close
    def close(logger, **kwargs):
        assert events == ['disarmed']
        events.append('csv closed'); original_close(logger, **kwargs)
    monkeypatch.setattr(walk, 'load_walk_policy', lambda args: Actor())
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    monkeypatch.setattr(walk.sys, 'stdin', type('Stdin', (), {'fileno': lambda self: 0})())
    monkeypatch.setattr(walk, 'measured_positions', lambda *a: walk._DEFAULT_JOINT_POS.copy())
    monkeypatch.setattr(walk, 'measured_velocities', lambda *a: np.zeros(12))
    monkeypatch.setattr(walk, 'measured_torques', lambda *a: np.zeros(12))
    monkeypatch.setattr(walk, 'imu_reading', lambda *a: (np.array([1, 0, 0, 0]), np.zeros(3), np.array([0, 0, 9.81])))
    monkeypatch.setattr(walk, 'send_targets', forbidden)
    monkeypatch.setattr(walk, 'disarm', disarm)
    monkeypatch.setattr(walk.TickLogger, 'close', close)
    async def run():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, 'add_reader', lambda *a: None)
        monkeypatch.setattr(loop, 'remove_reader', lambda *a: None)
        return await walk._walk_loop(Link(), args, walk.joint_mapping()[0], walk._DEFAULT_JOINT_POS)
    assert asyncio.run(run()) == (130 if failure == 'interrupt' else 1)
    assert events == ['disarmed', 'csv closed']
    final = list(csv.DictReader(open(args.log_file)))[-1]
    assert final['received_error_code_hex_RR_hip_pitch'] == '0x00020000'
    assert final['abort_reason']
