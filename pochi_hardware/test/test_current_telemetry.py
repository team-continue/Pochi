"""Motor current to the browser/controller/CSV, and bounded capture of raw frames; no torque."""
import csv
import math
import queue
import time

import numpy as np
import pytest

from fakes import golden_frame, patched_frame, rig
from pochi_client import PochiClient
from pochi_client.control_wire import decode_control_state, encode_control_state, state_snapshot
from pochi_client.sim_link import SimLink
from pochi_client.telemetry_log import TelemetryRecorder, MAGIC, RECORD_BYTES, read_capture, export_csv
import run_walk_hardware as walk

pytest.importorskip("pochi_client._main1_link")


def test_every_received_fault_survives_clear_and_csv_export(tmp_path):
    recorder=TelemetryRecorder(tmp_path)
    link=SimLink();client=PochiClient(link);client.telemetry_recorder=recorder
    fault=patched_frame(golden_frame(),sequence=1,fault=(6,1<<17))
    clear=patched_frame(golden_frame(),sequence=2)
    # The client hands every frame the link received to the recorder.
    link.frames=[(111,222,fault),(333,444,clear)]
    client._drain()
    recorder.close()
    assert recorder.error is None and recorder.written==2 and recorder.dropped==0
    packets=list(read_capture(recorder.path))
    assert [(wall,rx,state.sequence) for wall,rx,state in packets]==[(111,222,1),(333,444,2)]
    assert packets[0][2].motors[6].fault_code==1<<17
    assert packets[1][2].motors[6].fault_code==0
    assert math.isfinite(packets[0][2].motors[6].iq_current_a)
    assert packets[0][2].power.battery_voltage_v==pytest.approx(24.,abs=3.)
    output=tmp_path/'export.csv';export_csv([recorder.path],output)
    rows=list(csv.DictReader(output.open()))
    assert len(rows)==24 and rows[6]['fault_code_hex']=='0x00020000'
    assert rows[18]['fault_code_hex']=='0x00000000'
    assert float(rows[6]['iq_current_a'])==packets[0][2].motors[6].iq_current_a
    assert float(rows[6]['battery_voltage_v'])==packets[0][2].power.battery_voltage_v
    # Loss of power can truncate only the final record; earlier records remain.
    with recorder.path.open('ab') as f: f.write(b'torn')
    assert len(list(read_capture(recorder.path)))==2


def test_capture_applies_calibration_offsets_only_when_asked(tmp_path):
    recorder=TelemetryRecorder(tmp_path)
    recorder.record(golden_frame(),received_ns=1);recorder.close()
    raw=next(read_capture(recorder.path))[2]
    shifted=next(read_capture(recorder.path,offsets=[.1]*12))[2]
    for a,b in zip(raw.motors,shifted.motors):
        assert math.remainder(a.position_rad-b.position_rad-.1,2*math.pi)==pytest.approx(0,abs=1e-5)


def test_old_capture_format_is_refused_with_a_clear_message(tmp_path):
    path=tmp_path/'old.pchi';path.write_bytes(b'PCHILOG1'+bytes(100))
    with pytest.raises(ValueError,match='older'): list(read_capture(path))


def test_capture_rotation_has_global_capacity_and_survives_restart(tmp_path):
    raw=golden_frame()
    def capture():
        writer=TelemetryRecorder(tmp_path,max_file_bytes=len(MAGIC)+2*RECORD_BYTES,max_files=2)
        for i in range(7):writer.record(raw,received_ns=i)
        writer.close()
        assert writer.error is None and writer.written==7
    capture();capture()
    files=sorted(tmp_path.glob('*.pchi'))
    assert len(files)==2
    assert sum(p.stat().st_size for p in files)<=2*(len(MAGIC)+2*RECORD_BYTES)
    assert sum(len(list(read_capture(p))) for p in files)==3


def test_full_storage_queue_never_waits_for_disk_and_reports_drop(tmp_path):
    recorder=TelemetryRecorder(tmp_path);recorder.close()
    # Stop the consumer, then simulate a stalled writer with one occupied slot.
    recorder.stopping.clear();recorder.queue=queue.Queue(maxsize=1)
    raw=golden_frame()
    recorder.record(raw,received_ns=1)
    start=time.monotonic()
    recorder.record(raw,received_ns=2)
    assert time.monotonic()-start<.05 and recorder.dropped==1
    assert recorder.status()['droppedPackets']==1


def test_storage_error_and_wrong_frame_size_do_not_raise_into_the_link(tmp_path):
    path=tmp_path/'not-directory';path.write_text('occupied')
    recorder=TelemetryRecorder(path);recorder.thread.join(1)
    assert recorder.error is not None
    recorder.record(golden_frame(),received_ns=1)
    assert recorder.dropped==1 and recorder.status()['error']
    recorder=TelemetryRecorder(tmp_path/'ok')
    recorder.record(golden_frame()[:-1],received_ns=1);recorder.close()
    assert recorder.dropped==1 and recorder.written==0


def test_current_reaches_browser_control_and_walk_csv(tmp_path):
    link,client,service=rig();browser=service.snapshot()
    assert browser['motors'][6]['iqCurrentA']==pytest.approx(.4)
    payload,trace=decode_control_state(encode_control_state(client.latest_state(),{}))
    control=state_snapshot(payload,trace)
    assert control['motors'][6]['iqCurrentA']==pytest.approx(.4)
    link.patch(6,iq=None)
    assert service.snapshot()['motors'][6]['iqCurrentA'] is None
    payload,trace=decode_control_state(encode_control_state(client.latest_state(),{}))
    assert state_snapshot(payload,trace)['motors'][6]['iqCurrentA'] is None
    path=tmp_path/'walk.csv';logger=walk.TickLogger(str(path),metadata={})
    logger.log(elapsed=0,mode='test',command=np.zeros(3),v_body=np.zeros(3),gyro=np.zeros(3),
        gravity_body=np.array([0,0,-1]),positions=np.zeros(12),velocities=np.zeros(12),
        torques=np.zeros(12),previous_targets=np.zeros(12),new_targets=np.zeros(12),
        action=None,obs=None,snapshot=control)
    logger.close(elapsed=0,reason='test',snapshot=control)
    rows=list(csv.DictReader(path.open()))
    assert len(rows)==2 and all(None not in r for r in rows)
    assert float(rows[0]['iq_current_a_RR_knee'])==pytest.approx(.4)
    assert float(rows[-1]['iq_current_a_RR_knee'])==pytest.approx(.4)
