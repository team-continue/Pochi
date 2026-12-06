"""Current freshness, scheduling, transient capture and bounded storage; no torque."""
import csv
import math
import queue
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pochi_client import encode_state
from pochi_client.client import PochiClient
from pochi_client.control_wire import state_snapshot
from pochi_client.telemetry_log import TelemetryRecorder, MAGIC, RECORD_BYTES, read_capture, export_csv
from pochi_hardware.web.server import WebControlService
from test_client import fake_state
from test_web_server import FakeClient
import run_walk_hardware as walk


def test_current_idle_schedule_freshness_missing_and_clock_wrap(tmp_path):
    header=Path(__file__).resolve().parents[1]/"firmware/teensy41_test/src"
    source=tmp_path/"current.cc"
    source.write_text(r"""
    #include <cassert>
    #include "current_poll.h"
    int main() {
      pochi::CurrentSample sample;
      assert(std::isnan(sample.fresh(0)));
      sample.observe(-8.25f, 1000);
      assert(sample.fresh(121000) == -8.25f);
      assert(std::isnan(sample.fresh(121001)));
      sample.observe(NAN, 121001);
      assert(std::isnan(sample.fresh(121001)));
      sample.observe(1.0f, 0xfffffff0u);
      assert(sample.fresh(20) == 1.0f);
      assert(std::isnan(sample.fresh(200000)));
      pochi::CurrentPollSchedule schedule;
      assert(!schedule.due(10000, 600, false));
      assert(!schedule.due(10000, 499, true));
      assert(!schedule.due(10000, 750, true));
      assert(!schedule.due(4999, 600, true));
      assert(schedule.due(10000, 500, true));
      unsigned requests=0;
      // A slow/missing diagnostic reply is never waited for. Motion slots
      // are always skipped and each motor gets 16 or 17 polls per second.
      unsigned count[12]={};
      for(unsigned now=0;now<1000000;now+=50) {
        if(schedule.due(now, now%1000, true)) {
          ++count[schedule.next_motor]; ++requests;
          schedule.sent(now,12);
        }
      }
      assert(requests<=200 && requests>=190);
      for(auto n:count) assert(n>=15 && n<=17);
      schedule.last_sent_us=0xfffffff0u;
      assert(schedule.due(6000,600,true));
    }
    """)
    executable=tmp_path/"current"
    subprocess.run(["g++","-std=c++17","-Wall","-Wextra","-Werror","-I",str(header),str(source),"-o",str(executable)],check=True)
    subprocess.run([str(executable)],check=True)


def test_every_received_fault_survives_clear_and_csv_export(tmp_path):
    recorder=TelemetryRecorder(tmp_path)
    client=PochiClient();client.telemetry_recorder=recorder
    state=fake_state(1,0)
    motors=list(state.motors)
    motors[6]=replace(motors[6],iq_current_a=-11.5,error_code=1<<17)
    fault=replace(state,motors=motors)
    client._record_state(fault,raw_packet=encode_state(fault))
    client._record_state(state,raw_packet=encode_state(state))
    recorder.close()
    assert recorder.error is None and recorder.written==2 and recorder.dropped==0
    packets=list(read_capture(recorder.path))
    assert packets[0][2].motors[6].error_code==1<<17
    assert packets[0][2].motors[6].iq_current_a==-11.5
    assert packets[1][2].motors[6].error_code==0
    assert packets[0][0]>0 and packets[0][1]>0
    output=tmp_path/'export.csv';export_csv([recorder.path],output)
    rows=list(csv.DictReader(output.open()))
    assert len(rows)==24 and rows[6]['error_code_hex']=='0x00020000'
    assert float(rows[6]['iq_current_a'])==-11.5
    # Loss of power can truncate only the final record; earlier records remain.
    with recorder.path.open('ab') as f: f.write(b'torn')
    assert len(list(read_capture(recorder.path)))==2


def test_capture_rotation_has_global_capacity_and_survives_restart(tmp_path):
    raw=encode_state(fake_state(1,0))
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
    raw=encode_state(fake_state(1,0))
    recorder.record(raw,received_ns=1)
    start=time.monotonic()
    recorder.record(raw,received_ns=2)
    assert time.monotonic()-start<.05 and recorder.dropped==1
    assert recorder.status()['droppedPackets']==1


def test_storage_error_is_visible_and_does_not_raise_into_receiver(tmp_path):
    path=tmp_path/'not-directory';path.write_text('occupied')
    recorder=TelemetryRecorder(path);recorder.thread.join(1)
    assert recorder.error is not None
    recorder.record(encode_state(fake_state(1,0)),received_ns=1)
    assert recorder.dropped==1 and recorder.status()['error']


def test_current_reaches_browser_control_and_walk_csv(tmp_path):
    client=FakeClient();browser=WebControlService(client).snapshot()
    assert browser['motors'][6]['iqCurrentA']==pytest.approx(.4)
    trace=dict(state_rx_ns=100,server_sent_ns=200)
    control=state_snapshot(client.state,trace)
    assert control['motors'][6]['iqCurrentA']==pytest.approx(.4)
    client.state.motors[6].iq_current_a=math.nan
    assert WebControlService(client).snapshot()['motors'][6]['iqCurrentA'] is None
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
