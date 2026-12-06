"""Fault injection without a robot: real firmware state machine + host service."""
import asyncio
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from pochi_client.protocol import STATE_FAULT_DAMPING, STATE_CAN_READY, STATE_TORQUE_ACTIVE
from pochi_client.control_wire import state_snapshot
from pochi_hardware.web.server import WebControlService
from test_control_path import TraceClient
import run_walk_hardware as walk
from test_walk_v19 import args


def running_client():
    client = TraceClient()
    service = WebControlService(client)
    service.enable_all()
    client.state.header = replace(client.state.header, flags=STATE_CAN_READY | STATE_TORQUE_ACTIVE)
    for m in client.state.motors:
        m.flags |= 8
    return client, service


def test_abort_latches_zero_stiffness_and_does_not_enable_faulty_or_previously_off_motor():
    client, service = running_client()
    client.state.motors[6].flags |= 64
    client.state.motors[6].error_code = 0x20002
    client.state.motors[9].flags &= ~2  # CAN lost
    client.state.motors[0].flags &= ~8  # Already off: must not re-enable.
    service.enter_fault_damping()
    assert service._requested_motor_ids == set(range(12)) - {0, 6, 9}
    for i, cmd in client.commands.items():
        assert cmd['enable'] == (i in service._requested_motor_ids)
        assert (cmd['kp'], cmd['kd'], cmd['velocity_rad_s'], cmd['torque_nm']) == (0, 3, 0, 0)
    service.set_gains(140, 1.5)
    assert service.kp == 0 and service.kd == 3
    with pytest.raises(ValueError, match='latched'):
        service.enable_all()
    with pytest.raises(ValueError, match='latched'):
        service.set_motor_enabled(6, True)
    # Further CAN loss shrinks the set. A recovered motor never returns.
    client.state.motors[1].flags &= ~2
    client.state.motors[6].flags &= ~64
    client.state.motors[6].error_code = 0
    service.enter_fault_damping()
    assert 1 not in service._requested_motor_ids and 6 not in service._requested_motor_ids


def test_firmware_latch_propagates_to_binary_and_browser_and_stop_wins():
    client, service = running_client()
    client.state.header = replace(client.state.header, flags=client.state.header.flags | STATE_FAULT_DAMPING)
    snapshot = service.snapshot()
    assert snapshot['faultDamping'] and snapshot['safetyState'] == 'FAULT DAMPING'
    assert not snapshot['canEnableTorque']
    assert all(not m['canEnableTorque'] for m in snapshot['motors'])
    binary = state_snapshot(client.state, dict(server_sent_ns=10, state_rx_ns=5))
    assert binary['faultDamping'] and binary['safetyState'] == 'FAULT DAMPING'
    assert not binary['canEnableTorque']
    service.disable_all()
    # Stale firmware state after OFF must not restart the service's latch/commands.
    service._sync_firmware_safety(client.state)
    assert not service.fault_damping and not service.torque_enabled and client.disabled
    assert not service._requested_motor_ids
    service.emergency_stop_all()
    assert client.stopped


def test_control_timeout_still_disables_fault_damping():
    client, service = running_client()
    service.enter_fault_damping()
    service.control_owner = object()
    service.control_received_at = 0
    service.check_control_timeout()
    assert client.disabled and not service.torque_enabled


@pytest.mark.parametrize('failure', [None, 'stale', 'csv'])
def test_abort_wait_keeps_heartbeat_and_log_until_explicit_quit(monkeypatch, args, failure):
    sent, rows = [], []
    keys = asyncio.Queue()
    class Link:
        calls = 0
        def fresh_snapshot(self):
            self.calls += 1
            if failure == 'stale' and self.calls > 2:
                raise RuntimeError('state stale')
            return dict(motors=[dict(id=i, positionRad=None if i == 6 else .1,
                                   velocityRadS=0., torqueNm=0.) for i in range(12)])
        async def send(self, msg):
            sent.append(msg)
    class Logger:
        def log(self, **row):
            rows.append(row)
            if failure == 'csv':
                keys.put_nowait('q')
                raise OSError('injected disk failure')
            # Motion/damping-toggle inputs must be discarded during latched wait.
            for key in ('d', 'r', '1', 'g') if len(rows) == 1 else ('q',):
                keys.put_nowait(key)
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    async def off(link, *, emergency=False):
        sent.append(dict(off=True, emergency=emergency))
    monkeypatch.setattr(walk, 'disarm', off)
    result = asyncio.run(walk._abort_damping_loop(Link(), args, list(range(12)),
                        'CAN 6 fault 0x20002', keys=keys, logger=Logger()))
    assert sent[0] == dict(type='faultDamping')
    assert any(m.get('type') == 'controlHeartbeat' for m in sent)
    assert rows and all(r['mode'] == 'fault-damping' and r['abort_reason'] == 'CAN 6 fault 0x20002' for r in rows)
    assert sent[-1] == dict(off=True, emergency=(failure == 'stale'))
    assert result == (1 if failure == 'stale' else 130)


def test_real_firmware_fault_state_machine_with_stubbed_can(tmp_path):
    source_dir = Path(__file__).resolve().parents[1] / 'firmware/teensy41_test/src'
    (tmp_path/'Arduino.h').write_text('''#pragma once
#include <cstdint>
#include <algorithm>
inline uint32_t fake_us=1000000;
inline uint32_t micros(){return fake_us;}
inline uint32_t millis(){return fake_us/1000;}
inline void delay(int){}
template<class T> T constrain(T x,T low,T high){return std::max(low,std::min(high,x));}
''')
    (tmp_path/'FlexCAN_T4.h').write_text('''#pragma once
#include <cstdint>
constexpr int CAN3=0,RX_SIZE_256=0,TX_SIZE_16=0;
struct CAN_message_t { struct {bool extended=true;} flags; uint8_t len=8; uint32_t id=0; uint8_t buf[8]={}; };
template<int,int,int> struct FlexCAN_T4 {
 void begin(){} void setBaudRate(int){} void setMaxMB(int){} void enableFIFO(){}
 template<class T> void onReceive(T){} void enableFIFOInterrupt(){}
};
''')
    (tmp_path/'fake_motor.h').write_text('''#pragma once
#include "FlexCAN_T4.h"
constexpr int move_control_mode=0,Communication_Type_GetSingleParameter=17,Communication_Type_MotorRequest=2;
enum class ActuatorType {ROBSTRIDE_02};
template<int,int,int> struct RoboStride {
 template<class... T> explicit RoboStride(T...){}
 bool fault=false; int stops=0,enables=0,clears=0,sends=0;
 float kp=-1,kd=-1,vel=-1,torque=-1;
 struct {float position_rad=0,velocity_rad_s=0,torque_nm=0,temp_mos=0;} feedback;
 struct {struct {float data=0;} iqf,mechPos;} drw;
 bool hasFault() const {return fault;}
 uint32_t errorCode() const {return fault?0x20002:0;}
 uint8_t statusPattern(){return 2;}
 bool stopMotorNonBlocking(bool clear){++stops;clears+=clear;return true;}
 bool enableMotorNonBlocking(){++enables;return true;}
 bool setRunModeNonBlocking(int){return true;}
 bool requestParameterNonBlocking(uint16_t){return true;}
 bool setCanFrame(const CAN_message_t&){return false;}
 float rawToJointPosition(float x){return x;}
 bool sendMitCommand(float,float v,float p,float d,float t){++sends;vel=v;kp=p;kd=d;torque=t;return true;}
};
''')
    # Exercise the actual state-machine implementation, replacing only CAN I/O.
    (tmp_path/'can3_under_test.h').write_text((source_dir/'can3.h').read_text().replace('#include "robostride.h"', '#include "fake_motor.h"'))
    (tmp_path/'test.cc').write_text(r'''
#include <cassert>
#include "can3_under_test.h"
using namespace can3_detail;
void setup() {
 fault_damping=false; ready=true; arm_granted=true; rearm_required=false;
 has_command=true; emergency_stop=false; was_host_communication_alive=true;
 last_command_ms=millis(); initialization_pass_complete=true;
 armed_enable_mask=kAllMotorMask; previous_enable_mask=kAllMotorMask;
 arm_granted_us=fake_us-500000; run_mode_lost=false;
 for(size_t i=0;i<CAN3_MOTOR_COUNT;++i){
  initialized[i]=encoder_valid[i]=effective_enabled[i]=enable_confirmed[i]=true;
  encoder_position_rad[i]=0; last_rx_us[i]=fake_us;
  reported_mode_status[i]=kMotorModeRun; enable_confirmed_us[i]=fake_us-500000;
  commands[i]={};commands[i].motor_id=i;commands[i].control_mode=CAN3_CONTROL_MIT;
  commands[i].flags=CAN3_COMMAND_ENABLE;commands[i].kp=140;commands[i].kd=1.5;
  motors[i].fault=false;motors[i].stops=motors[i].clears=motors[i].enables=motors[i].sends=0;
 }
}
int main(){
 setup();motors[6].fault=true;
 update_safety_state(fake_us);
 assert(fault_damping && ready && arm_granted && !rearm_required);
 assert(armed_enable_mask==(kAllMotorMask & ~(1<<6)));
 assert(motors[6].stops==1 && motors[6].clears==0);
 // Subsequent normal host targets/gains cannot restore stiffness or add ID6.
 Can3MitCommand incoming[12];for(int i=0;i<12;++i){incoming[i]=commands[i];incoming[i].kp=140;incoming[i].kd=1.5;incoming[i].velocity_rad_s=10;incoming[i].torque_nm=10;}
 motors[6].fault=false;
 assert(can3_apply_commands(incoming,12,5,false));
 assert(!(armed_enable_mask & (1<<6)));
 for(int i=0;i<12;++i){assert(commands[i].kp==0 && commands[i].kd==3 && commands[i].velocity_rad_s==0 && commands[i].torque_nm==0);}
 // Run a complete real scheduler cycle; only eleven actual damping frames.
 last_slot_us=fake_us-1000;
 for(int i=0;i<12;++i){can3_loop();fake_us+=1000;}
 for(int i=0;i<12;++i){assert(motors[i].enables==0);assert(motors[i].clears==0);if(i!=6){assert(motors[i].sends==1 && motors[i].kp==0 && motors[i].kd==3 && motors[i].vel==0 && motors[i].torque==0);}}
 last_rx_us[9]=fake_us-kConnectionTimeoutUs-1;
 update_safety_state(fake_us);assert(!(armed_enable_mask & (1<<9)) && fault_damping);
 // Explicit E-STOP overrides latch and stops all motors.
 assert(can3_apply_commands(incoming,12,6,true));
 assert(!fault_damping && !arm_granted && rearm_required && !ready);
 for(int i=0;i<12;++i)assert(motors[i].stops>0);
 setup();run_mode_lost=true;enable_confirmed[6]=effective_enabled[6]=false;
 update_safety_state(fake_us);assert(fault_damping && !(armed_enable_mask & (1<<6)));
 // Explicit OFF clears latch through initialization; future ON still needs READY.
 for(int i=0;i<12;++i){incoming[i]=commands[i];incoming[i].flags=0;}
 assert(can3_apply_commands(incoming,12,7,false));assert(!fault_damping && !arm_granted && !ready);
 setup();motors[6].fault=true;update_safety_state(fake_us);
 fake_us+=51000;update_safety_state(fake_us);
 assert(!fault_damping && !ready && !arm_granted && rearm_required);
 // Software-only abort uses the command bit, without an actuator fault.
 setup();for(int i=0;i<12;++i){incoming[i]=commands[i];incoming[i].flags|=CAN3_COMMAND_FAULT_DAMPING;}
 assert(can3_apply_commands(incoming,12,8,false));assert(fault_damping && armed_enable_mask==kAllMotorMask);
 // Failed/pending axes must not be enabled by fallback during partial arming.
 setup();enable_confirmed[11]=effective_enabled[11]=false;motors[6].fault=true;
 update_safety_state(fake_us);assert(fault_damping && !(armed_enable_mask & (1<<11)));
}
''')
    executable=tmp_path/'firmware_test'
    subprocess.run(['g++','-std=c++17','-Wall','-Werror', '-I',str(tmp_path),
                    '-I',str(source_dir),str(tmp_path/'test.cc'),'-o',str(executable)],check=True)
    subprocess.run([str(executable)],check=True)


@pytest.mark.parametrize('firmware_latched', [False, True])
def test_walk_abort_enters_wait_on_same_link_without_disarming(monkeypatch, args, firmware_latched):
    import numpy as np
    args.log_file = None
    args._loaded_actor = object()
    monkeypatch.setattr(walk.sys, 'stdin', type('Stdin', (), {'fileno': lambda self: 0})())
    class Link:
        def fresh_snapshot(self):
            if firmware_latched:
                return dict(faultDamping=True)
            raise RuntimeError('injected walking abort')
    link = Link()
    calls = []
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    monkeypatch.setattr(walk, '_open_gamepad', lambda a: None)
    async def wait(actual_link, actual_args, ids, reason, **kwargs):
        assert actual_link is link
        assert 'ABORT:' in reason
        assert kwargs['keys'] is not None
        calls.append(reason)
        return 130
    async def unexpected_off(*a, **kw):
        pytest.fail('ABORT must enter wait before torque OFF')
    monkeypatch.setattr(walk, '_abort_damping_loop', wait)
    monkeypatch.setattr(walk, 'disarm', unexpected_off)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop, 'add_reader', lambda *a: None)
        monkeypatch.setattr(loop, 'remove_reader', lambda *a: None)
        return await walk._walk_loop(link, args, walk.joint_mapping()[0], np.zeros(12))
    assert asyncio.run(run()) == 130 and len(calls) == 1


def test_fault_wait_writes_real_csv_with_fault_and_current(monkeypatch, args, tmp_path):
    import csv
    client, service = running_client()
    client.state.motors[6].error_code = 0x20002
    client.state.motors[6].flags |= 64
    snapshot = service.snapshot()
    keys = asyncio.Queue()
    args.log_file = str(tmp_path/'fault.csv')
    logger = walk.TickLogger(args.log_file, metadata={})
    class Link:
        snapshot = None
        heartbeats = 0
        def fresh_snapshot(self): return snapshot
        async def send(self, msg):
            if msg['type'] == 'controlHeartbeat':
                self.heartbeats += 1
                if self.heartbeats == 2: keys.put_nowait('q')
    monkeypatch.setattr(walk, '_raw_terminal', nullcontext)
    async def off(*a, **kw): pass
    monkeypatch.setattr(walk, 'disarm', off)
    try:
        assert asyncio.run(walk._abort_damping_loop(Link(), args, walk.joint_mapping()[0],
                          'CAN 6 fault', keys=keys, logger=logger)) == 130
    finally:
        logger.close(elapsed=0., reason="CAN 6 fault", snapshot=snapshot)
    rows=list(csv.DictReader(Path(args.log_file).open()))
    assert len(rows) == 3 and all(r['mode']=='fault-damping' for r in rows[:-1])
    assert rows[-1]['mode'] == 'shutdown'
    assert float(rows[-1]['t']) >= float(rows[-2]['t'])
    rows = rows[:-1]
    assert all(r['abort_reason']=='CAN 6 fault' and r['event']=='fault-damping' for r in rows)
    assert rows[0]['iq_current_a_RR_knee'] == '0.4'
    assert rows[0]['error_code_RR_knee'] == '131074'
