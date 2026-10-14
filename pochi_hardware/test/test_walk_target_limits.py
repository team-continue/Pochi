"""Model-demand, feasibility, and actual walk-send checks; no robot I/O."""
import asyncio
from contextlib import nullcontext
import csv
import sys
import numpy as np
import pytest
import torch
import run_walk_hardware as walk
from walk_target_limits import limit_walk_targets


def test_high_request_bounded_in_both_directions_with_damping():
    q=np.array([0.8,-0.8]);v=np.array([4.,-4.]);desired=np.array([2.,-2.])
    result=limit_walk_targets(desired,q,v,q,kp=140,kd=1.5,torque_limit_nm=8)
    assert np.allclose(result.limited_pd_nm,[8,-8])
    assert np.all(np.abs(result.requested_pd_nm)>100)
    assert result.limited.all()


def test_random_motor_frame_states_respect_torque_and_travel():
    rng=np.random.default_rng(10)
    for _ in range(200):
        q=rng.uniform(-1,1,12);v=rng.uniform(-6,6,12);desired=rng.uniform(-2,2,12)
        result=limit_walk_targets(desired,q,v,q,kp=140,kd=1.5,torque_limit_nm=8,
                                 rate_limit_rad_s=3,joint_limits=[(-2,2)]*12)
        assert np.max(np.abs(140*(result.targets-q)-1.5*v))<=8+1e-10
        assert np.all(np.abs(result.targets)<=2)
        normal=~result.rate_overridden
        assert np.all(np.abs(result.targets[normal]-q[normal])<=.06+1e-10)


def test_rate_constraint_when_torque_and_rate_intersect():
    result=limit_walk_targets([1.],[0.],[0.],[0.],kp=140,kd=1.5,
                             torque_limit_nm=8,rate_limit_rad_s=1)
    assert np.allclose(result.targets,[.02]) and not result.rate_overridden.any()


def test_torque_priority_reported_when_rate_infeasible():
    result=limit_walk_targets([2.],[0.],[0.],[2.],kp=140,kd=1.5,
                             torque_limit_nm=8,rate_limit_rad_s=1)
    assert result.rate_overridden[0]
    assert abs(result.limited_pd_nm[0])<=8+1e-10


def test_infeasible_motor_travel_rejected():
    with pytest.raises(RuntimeError,match='joint travel'):
        limit_walk_targets([0.],[0.],[-100.],[0.],kp=140,kd=1.5,
                           torque_limit_nm=8,joint_limits=[(0,1)])


def test_disabled_preserves_targets_and_inputs():
    raw=np.array([1.,-1.]);q=np.zeros(2);v=np.ones(2)
    result=limit_walk_targets(raw,q,v,q,kp=140,kd=1.5)
    assert np.array_equal(raw,result.targets) and np.array_equal(raw,[1.,-1.])


@pytest.mark.parametrize('field,value',[('positions',np.nan),('velocities',np.inf)])
def test_invalid_feedback_rejected(field,value):
    data=dict(policy_targets=[0.],positions=[0.],velocities=[0.],previous_targets=[0.])
    data[field]=[value]
    with pytest.raises(ValueError,match='finite'):limit_walk_targets(**data,kp=140,kd=1.5,torque_limit_nm=8)


@pytest.mark.parametrize('argv',[
    ['--walk-estimated-torque-limit-nm','nan'],
    ['--walk-estimated-torque-limit-nm','18'],
    ['--walk-estimated-torque-limit-nm','-1'],
    ['--walk-target-rate-limit-rad-s','inf'],
    ['--walk-target-rate-limit-rad-s','-1'],
    ['--kp','0','--walk-estimated-torque-limit-nm','8'],
])
def test_invalid_cli_rejected_before_arming(monkeypatch,argv):
    monkeypatch.setattr(sys,'argv',['run_walk_hardware.py']+argv)
    with pytest.raises(SystemExit):walk.parse_args()


@pytest.mark.parametrize('enabled',[False,True])
def test_actual_walk_sends_and_logs_limited_targets(monkeypatch,tmp_path,enabled):
    argv=['run_walk_hardware.py','--joystick','none','--log-file',str(tmp_path/'walk.csv')]
    if enabled:argv+=['--walk-estimated-torque-limit-nm','8','--walk-target-rate-limit-rad-s','3']
    monkeypatch.setattr(sys,'argv',argv);args=walk.parse_args()
    q=walk._DEFAULT_JOINT_POS.copy();v=np.zeros(12);ids,_=walk.joint_mapping()
    state={'allTorqueEnabled':True,'motors':[{'id':i,'name':str(i),'errorCode':0,'positionRad':float(p)}for i,p in zip(ids,q)]}
    class Link:
        snapshot=state
        def fresh_snapshot(self):return state
    class Actor:
        def __call__(self,obs):return torch.full((1,12),1.5)
    args._loaded_actor=Actor();sent=[];disarmed=[]
    async def send(link,motor_ids,targets):
        sent.append(targets.copy())
        if len(sent)==2:raise KeyboardInterrupt
    async def disarm(link,**kwargs):disarmed.append(True)
    monkeypatch.setattr(walk,'_raw_terminal',nullcontext)
    monkeypatch.setattr(walk.sys,'stdin',type('Stdin',(),{'fileno':lambda self:0})())
    monkeypatch.setattr(walk,'measured_positions',lambda *a:q)
    monkeypatch.setattr(walk,'measured_velocities',lambda *a:v)
    monkeypatch.setattr(walk,'measured_torques',lambda *a:v)
    monkeypatch.setattr(walk,'imu_reading',lambda *a:(np.array([1,0,0,0]),v[:3],np.array([0,0,9.81])))
    monkeypatch.setattr(walk,'send_targets',send);monkeypatch.setattr(walk,'disarm',disarm)
    async def run():
        loop=asyncio.get_running_loop()
        monkeypatch.setattr(loop,'add_reader',lambda *a:None);monkeypatch.setattr(loop,'remove_reader',lambda *a:None)
        return await walk._walk_loop(Link(),args,ids,q)
    assert asyncio.run(run())==130 and disarmed
    raw=walk.joint_targets(np.full(12,1.5),walk.frame_sign('canonical'))
    for target in sent:
        if enabled:assert np.max(np.abs(140*(target-q)-1.5*v))<=8+1e-10
        else:assert np.allclose(target,raw)
    rows=list(csv.DictReader((tmp_path/'walk.csv').open()));assert rows[-1]['mode']=='shutdown'
    for row,target in zip(rows[:2],sent):
        for i,n in enumerate(walk.JOINT_NAMES):
            assert float(row['policy_target_'+n])==pytest.approx(raw[i])
            assert float(row['target_'+n])==pytest.approx(target[i])
            assert float(row['action_'+n])==1.5
            if enabled:assert abs(float(row['limited_pd_nm_'+n]))<=8+1e-10
    assert float(rows[1]['obs_36'])==1.5  # preserve the saved policy's raw last-action contract
