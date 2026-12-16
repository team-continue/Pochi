"""Contact chatter, inconsistent feet and real motion, with no hardware transport."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pochi_rl" / "src"))
from pochi_rl.control import leg_kinematics as lk
from pochi_rl.control.state_estimator import BodyVelocityEstimator
from pochi_rl.robot import DEFAULT_JOINT_POS, JOINT_NAMES, LEGS, MOTOR_SIGN

POS = np.array([DEFAULT_JOINT_POS[j] for j in JOINT_NAMES])
SIGNS = np.array([MOTOR_SIGN[j] for j in JOINT_NAMES])


def inputs(leg_velocities=None, loads=None, accel=None, dt=.02):
    qdot = np.zeros(12)
    if leg_velocities is not None:
        for i, leg in enumerate(LEGS):
            sl = slice(3*i, 3*i+3)
            jac = lk.forward3d_jacobian(leg, *(POS[sl]*SIGNS[sl]))
            qdot[sl] = np.linalg.solve(jac, -np.array(leg_velocities[i])) * SIGNS[sl]
    torque = np.zeros(12)
    torque[1::3] = np.array(loads if loads is not None else [5.]*4)
    return dict(accel_body=np.array([0.,0.,9.81] if accel is None else accel),
                gyro_body=np.zeros(3), quaternion_wxyz=np.array([1.,0.,0.,0.]),
                joint_pos=POS.copy(), joint_vel=qdot, joint_torque=torque, dt=dt)


def test_torque_threshold_chatter_does_not_create_contacts():
    e = BodyVelocityEstimator()
    for i in range(100):
        e.step(**inputs(loads=[2.9 if i%2 else 3.1]*4))
        assert not e.diagnostics['contacts'].any()
    for _ in range(3): e.step(**inputs())
    assert e.diagnostics['contacts'].all()
    for i in range(100):
        e.step(**inputs(loads=[2.5 if i%2 else 3.1]*4))
        assert e.diagnostics['contacts'].all()
    e.step(**inputs(loads=[0.]*4))
    assert e.diagnostics['contacts'].all()
    e.step(**inputs(loads=[0.]*4))
    assert not e.diagnostics['contacts'].any()


@pytest.mark.parametrize('dt',[.01,.02,.025])
def test_contact_persistence_uses_elapsed_time(dt):
    e=BodyVelocityEstimator()
    elapsed=0
    while elapsed+dt < .06-1e-9:
        e.step(**inputs(dt=dt));elapsed+=dt
        assert not e.diagnostics['contacts'].any()
    e.step(**inputs(dt=dt))
    assert e.diagnostics['contacts'].all()


def test_three_consistent_feet_reject_one_large_outlier():
    e=BodyVelocityEstimator()
    good=np.array([.2,.05,0.])
    for _ in range(150):e.step(**inputs([good,good,good,[2.,-3.,1.]]))
    assert e.velocity == pytest.approx(good,abs=.01)
    np.testing.assert_array_equal(e.diagnostics['used_legs'],[True,True,True,False])
    assert e.diagnostics['leg_disagreement_m_s'] > 3


def test_mutually_inconsistent_stance_feet_do_not_update_velocity():
    e=BodyVelocityEstimator()
    inconsistent=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]]
    for _ in range(100):
        e.step(**inputs(inconsistent))
        assert not e.diagnostics['used_legs'].any()
        assert e.velocity == pytest.approx([0,0,0],abs=1e-12)
    assert e.diagnostics['candidate_count']==4


def test_selected_pair_must_agree_with_each_other():
    e=BodyVelocityEstimator()
    # The midpoint has two neighbours, but the endpoints disagree by 0.4 m/s.
    for _ in range(30):e.step(**inputs([[0,0,0],[.2,0,0],[.4,0,0],[3,0,0]]))
    assert e.diagnostics['used_legs'].sum()==2


@pytest.mark.parametrize('velocity',[[.3,0,0],[-.3,0,0],[0,.2,0],[0,-.2,0],[0,0,.1],[0,0,-.1]])
def test_coherent_real_motion_is_preserved(velocity):
    e=BodyVelocityEstimator()
    for _ in range(150):e.step(**inputs([velocity]*4))
    assert e.velocity==pytest.approx(velocity,abs=.01)
    assert e.diagnostics['used_legs'].all()


def test_real_acceleration_is_tracked_without_large_added_lag():
    e=BodyVelocityEstimator()
    for _ in range(20):e.step(**inputs([[0,0,0]]*4))
    for i in range(1,31):
        true_v=.02*i
        e.step(**inputs([[true_v,0,0]]*4,accel=[1.,0.,9.81]))
    assert abs(e.velocity[0]-.6)<.08
    for _ in range(100):e.step(**inputs([[.6,0,0]]*4))
    assert e.velocity[0]==pytest.approx(.6,abs=.01)


def test_large_coherent_outlier_is_rejected_by_innovation_gate():
    e=BodyVelocityEstimator()
    for _ in range(20):e.step(**inputs([[0,0,0]]*4))
    for _ in range(10):
        e.step(**inputs([[20,20,20]]*4))
        assert not e.diagnostics['used_legs'].any()
        assert e.velocity==pytest.approx([0,0,0],abs=1e-12)


def test_correction_and_output_have_time_based_change_limits():
    e=BodyVelocityEstimator()
    last=np.zeros(3)
    for i in range(100):
        v=e.step(**inputs([[.5 if i%2 else -.5,0,0]]*4))
        assert np.linalg.norm(v-last)<=e.cfg.max_output_acceleration_m_s2*.02+1e-12
        assert np.linalg.eigvalsh(e.P).min()>-1e-12
        last=v


def test_persistent_single_leg_is_supported_at_lower_confidence():
    e=BodyVelocityEstimator()
    for _ in range(4):
        e.step(**inputs([[.3,0,0]]*4,loads=[5,0,0,0]))
        assert not e.diagnostics['used_legs'].any()
    for _ in range(250):e.step(**inputs([[.3,0,0]]*4,loads=[5,0,0,0]))
    assert e.velocity[0]==pytest.approx(.3,abs=.01)
    np.testing.assert_array_equal(e.diagnostics['used_legs'],[True,False,False,False])


def test_reset_clears_contacts_smoothing_bias_and_covariance():
    e=BodyVelocityEstimator()
    for _ in range(100):e.step(**inputs([[.2,0,0]]*4))
    assert e.diagnostics['contacts'].all()
    e.reset()
    assert not e.diagnostics['contacts'].any()
    assert not e.diagnostics['used_legs'].any()
    assert e.velocity==pytest.approx([0,0,0])
    assert e.bias==pytest.approx([0,0,0])
    assert np.diag(e.P)==pytest.approx([1,1,1,.1,.1,.1])


@pytest.mark.parametrize('field',['accel_body','gyro_body','joint_pos','joint_vel','joint_torque','quaternion_wxyz'])
def test_bad_measurements_are_rejected_before_changing_filter(field):
    e=BodyVelocityEstimator();data=inputs();data[field][0]=np.nan
    with pytest.raises(ValueError,match=field):e.step(**data)
    assert e.raw_velocity==pytest.approx([0,0,0])


def test_csv_contains_imu_and_contact_diagnostics(tmp_path):
    import run_walk_hardware as walk
    path=tmp_path/'walk.csv';e=BodyVelocityEstimator()
    data=inputs()
    for _ in range(4):e.step(**data)
    logger=walk.TickLogger(str(path),metadata={'test':True})
    logger.log(elapsed=0,mode='walk',command=np.zeros(3),v_body=e.velocity,
               gyro=np.zeros(3),gravity_body=np.array([0.,0.,-1.]),
               positions=POS,velocities=np.zeros(12),torques=np.zeros(12),
               previous_targets=POS,new_targets=POS,action=np.zeros(12),obs=np.zeros(50),
               accel=data['accel_body'],quaternion=data['quaternion_wxyz'],estimator=e,
               snapshot={'stateAgeMs':3.,'motors':[]})
    logger.close()
    row=list(csv.DictReader(path.open()))[0]
    assert None not in row  # headers and rows have exactly the same length
    assert float(row['accel_z'])==9.81 and float(row['quat_w'])==1.
    assert row['contact_FL']==row['odom_used_FL']=='1'
    assert float(row['state_age_ms'])==3.
    assert float(row['odom_age_s'])==0.


def test_yaw_motion_does_not_become_false_translation():
    e=BodyVelocityEstimator()
    data=inputs();omega=np.array([0.,0.,.6]);qdot=np.zeros(12)
    for i,leg in enumerate(LEGS):
        sl=slice(3*i,3*i+3);q=POS[sl]*SIGNS[sl]
        foot=np.array(lk.forward3d(leg,*q));J=lk.forward3d_jacobian(leg,*q)
        qdot[sl]=np.linalg.solve(J,-np.cross(omega,foot))*SIGNS[sl]
    data['gyro_body']=omega;data['joint_vel']=qdot
    for _ in range(100):e.step(**data)
    assert e.velocity==pytest.approx([0,0,0],abs=1e-10)
    assert e.diagnostics['used_legs'].all()


def test_diagonal_stance_changes_at_1point5hz_preserve_translation():
    e=BodyVelocityEstimator();velocities=[]
    for tick in range(180):
        first=(tick//17)%2==0  # ~1.5 Hz cycle, two alternating diagonal pairs
        loads=[5,0,0,5] if first else [0,5,5,0]
        feet=[[.2,0,0] if force else [-.5,.8,0] for force in loads]
        velocities.append(e.step(**inputs(feet,loads=loads)))
    assert abs(np.mean(np.array(velocities)[80:,0])-.2)<.05
    assert np.max(np.abs(np.array(velocities)[80:,1]))<.08


def test_recorded_v19_failure_has_smaller_contact_chatter_and_velocity_steps():
    # Acceleration is inferred by exact inversion of the OLD Kalman updates;
    # this tests observation filtering on a fixed recorded physical trajectory.
    # It does not assert that the real robot is now stable.
    path=Path(__file__).parent/'data'/'v19_standing_oscillation_20261009.npz'
    with np.load(path) as z:
        e=BodyVelocityEstimator();velocities=[];contacts=[]
        for i in range(len(z['gyro'])):
            velocities.append(e.step(accel_body=z['reconstructed_accel'][i],
                gyro_body=z['gyro'][i],quaternion_wxyz=z['gravity_equivalent_quat'][i],
                joint_pos=z['joint_pos'][i],joint_vel=z['joint_vel'][i],
                joint_torque=z['joint_torque'][i],dt=.02))
            contacts.append(e.diagnostics['contacts'])
        old_rms=np.sqrt(np.mean(np.diff(z['velocity_before'],axis=0)**2))
    new_rms=np.sqrt(np.mean(np.diff(velocities,axis=0)**2))
    assert new_rms < old_rms*.25
    assert np.any(np.diff(np.array(contacts).astype(int),axis=0)!=0,axis=1).sum() <= 15
    assert np.isfinite(velocities).all()



def test_cyclic_collection_is_deferred_until_after_disarm(monkeypatch):
    import gc
    import asyncio
    import run_walk_hardware as walk
    import sys
    monkeypatch.setattr(sys,'argv',['run_walk_hardware.py','--mode','walk'])
    args=walk.parse_args();calls=[]
    class Link:
        def __init__(self,url): pass
        async def __aenter__(self):
            assert not gc.isenabled();return self
        async def __aexit__(self,*exc):
            assert not gc.isenabled();calls.append('connection closed')
    async def broken(*a,**k):
        assert not gc.isenabled()
        raise RuntimeError('control failed')
    async def disarm(*a,**k):
        assert not gc.isenabled();calls.append('disarm')
    def collect():
        calls.append('pre-arm collection')
        return 0
    monkeypatch.setattr(walk,'Link',Link)
    monkeypatch.setattr(walk,'load_walk_policy',lambda args:object())
    monkeypatch.setattr(walk,'run_walk',broken)
    monkeypatch.setattr(walk,'disarm',disarm)
    monkeypatch.setattr(gc,'collect',collect)
    was_enabled=gc.isenabled()
    try:
        gc.enable()
        with pytest.raises(RuntimeError,match='control failed'):
            asyncio.run(walk.main_async(args))
        assert gc.isenabled()
        assert calls==['pre-arm collection','disarm','connection closed']
        gc.disable()
        with walk._defer_cyclic_gc():assert not gc.isenabled()
        assert not gc.isenabled()  # preserve an already-disabled caller
    finally:
        if was_enabled:gc.enable()
        else:gc.disable()



@pytest.mark.parametrize('leg',list(LEGS))
def test_fast_kinematics_matches_independent_finite_difference(leg):
    rng=np.random.default_rng(401)
    for q in rng.uniform([-1,-2,-2.5],[1,2,2.5],size=(100,3)):
        foot,J=lk.forward3d_with_jacobian(leg,*q)
        np.testing.assert_allclose(foot,lk.forward3d(leg,*q),atol=1e-12)
        np.testing.assert_allclose(J,lk.forward3d_jacobian(leg,*q),atol=2e-9,rtol=1e-7)
