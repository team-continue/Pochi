import asyncio
import csv
from types import SimpleNamespace
import numpy as np
import pytest
import run_walk_hardware as walk
from imu_stationary_reset import StationaryImuReset
from pochi_rl.control.state_estimator import BodyVelocityEstimator, projected_gravity
from gamepad_poses import GamepadPoseController


def sample(reset, i, *, now=None, q=None, gyro=None, accel=None, vel=None, **imu):
    q = np.array([np.cos(.1), np.sin(.1), 0., 0.]) if q is None else q
    return reset.observe(imu=dict(dict(connected=True, ageMs=2., sampleCounter=i), **imu),
                         quaternion=q, gyro=np.array([.003,-.004,.006]) if gyro is None else gyro,
                         accel=-projected_gravity(q)+[.05,-.03,.04] if accel is None else accel,
                         joint_vel=np.zeros(12) if vel is None else vel,
                         now=i*.02 if now is None else now, reason='test')


def test_offsets_remove_static_error_and_preserve_real_tilt():
    r=StationaryImuReset()
    for i in range(51):
        done=sample(r,i)
    assert done and r.count==1
    q=np.array([np.cos(.1),np.sin(.1),0.,0.])
    corrected=r.correct(q,np.array([.003,-.004,.006]),-projected_gravity(q)+[.05,-.03,.04])
    assert corrected[0] is q
    np.testing.assert_allclose(corrected[1],0,atol=1e-14)
    np.testing.assert_allclose(corrected[2],-projected_gravity(q),atol=1e-14)
    assert abs(walk.gravity_direction_body(corrected[0])[1])>.1


@pytest.mark.parametrize('bad', ['stale','duplicate','gyro','encoders','accel','nonfinite','quaternion','noise'])
def test_invalid_or_moving_samples_never_replace_offsets(bad):
    r=StationaryImuReset(); r.gyro_bias[:]=.001; r.accel_bias[:]=.02
    for i in range(100):
        kw={}
        if bad=='stale': kw['ageMs']=100.
        if bad=='gyro': kw['gyro']=np.array([0.,0.,.2])
        if bad=='encoders': kw['vel']=np.ones(12)*.3
        if bad=='accel': kw['accel']=np.array([1.,0.,9.81])
        if bad=='nonfinite': kw['gyro']=np.array([np.nan,0.,0.])
        if bad=='quaternion': kw['q']=np.zeros(4)
        if bad=='noise': kw['gyro']=np.array([.03*(-1)**i,0.,0.])
        if bad=='duplicate':
            assert not sample(r,1,now=i*.02,**kw)
        else:
            assert not sample(r,i,**kw)
    assert r.count==0
    np.testing.assert_allclose(r.gyro_bias,.001)
    np.testing.assert_allclose(r.accel_bias,.02)


def test_motion_breaks_stationary_window_and_recovery_requires_full_second():
    r=StationaryImuReset()
    for i in range(40): assert not sample(r,i)
    assert not sample(r,40,gyro=np.ones(3))
    for i in range(41,91): assert not sample(r,i)
    assert sample(r,91)


def test_pose_completion_and_reset_once_per_down_visit(monkeypatch):
    monkeypatch.setattr('sys.argv',['run_walk_hardware.py','--joystick','none'])
    args=walk.parse_args(); motion=GamepadPoseController(args,walk.joint_mapping()[1])
    q=motion.nominal['stand'].copy(); motion.request('down',q)
    assert not motion.settled_down
    for i in range(650): q,_=motion.act(q,.02)
    assert motion.settled_down
    ids=walk.joint_mapping()[0]
    snap=dict(imu={},motors=[dict(id=i,velocityRadS=0.) for i in ids])
    raw=(np.array([1.,0.,0.,0.]),np.array([.003,0.,0.]),np.array([0.,0.,9.81]))
    monkeypatch.setattr(walk,'imu_reading',lambda s:raw)
    now=[0.]; monkeypatch.setattr(walk.time,'monotonic',lambda:now[0])
    est=BodyVelocityEstimator(); est.x[:]=1.
    results=[]
    for i in range(150):
        now[0]=i*.02; snap['imu']=dict(connected=True,ageMs=1.,sampleCounter=i)
        results.append(walk._down_imu_reset(args,motion,snap,est,ids,True))
    assert sum(results)==1 and args._imu_stationary_reset.count==1
    np.testing.assert_array_equal(est.x,np.zeros(6))
    motion.request('stand',q)
    walk._down_imu_reset(args,motion,snap,est,ids,True)
    assert not args._imu_down_reset_done
    motion.request('down',q)
    for i in range(650): q,_=motion.act(q,.02)
    for i in range(151,203):
        now[0]=i*.02; snap['imu']['sampleCounter']=i
        walk._down_imu_reset(args,motion,snap,est,ids,True)
    assert args._imu_stationary_reset.count==2


def test_startup_samples_without_sending_commands(monkeypatch):
    args=SimpleNamespace(no_imu_stationary_reset=False)
    ids=walk.joint_mapping()[0]; now=[0.]
    class Link:
        def fresh_snapshot(self):
            return dict(imu=dict(connected=True,ageMs=1.,sampleCounter=int(round(now[0]*50))),
                        motors=[dict(id=i,velocityRadS=0.) for i in ids])
        async def send(self,*a): raise AssertionError('startup must not send')
        async def send_positions(self,*a): raise AssertionError('startup must not send')
    monkeypatch.setattr(walk.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(walk,'imu_reading',lambda s:(np.array([1.,0.,0.,0.]),np.zeros(3),np.array([0.,0.,9.81])))
    async def sleep(dt): now[0]+=dt
    monkeypatch.setattr(walk.asyncio,'sleep',sleep)
    asyncio.run(walk._startup_imu_reset(Link(),args,ids))
    assert args._imu_stationary_reset.count==1
    assert now[0]<1.1


def test_csv_records_raw_corrected_values_offsets_and_reset_count(tmp_path):
    r=StationaryImuReset()
    for i in range(51):sample(r,i)
    args=SimpleNamespace(_imu_stationary_reset=r,no_imu_stationary_reset=False)
    raw=np.array([.003,-.004,.006]); q=np.array([1.,0.,0.,0.])
    snap=dict(imu=dict(connected=True,quaternionW=1.,quaternionX=0.,quaternionY=0.,quaternionZ=0.,
                      angularVelocityX=raw[0],angularVelocityY=raw[1],angularVelocityZ=raw[2],
                      accelerationX=.05,accelerationY=-.03,accelerationZ=9.85))
    q,g,a=walk._walk_imu_reading(snap,args)
    file=tmp_path/'walk.csv'; logger=walk.TickLogger(str(file),metadata={})
    logger.log(elapsed=0.,mode='walk',command=np.zeros(3),v_body=np.zeros(3),gyro=g,
               gravity_body=np.array([0.,0.,-1.]),positions=np.zeros(12),velocities=np.zeros(12),
               torques=np.zeros(12),previous_targets=np.zeros(12),new_targets=np.zeros(12),
               action=None,obs=None,accel=a,quaternion=q,snapshot=snap)
    logger.close()
    row=next(csv.DictReader(file.open()))
    assert row['imu_reset_count']=='1'
    assert float(row['imu_raw_gyro_z'])==pytest.approx(.006)
    assert float(row['imu_gyro_bias_z'])==pytest.approx(.006)
    assert abs(float(row['gyro_z']))<1e-14
    assert None not in row
