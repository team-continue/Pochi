#!/usr/bin/env python3
"""Passive Jetson-local command transport test. Never arms or moves motors.

Echo measures Teensy command acceptance; CAN/physical response is not measured.
--with-policy additionally computes estimator/actor and queues full CSV rows,
but discards every computed action and only sends disabled-command probes.
"""
from __future__ import annotations
import argparse
import asyncio
import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run_standup_hardware import Link, joint_mapping, measured_positions


def stats(values):
    return dict(count=len(values), median_ms=float(np.median(values)), p95_ms=float(np.percentile(values,95)),
                p99_ms=float(np.percentile(values,99)), max_ms=float(max(values))) if values else dict(count=0)


async def measure(args):
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    actor = logger = None
    if args.with_policy:
        import run_walk_hardware as walk
        walk.torch.set_num_threads(1)  # Match the real runner main_async.
        profile_args = SimpleNamespace(policy_profile="lp-acrl-v19", policy_joint_frame="canonical", checkpoint=str(walk.V19_EXPORT))
        actor = walk.load_walk_policy(profile_args)
        estimator = walk.BodyVelocityEstimator(walk.StateEstimatorConfig())
        sign = walk.frame_sign("canonical")
        motor_ids, _ = joint_mapping()
        logger = walk.TickLogger(str(output.with_suffix(".csv")), metadata=dict(passive=True, motors_enabled=False, computed_actions_discarded=True))
        for _ in range(20): walk.policy_action(actor, np.zeros(50), walk.V19)
    stages = {key:[] for key in ("enqueue", "cycle_compute", "tick_interval", "state_host_age", "motor_feedback_age", "estimator", "policy")}
    gc_enabled = gc.isenabled(); gc.collect(); gc.disable()
    sent = []
    try:
        async with Link(args.url) as link:
            snapshot = await link.wait_for_snapshot()
            if snapshot["torqueEnabled"] or snapshot["requestedTorqueCount"]:
                raise RuntimeError("passive test refuses enabled motors")
            deadline = time.monotonic(); previous = None
            last_action = np.zeros(12); command = np.zeros(3)
            for tick in range(args.ticks):
                started = time.monotonic_ns()
                snapshot = link.fresh_snapshot()
                if snapshot["torqueEnabled"] or snapshot["requestedTorqueCount"]:
                    raise RuntimeError("motors became enabled; stopping passive test")
                if previous is not None: stages["tick_interval"].append((started-previous)/1e6)
                previous = started
                trace = snapshot["controlTiming"]
                stages["state_host_age"].append((started-trace["state_rx_ns"])/1e6)
                ages = [m["ageMs"] for m in snapshot["motors"] if m["ageMs"] is not None]
                if ages: stages["motor_feedback_age"].append(max(ages))
                if actor is not None:
                    positions = measured_positions(snapshot, motor_ids)
                    by_id = {m["id"]:m for m in snapshot["motors"]}
                    # Torque-off feedback may omit velocity/current. This is a
                    # CPU workload test, not an estimator-accuracy experiment.
                    velocities = np.array([by_id[i]["velocityRadS"] or 0. for i in motor_ids])
                    torques = np.full(12, 6.) if args.contact_load else np.array([by_id[i]["torqueNm"] or 0. for i in motor_ids])
                    quat, gyro, accel = walk.imu_reading(snapshot)
                    before = time.monotonic_ns()
                    v = estimator.step(accel_body=accel, gyro_body=gyro, quaternion_wxyz=quat, joint_pos=positions, joint_vel=velocities, joint_torque=torques, dt=.02)
                    stages["estimator"].append((time.monotonic_ns()-before)/1e6)
                    gravity = walk.gravity_direction_body(quat)
                    obs = walk.build_observation(base_lin_vel=v, base_ang_vel=gyro, gravity_body=gravity, command=command, joint_pos=positions, joint_vel=velocities, last_action=last_action, elapsed_s=tick*.02, sign=sign, phase=np.zeros(2))
                    before = time.monotonic_ns()
                    action = walk.policy_action(actor, obs, walk.V19)
                    stages["policy"].append((time.monotonic_ns()-before)/1e6)
                    last_action = action
                before = time.monotonic_ns()
                if args.passive_targets:
                    # Exact target path, holding only measured positions with
                    # every enable flag still off; computed actions discarded.
                    can_ids = list(range(12))
                    await link.send_positions(can_ids, measured_positions(snapshot, can_ids))
                else:
                    await link.send_probe()
                sent.append(link.sequence)
                stages["enqueue"].append((time.monotonic_ns()-before)/1e6)
                if logger:
                    logger.log(elapsed=tick*.02, mode="passive_latency", command=command, v_body=v, gyro=gyro, gravity_body=gravity,
                               positions=positions, velocities=velocities, torques=torques, previous_targets=positions,
                               new_targets=positions, action=action, obs=obs, accel=accel, quaternion=quat, estimator=estimator, snapshot=snapshot)
                stages["cycle_compute"].append((time.monotonic_ns()-started)/1e6)
                deadline += .02
                await asyncio.sleep(max(0., deadline-time.monotonic()))
                if time.monotonic()-deadline > .02: deadline=time.monotonic()
            await asyncio.sleep(.1)
            timings = list(link.timings)
            final = link.fresh_snapshot()
            assert not final["torqueEnabled"] and not final["requestedTorqueCount"]
        pairs = dict(request_to_api=("created_ns","received_ns"), api_to_udp=("received_ns","udp_sent_ns"),
                     udp_to_teensy_echo=("udp_sent_ns","echo_ns"), request_to_teensy_echo=("created_ns","echo_ns"),
                     request_to_policy_echo=("created_ns","policy_received_ns"))
        for key,(start,end) in pairs.items():
            stages[key] = [(t[end]-t[start])/1e6 for t in timings if t[start] and t[end] >= t[start]]
        result = dict(policy_threads=1 if actor is not None else None, mode="binary_control_passive", with_policy=args.with_policy, synthetic_contact_load=args.contact_load, motors_enabled=False,
                      ticks=args.ticks, sent_requests=len(sent), request_kind="disabled_measured_targets" if args.passive_targets else "disabled_probe", observed_unique_echoes=len(timings),
                      stages={key:stats(values) for key,values in stages.items()},
                      missed_20ms_compute=sum(x>20 for x in stages["cycle_compute"]),
                      limitation="Jetson-local monotonic clocks. Echo proves Teensy acceptance, not CAN transmission, motor response or physical motion. Torque-off velocities/currents may use zero fallback.")
        output.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result, indent=2))
    finally:
        if gc_enabled: gc.enable()
        if logger: logger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8765/control")
    parser.add_argument("--ticks", type=int, default=250)
    parser.add_argument("--with-policy", action="store_true")
    parser.add_argument("--contact-load", action="store_true", help="synthetic estimator contact workload; never motor commands")
    parser.add_argument("--passive-targets", action="store_true", help="test full target frames with torque off, using measured positions only")
    parser.add_argument("--output", default="logs/control_path_latency.json")
    args = parser.parse_args()
    if args.ticks < 1: parser.error("--ticks must be positive")
    asyncio.run(measure(args))


if __name__ == "__main__": main()
