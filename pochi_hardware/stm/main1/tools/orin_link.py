#!/usr/bin/env python3
"""Read the main_1 STM32 over the cyclic SPI link and print what it reports.

Uses the same C++ link module as the web API (pochi_client._main1_link), so the
web API must be stopped first: only one process can own the SPI bus.

    systemctl --user stop pochi-web-api
    uv run python pochi_hardware/stm/main1/tools/orin_link.py --seconds 2

Torque is never requested: the enable mask stays zero.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "client"))

from pochi_client import JOINT_BY_ID, PochiClient  # noqa: E402
from pochi_client.state import CAN_LAST_ERROR, MODE_NAMES  # noqa: E402


def show(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if math.isfinite(value) else "-"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="/dev/spidev0.0")
    parser.add_argument("--speed-hz", type=int, default=8_000_000)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--no-offsets", action="store_true",
                        help="print firmware joint angles without the host calibration offsets")
    args = parser.parse_args()

    calibration = None if args.no_offsets else Path(__file__).resolve().parents[3] / "calibration/joint_zero.json"
    client = PochiClient(device=args.device, speed_hz=args.speed_hz, rt_priority=0,
                         calibration_path=calibration)
    try:
        client.start()
    except (OSError, RuntimeError) as error:
        print(f"{args.device}: {error}\nIs pochi-web-api still running? It owns the SPI bus.",
              file=sys.stderr)
        return 2
    try:
        time.sleep(max(0.2, args.seconds))
        state, stats = client.latest_state(), client.stats()
    finally:
        client.close()
    if state is None:
        print(f"no valid state frame ({stats.invalid_packets} invalid/failed transfers): {stats.last_error}")
        return 1

    print(f"link: {stats.state_hz:.0f} Hz, {stats.received_packets} frames, "
          f"{stats.invalid_packets} invalid, {stats.dropped_packets} lost, "
          f"ack {show(stats.rtt_ms, 2)} ms, late cycles {stats.late_cycles}")
    print(f"firmware: torque {'allowed' if state.allow_mit else 'LOCKED (MAIN1_ALLOW_MIT=OFF)'}, "
          f"enabled 0x{state.enabled_mask:03x}, rejected commands {state.rejected_commands}, "
          f"loop max {state.loop_max_us} us")
    for bus in state.buses:
        status = "ok" if bus.healthy else "BUS-OFF" if bus.bus_off else "not started"
        print(f"{bus.name.upper()}: {status} TEC={bus.tec} REC={bus.rec} "
              f"last_error={CAN_LAST_ERROR.get(bus.last_error, bus.last_error)} "
              f"recoveries={bus.recoveries} rx_lost={bus.rx_lost}")
    print("ID bus joint               pos[rad]  vel    torque  iq[A]  V     age[ms] mode  fault")
    for m in state.motors:
        print(f"{m.motor_id:2d} CAN{m.bus} {JOINT_BY_ID[m.motor_id].name:18s} "
              f"{show(m.position_rad):>8s} {show(m.velocity_rad_s, 2):>6s} {show(m.torque_nm, 2):>6s} "
              f"{show(m.iq_current_a, 2):>6s} {show(m.bus_voltage_v, 1):>5s} "
              f"{show(m.age_ms, 1):>7s} {MODE_NAMES.get(m.mode, '?'):5s} "
              f"{'0x%08X' % m.fault_code if m.fault else 'none'}"
              f"{'' if m.connected else '  NO RESPONSE'}")
    imu = state.imu
    print(f"IMU: {'ok' if imu.connected else 'NOT VALID'} "
          f"q=({show(imu.quaternion_w)}, {show(imu.quaternion_x)}, {show(imu.quaternion_y)}, {show(imu.quaternion_z)}) "
          f"gyro=({show(imu.angular_velocity_x)}, {show(imu.angular_velocity_y)}, {show(imu.angular_velocity_z)}) rad/s "
          f"accel=({show(imu.acceleration_x, 2)}, {show(imu.acceleration_y, 2)}, {show(imu.acceleration_z, 2)}) m/s^2")
    power = state.power
    if power.connected:
        outputs = " ".join(f"{name}={'on' if on else 'off'}" for name, on in power.outputs.items())
        print(f"power board {power.version}: battery {show(power.battery_voltage_v, 2)} V, "
              f"bus {show(power.motor_voltage_v, 2)} V, {show(power.total_current_a, 2)} A, "
              f"branches {[round(v, 2) for v in power.branch_current_a]} A, {outputs}, "
              f"faults {power.faults or 'none'}")
    else:
        print("power board: no reply")
    connected = sum(m.connected for m in state.motors)
    return 0 if connected == 12 and imu.connected and not stats.invalid_packets else 1


if __name__ == "__main__":
    raise SystemExit(main())
