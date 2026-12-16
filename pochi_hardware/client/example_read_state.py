#!/usr/bin/env python3
"""Read the robot state straight from the STM link (the web API must be stopped).

Other programs normally talk to the web API on port 8765 instead; only one
process can own the SPI bus.
"""
from __future__ import annotations

import argparse
import time

from pochi_client import PochiClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()

    with PochiClient() as robot:
        time.sleep(args.duration)
        state = robot.latest_state()
        if state is None:
            raise SystemExit("FAIL: no state frame received")
        stats = robot.stats()
        connected = sum(motor.connected for motor in state.motors)
        print(
            f"PASS: rx={stats.received_packets} rate={stats.state_hz:.1f}Hz "
            f"rtt={stats.rtt_ms:.2f}ms lost={stats.dropped_packets} "
            f"motors={connected}/12 imu={'ok' if state.imu.connected else 'missing'} "
            f"battery={state.power.battery_voltage_v:.2f}V"
        )


if __name__ == "__main__":
    main()
