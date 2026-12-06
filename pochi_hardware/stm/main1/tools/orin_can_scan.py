#!/usr/bin/env python3
"""List the CAN node IDs that answer on CAN1/CAN2 (needs a MAIN1_CAN_SCAN firmware build).

The scan firmware sends only RobStride Type 17 position reads to IDs 0-127 on both
buses (ID 0 included) and reports who answered in place of the motor rows of the
state frame; this tool keeps the enable mask at zero. Stop pochi-web-api first:
only one process can own the SPI bus.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "client"))

from pochi_client import _main1_link  # noqa: E402
from pochi_client.state import CAN_LAST_ERROR  # noqa: E402

REPORTS_OFFSET = 16  # cycle::kMotorOffset: 4 x 8 bytes of "seen" bits, then 2 x 8 of counters


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/spidev0.0")
    parser.add_argument("--speed-hz", type=int, default=8_000_000)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    link = _main1_link.SpiLink(device=args.device, speed_hz=args.speed_hz, period_s=0.01,
                               rt_priority=0)
    link.start()
    try:
        time.sleep(args.seconds)
        state, stats, frames = link.latest(), link.stats(), link.take_frames()
    finally:
        link.stop()
    if state is None or not frames:
        print(f"no valid state frame: {stats.get('last_error', '')}")
        return 1
    if not state["scan_build"]:
        print("this firmware is not a MAIN1_CAN_SCAN build (configure with -DMAIN1_CAN_SCAN=ON)")
        return 1
    frame = bytes(frames[-1][2])
    reports = [frame[REPORTS_OFFSET + 8 * i:REPORTS_OFFSET + 8 * (i + 1)] for i in range(6)]
    for can in (0, 1):
        bits = reports[2 * can] + reports[2 * can + 1]
        ids = [i for i in range(128) if bits[i // 8] >> (i % 8) & 1]
        count_low, count_high, source, kind = reports[4 + can][:4]
        bus = state["buses"][can]
        print(f"CAN{can + 1}: IDs {ids if ids else 'none'}"
              f" | frames={count_low | count_high << 8} last=ID {source} type {kind}"
              f" | TEC={bus['tec']} REC={bus['rec']}"
              f" last_error={CAN_LAST_ERROR.get(bus['last_error'], bus['last_error'])}"
              f"{' error-passive' if bus['error_passive'] else ''}{' bus-off' if bus['bus_off'] else ''}"
              f"{'' if bus['started'] else ' NOT STARTED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
