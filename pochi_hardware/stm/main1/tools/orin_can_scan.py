#!/usr/bin/env python3
"""List the CAN node IDs that answer on CAN1/CAN2 (needs a MAIN1_CAN_SCAN firmware build).

The scan firmware sends only RobStride Type 17 position reads to IDs 0-127 on both
buses (ID 0 included) and reports who answered; this tool keeps the enable mask at zero.
"""
import argparse
import time

import spidev

import orin_cyclic as oc

SCAN_SEEN, SCAN_BUS = 5, 6
LEC = {0: "none", 1: "stuff", 2: "form", 3: "no ACK", 4: "bit1", 5: "bit0", 6: "CRC", 7: "none"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/spidev0.0")
    parser.add_argument("--speed-hz", type=int, default=4_000_000)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    bus, device = (int(part) for part in args.device.removeprefix("/dev/spidev").split("."))
    spi = spidev.SpiDev()
    spi.open(bus, device)
    spi.mode, spi.max_speed_hz, spi.bits_per_word = 0, args.speed_hz, 8
    link = oc.CyclicSpi(spi)
    time.sleep(0.15)

    seen, state, errors = {}, {}, 0
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        started = time.monotonic()
        try:
            diag = link.exchange(enable=0).diagnostic
        except oc.ProtocolError:
            errors += 1
        else:
            if diag.kind == SCAN_SEEN:
                seen[diag.slot] = diag.raw
            elif diag.kind == SCAN_BUS:
                state[diag.slot] = diag.raw
        time.sleep(max(0.0, 0.01 - (time.monotonic() - started)))
    spi.close()

    if not seen and not state:
        print(f"no scan reports ({errors} SPI errors): is this a MAIN1_CAN_SCAN build?")
        return 1
    for can in (0, 1):
        bits = seen.get(2 * can, bytes(8)) + seen.get(2 * can + 1, bytes(8))
        ids = [i for i in range(128) if bits[i // 8] >> (i % 8) & 1]
        line = f"CAN{can + 1}: IDs {ids if ids else 'none'}"
        if can in state:
            tec, rec, lec, flags, lo, hi, source, kind = state[can]
            line += (f" | frames={lo | hi << 8} last=ID {source} type {kind}"
                     f" | TEC={tec} REC={rec} last_error={LEC.get(lec, lec)}"
                     f"{' error-passive' if flags & 1 else ''}{' bus-off' if flags & 4 else ''}"
                     f"{'' if flags & 8 else ' NOT STARTED'}")
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
