"""Legacy v2 diagnostic reader (not compatible with current cyclic firmware)."""

from __future__ import annotations

import argparse
import binascii
import math
import re
import struct
import time
from dataclasses import dataclass
from typing import Protocol

VERSION = 2
FRAME_BYTES = 32
READ_ATTITUDE = 0x02
ATTITUDE = 0x82
PERIOD_NS = 10_000_000
MIN_CS_HIGH_NS = 5_000_000
_HEADER = struct.Struct("<2sBBI")
_PAYLOAD = struct.Struct("<I4fBB")
_CRC = struct.Struct("<H")


class ProtocolError(ValueError):
    """The previous request did not produce a usable reply."""


class SpiDevice(Protocol):
    def xfer2(self, data: list[int]) -> list[int]: ...


@dataclass(frozen=True)
class Attitude:
    timestamp_us: int
    quaternion: tuple[float, float, float, float]  # w, x, y, z
    valid: bool


def _crc(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xFFFF)


def read_request(sequence: int) -> bytes:
    body = _HEADER.pack(b"PC", VERSION, READ_ATTITUDE, sequence) + bytes(_PAYLOAD.size)
    return body + _CRC.pack(_crc(body))


def decode_attitude(frame: bytes, expected_sequence: int) -> Attitude:
    if len(frame) != FRAME_BYTES or _crc(frame[:-2]) != _CRC.unpack(frame[-2:])[0]:
        raise ProtocolError("SPI frame length or CRC mismatch")
    magic, version, opcode, sequence = _HEADER.unpack_from(frame)
    if (magic, version, opcode, sequence) != (b"PC", VERSION, ATTITUDE, expected_sequence):
        raise ProtocolError("unexpected SPI reply type, version or sequence")
    timestamp, w, x, y, z, flags, reserved = _PAYLOAD.unpack_from(frame, _HEADER.size)
    quaternion = (w, x, y, z)
    if reserved or flags & ~1 or not all(map(math.isfinite, quaternion)):
        raise ProtocolError("invalid orientation payload")
    return Attitude(timestamp, quaternion, bool(flags & 1))


class AttitudeReader:
    """One transfer per poll; the reply belongs to the previous transfer."""

    def __init__(self, spi: SpiDevice):
        self._spi = spi
        self._sequence = 0
        self._pending: int | None = None

    def poll(self) -> Attitude | None:
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF
        previous, self._pending = self._pending, None
        reply = bytes(self._spi.xfer2(list(read_request(self._sequence))))
        self._pending = self._sequence
        return None if previous is None else decode_attitude(reply, previous)


def next_poll_ns(previous_deadline: int, completed: int) -> int:
    deadline = previous_deadline + PERIOD_NS
    # Skip late slots instead of making back-to-back transfers.
    delay = completed + MIN_CS_HIGH_NS - deadline
    if delay > 0:
        deadline += ((delay + PERIOD_NS - 1) // PERIOD_NS) * PERIOD_NS
    return deadline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/spidev0.0")
    parser.add_argument("--count", type=int, help="stop after this many transfers (including priming)")
    args = parser.parse_args()
    if args.count is not None and args.count < 2:
        parser.error("--count must be at least 2")
    device = re.fullmatch(r"/dev/spidev(\d+)\.(\d+)", args.device)
    if device is None:
        parser.error("--device must look like /dev/spidev0.0")
    try:
        import spidev
    except ImportError:
        parser.exit(2, "On Orin, install python3-spidev before running this reader.\n")

    spi = spidev.SpiDev()
    try:
        bus, chip_select = map(int, device.groups())
        spi.open(bus, chip_select)
        spi.mode = 0
        spi.max_speed_hz = 1_000_000
        spi.bits_per_word = 8
        spi.lsbfirst = False
        reader = AttitudeReader(spi)
        time.sleep(0.150)
        deadline = time.monotonic_ns()
        report_at = deadline + 1_000_000_000
        polls = received = errors = 0
        latest = None

        def report() -> None:
            print(f"polls={polls} replies={received} errors={errors} latest={latest}", flush=True)

        try:
            while args.count is None or polls < args.count:
                wait_ns = deadline - time.monotonic_ns()
                if wait_ns > 0:
                    time.sleep(wait_ns / 1e9)
                polls += 1
                try:
                    latest = reader.poll()
                    if latest is not None:
                        received += 1
                except ProtocolError:
                    errors += 1
                    latest = None
                now = time.monotonic_ns()
                if now >= report_at or polls == args.count:
                    report()
                    report_at = now + 1_000_000_000
                deadline = next_poll_ns(deadline, time.monotonic_ns())
        except KeyboardInterrupt:
            report()
        return 0 if received else 1
    except (OSError, ValueError) as error:
        parser.exit(2, f"Cannot use {args.device}: {error}\n")
    finally:
        spi.close()


if __name__ == "__main__":
    raise SystemExit(main())
