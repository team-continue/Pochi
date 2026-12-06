"""Exchange fixed main1 SPI frames at 100 Hz; the CLI keeps torque off."""

from __future__ import annotations

import argparse
import math
import re
import struct
import time
import zlib
from dataclasses import dataclass

FRAME_BYTES = 192
MOTOR_COUNT = 12
PERIOD_NS = 10_000_000
MIN_CS_HIGH_NS = 5_000_000
DEFAULT_SPEED_HZ = 20_000_000
_HEADER = struct.Struct("<2sBBHHIHBB")
_TARGET = struct.Struct("<hhHHh")
_MOTOR = struct.Struct("<8sBB")
_IMU = struct.Struct("<I4f")
_POWER = struct.Struct("<8s8sIBBBB")
_COUNTERS = struct.Struct("<4H")
_CRC = struct.Struct("<I")
ALL = (1 << MOTOR_COUNT) - 1
VERSION = 4
STATE_DIRECTION = 0x80

# Logical order, matching User/app/joint_layout.hpp. Raw CAN feedback is kept as-is.
ZERO_RAD = (
    2.9789050, 5.4445298, 1.0083539, 3.2805416, 0.9617540, 0.1628750,
    4.7653043, 0.0347014, 6.1671015, 2.9602377, 2.2337207, 3.1243120,
)


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    q: float = 0.0
    dq: float = 0.0
    kp: float = 14.0
    kd: float = 0.05
    tau: float = 0.0


@dataclass(frozen=True)
class MotorState:
    slot: int
    bus: int
    can_id: int
    mode: int
    compact_faults: int
    detailed_fault: bool
    age_ms: int | None
    mechanical_only: bool
    raw: bytes
    q: float | None
    dq: float | None
    torque: float | None
    temperature: float | None


@dataclass(frozen=True)
class Diagnostic:
    kind: int  # 0=none, 1=Type21, 2=Type17, 3=Type17 error, 4=link counters
    slot: int
    age_ms: int
    raw: bytes

    @property
    def counters(self) -> tuple[int, int, int, int] | None:
        return _COUNTERS.unpack(self.raw) if self.kind == 4 else None


@dataclass(frozen=True)
class PowerState:
    can_id: int  # Configured node address, not the arbitration ID.
    status_can_id: int
    status_data: bytes
    branch_data: bytes
    status_age_ms: int | None
    branch_age_ms: int | None
    bus_healthy: bool

    def voltages(self, *, byteorder: str) -> tuple[float, float] | None:
        """Battery and motor bus (V). Set byteorder after checking a capture."""
        if self.status_age_ms is None:
            return None
        return (int.from_bytes(self.status_data[:2], byteorder) * 0.01,
                int.from_bytes(self.status_data[2:4], byteorder) * 0.01)

    def branch_currents(self, *, byteorder: str) -> tuple[float, ...] | None:
        """AL, AR, LL, LR (A); requires confirmed wire byte order."""
        if self.branch_age_ms is None:
            return None
        return tuple(int.from_bytes(self.branch_data[i:i + 2], byteorder) * 0.01
                     for i in range(0, 8, 2))


@dataclass(frozen=True)
class State:
    sequence: int
    timestamp_us: int
    accepted_command: int | None
    flags: int
    enabled: int
    healthy_buses: int
    motors: tuple[MotorState, ...]
    imu_timestamp_us: int
    quaternion: tuple[float, float, float, float]
    imu_valid: bool
    diagnostic: Diagnostic
    power: PowerState


STOPPED = (Target(),) * MOTOR_COUNT


def _scaled(value: float, limit: float, top: int, *, signed: bool) -> int:
    if not math.isfinite(value) or not (-limit if signed else 0.0) <= value <= limit:
        raise ValueError("MIT target outside the representable range")
    return round(value / limit * top)


def encode_command(
    sequence: int, targets=STOPPED, enable: int = 0, stop: bool = False, *,
    led1: int = 0, led2: int = 0,
) -> bytes:
    if len(targets) != MOTOR_COUNT or enable & ~ALL:
        raise ValueError("expected 12 targets and a 12-bit enable mask")
    frame = bytearray(FRAME_BYTES)
    _HEADER.pack_into(frame, 0, b"PC", VERSION, int(stop), sequence, enable, 0, 0, 0, 0)
    for i, t in enumerate(targets):
        limit = math.pi if i % 3 == 0 else 0.75 * math.pi
        _TARGET.pack_into(frame, _HEADER.size + i * _TARGET.size,
                          _scaled(t.q, limit, 32767, signed=True),
                          _scaled(t.dq, 44, 32767, signed=True),
                          _scaled(t.kp, 500, 65535, signed=False),
                          _scaled(t.kd, 5, 65535, signed=False),
                          _scaled(t.tau, 17, 32767, signed=True))
    led_offset = _HEADER.size + MOTOR_COUNT * _TARGET.size
    frame[led_offset:led_offset + 2] = bytes((led1, led2))
    _CRC.pack_into(frame, FRAME_BYTES - 4, zlib.crc32(frame[:-4]))
    return bytes(frame)


def _decode_motor(frame: bytes, slot: int) -> MotorState:
    raw, status, flags = _MOTOR.unpack_from(frame, _HEADER.size + slot * _MOTOR.size)
    age = flags & 0x3F
    age_ms = None if age == 63 else 2 * age
    mechanical = bool(flags & 0x40)
    q = dq = torque = temperature = None
    if age_ms is not None:
        if mechanical:
            raw_q = struct.unpack_from("<f", raw)[0]
        else:
            p, v, t, c = struct.unpack(">4H", raw)
            raw_q = (2 * p / 65535 - 1) * (4 * math.pi)
            dq = (2 * v / 65535 - 1) * 44
            torque = (2 * t / 65535 - 1) * 17
            temperature = c * 0.1
        if not math.isfinite(raw_q):
            raise ProtocolError("invalid motor position")
        q = math.remainder(raw_q - ZERO_RAD[slot], 2 * math.pi)
    return MotorState(slot, 1 if slot < 6 else 2, slot + 1, status >> 6, status & 63,
                      bool(flags & 0x80), age_ms, mechanical, raw, q, dq, torque, temperature)


def decode_state(frame: bytes) -> State:
    if len(frame) != FRAME_BYTES or zlib.crc32(frame[:-4]) != _CRC.unpack(frame[-4:])[0]:
        raise ProtocolError("invalid state length or CRC")
    magic, version, flags, seq, ack, timestamp, masks, selector, diag_age = _HEADER.unpack_from(frame)
    if (magic, version) != (b"PC", VERSION) or not (flags & STATE_DIRECTION):
        raise ProtocolError("unexpected SPI state version/direction")
    motors = tuple(_decode_motor(frame, i) for i in range(MOTOR_COUNT))
    imu_at = _HEADER.size + MOTOR_COUNT * _MOTOR.size
    imu_timestamp, w, x, y, z = _IMU.unpack_from(frame, imu_at)
    diag_at = imu_at + _IMU.size
    diagnostic = Diagnostic(selector >> 4, selector & 15, diag_age * 10, frame[diag_at:diag_at + 8])
    status, branches, status_id, status_age, branch_age, power_flags, p_id = (
        _POWER.unpack_from(frame, diag_at + 8)
    )
    power = PowerState(p_id, status_id, status, branches,
                       status_age * 10 if power_flags & 1 and status_age != 255 else None,
                       branch_age * 10 if power_flags & 2 and branch_age != 255 else None,
                       bool(power_flags & 4))
    return State(seq, timestamp, ack if flags & 1 else None, flags & ~STATE_DIRECTION,
                 masks & ALL, (masks >> 12) & 7, motors, imu_timestamp,
                 (w, x, y, z), bool(flags & 16), diagnostic, power)


class CyclicSpi:
    """One full-duplex transaction; RX is the state prepared before this command."""

    def __init__(self, spi):
        self._spi = spi
        self._sequence = 0

    def exchange(
        self, targets=STOPPED, *, enable: int = 0, stop: bool = False,
        led1: int = 0, led2: int = 0,
    ) -> State:
        self._sequence = (self._sequence + 1) & 0xffff
        tx = encode_command(self._sequence, targets, enable, stop, led1=led1, led2=led2)
        return decode_state(bytes(self._spi.xfer2(list(tx))))


def next_deadline(scheduled: int, now: int) -> int:
    deadline = scheduled + PERIOD_NS
    shortfall = now + MIN_CS_HIGH_NS - deadline
    return deadline + max(0, (shortfall + PERIOD_NS - 1) // PERIOD_NS) * PERIOD_NS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/spidev0.0")
    parser.add_argument("--speed-hz", type=int, default=DEFAULT_SPEED_HZ)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--led1", type=int, choices=range(256), default=0, metavar="0..255")
    parser.add_argument("--led2", type=int, choices=range(256), default=0, metavar="0..255")
    parser.add_argument("--power-endian", choices=("little", "big"),
                        help="decode voltages and branch currents after verifying CAN byte order")
    args = parser.parse_args()
    device = re.fullmatch(r"/dev/spidev(\d+)\.(\d+)", args.device)
    if device is None or not (0 < args.speed_hz <= DEFAULT_SPEED_HZ) or args.count < 1:
        parser.error("expected /dev/spidevX.Y, speed between 1 and 20000000, and a positive count")
    try:
        import spidev
    except ImportError:
        parser.exit(2, "On Orin, install python3-spidev before using the reader.\n")
    spi = spidev.SpiDev()
    try:
        spi.open(*map(int, device.groups()))
        spi.mode = 0
        spi.max_speed_hz = args.speed_hz
        spi.bits_per_word = 8
        spi.lsbfirst = False
        link = CyclicSpi(spi)
        time.sleep(0.15)
        deadline = time.monotonic_ns()
        replies = errors = 0
        latest = None
        counters = None
        for attempt in range(1, args.count + 1):
            time.sleep(max(0, deadline - time.monotonic_ns()) / 1e9)
            try:
                latest = link.exchange(led1=args.led1, led2=args.led2)
                if latest.diagnostic.counters is not None:
                    counters = latest.diagnostic.counters
                replies += 1
            except ProtocolError:
                errors += 1
                latest = None
            if attempt % 100 == 0 or attempt == args.count:
                brief = None
                if latest is not None:
                    power = latest.power
                    brief = (
                        f"ack={latest.accepted_command} enable=0x{latest.enabled:03x} "
                        f"encoders={sum(m.q is not None for m in latest.motors)}/{MOTOR_COUNT} "
                        f"buses=0x{latest.healthy_buses:x} counters={counters} "
                        f"power=0x{power.can_id:02x} age_ms={power.status_age_ms}/{power.branch_age_ms}"
                    )
                    if power.status_age_ms is not None:
                        brief += f" status_id=0x{power.status_can_id:08x} status={power.status_data.hex()}"
                    if power.branch_age_ms is not None:
                        brief += f" branches={power.branch_data.hex()}"
                    if args.power_endian:
                        brief += (f" V={power.voltages(byteorder=args.power_endian)}"
                                  f" branch_A={power.branch_currents(byteorder=args.power_endian)}")
                print(f"replies={replies} errors={errors} {brief}", flush=True)
            deadline = next_deadline(deadline, time.monotonic_ns())
        return 0 if replies and not errors else 1
    except KeyboardInterrupt:
        return 130
    except OSError as error:
        parser.exit(2, f"{args.device}: {error}\n")
    finally:
        spi.close()


if __name__ == "__main__":
    raise SystemExit(main())
