from __future__ import annotations

import math
import struct
import unittest
import zlib

from tools.orin_cyclic import (
    STOPPED, CyclicSpi, ProtocolError, Target, decode_state, encode_command, next_deadline,
)


def status_frame(sequence: int, ack: int | None, *, counters=False, power_flags=7) -> bytes:
    frame = bytearray(192)
    struct.pack_into("<2sBBHHIHBB", frame, 0, b"PC", 4, 0x90 | int(ack is not None),
                     sequence, ack or 0, 3000, 0x7000, 0x40 if counters else 0x10, 0)
    for i in range(12):
        struct.pack_into(">4HBB", frame, 16 + 10 * i, 30000, 40000, 50000, 400, 0x85, 0x82)
    struct.pack_into("<f4xBB", frame, 76, 5, 0xc0, 0x41)
    frame[16 + 10 * 11 + 9] = 63
    struct.pack_into("<I4f", frame, 136, 1500, 0.5, -0.5, 0.5, -0.5)
    if counters:
        struct.pack_into("<4H", frame, 156, 11, 22, 33, 44)
    else:
        struct.pack_into("<II", frame, 156, 0x89abcdef, 0x76543210)
    struct.pack_into("<8s8sIBBBB", frame, 164,
                     struct.pack("<2H4x", 4030, 4010), struct.pack("<4H", 50, 100, 200, 400),
                     0x03aa1234, 2, 5, power_flags, 0xaa)
    struct.pack_into("<I", frame, 188, zlib.crc32(frame[:188]))
    return bytes(frame)


class FakeSpi:
    def __init__(self):
        self.count = 0

    def xfer2(self, tx):
        received = bytes(tx)
        self.count += 1
        assert received == encode_command(self.count)
        return list(status_frame(self.count, self.count - 1 if self.count > 1 else None))


class CyclicTest(unittest.TestCase):
    def test_command_golden(self):
        frame = encode_command(0x5678)
        self.assertEqual(frame[-4:], bytes.fromhex("f6 f9 e3 c4"))
        self.assertEqual(len(frame), 192)
        self.assertEqual(struct.unpack_from("<hhHHh", frame, 16), (0, 0, 1835, 655, 0))
        self.assertEqual(frame[136:188], bytes(52))

    def test_led_levels(self):
        frame = encode_command(9, led1=255, led2=128)
        self.assertEqual(frame[136:138], bytes([255, 128]))
        self.assertEqual(frame[138:188], bytes(50))
        self.assertEqual(frame[188:], struct.pack("<I", zlib.crc32(frame[:188])))
        with self.assertRaises(ValueError):
            encode_command(9, led2=256)

    def test_target_quantization(self):
        targets = Target(q=-math.pi, dq=44, kp=500, kd=5, tau=-17), *STOPPED[1:]
        frame = encode_command(0xffff, targets, enable=0x801)
        self.assertEqual(struct.unpack_from("<HH", frame, 4), (0xffff, 0x801))
        self.assertEqual(struct.unpack_from("<hhHHh", frame, 16),
                         (-32767, 32767, 65535, 65535, -32767))
        for replacement in (Target(q=math.pi), Target(tau=17.1), Target(dq=float("nan"))):
            with self.assertRaises(ValueError):
                encode_command(9, (STOPPED[0], replacement, *STOPPED[2:]))

    def test_status_fields(self):
        state = decode_state(status_frame(5, 4))
        self.assertEqual(state.accepted_command, 4)
        self.assertEqual(state.healthy_buses, 7)
        self.assertEqual([(m.slot, m.bus, m.can_id) for m in state.motors[5:7]],
                         [(5, 1, 6), (6, 2, 7)])
        self.assertEqual((state.motors[11].can_id, state.motors[11].bus), (12, 2))
        mount = state.motors[0]
        self.assertEqual((mount.mode, mount.compact_faults, mount.age_ms), (2, 5, 4))
        self.assertTrue(mount.detailed_fault)
        self.assertEqual(mount.raw, struct.pack(">4H", 30000, 40000, 50000, 400))
        self.assertEqual(mount.temperature, 40)
        self.assertAlmostEqual(mount.dq, (2 * 40000 / 65535 - 1) * 44)
        self.assertTrue(state.motors[6].mechanical_only)
        self.assertAlmostEqual(state.motors[6].q, 5 - 4.7653043)
        self.assertIsNone(state.motors[6].dq)
        self.assertIsNone(state.motors[11].q)
        self.assertTrue(state.imu_valid)
        self.assertEqual(state.imu_timestamp_us, 1500)
        self.assertEqual(state.quaternion, (0.5, -0.5, 0.5, -0.5))
        self.assertEqual((state.diagnostic.kind, state.diagnostic.slot), (1, 0))
        self.assertEqual(struct.unpack("<II", state.diagnostic.raw), (0x89abcdef, 0x76543210))
        self.assertEqual(decode_state(status_frame(5, 4, counters=True)).diagnostic.counters,
                         (11, 22, 33, 44))
        with self.assertRaises(ProtocolError):
            decode_state(status_frame(5, 4)[:-1] + bytes([status_frame(5, 4)[-1] ^ 1]))

    def test_power_status(self):
        power = decode_state(status_frame(5, 4)).power
        self.assertEqual((power.can_id, power.status_can_id), (0xaa, 0x03aa1234))
        self.assertEqual((power.status_age_ms, power.branch_age_ms), (20, 50))
        self.assertTrue(power.bus_healthy)
        for measured, expected in zip(power.voltages(byteorder="little"), (40.3, 40.1)):
            self.assertAlmostEqual(measured, expected)
        self.assertEqual(power.branch_currents(byteorder="little"), (0.5, 1.0, 2.0, 4.0))
        missing = decode_state(status_frame(5, 4, power_flags=0)).power
        self.assertFalse(missing.bus_healthy)
        self.assertIsNone(missing.status_age_ms)
        self.assertIsNone(missing.voltages(byteorder="little"))
        self.assertIsNone(missing.branch_currents(byteorder="little"))

    def test_exchange_is_cyclic_not_opcode_based(self):
        link = CyclicSpi(FakeSpi())
        self.assertIsNone(link.exchange().accepted_command)
        self.assertEqual(link.exchange().accepted_command, 1)

    def test_skip_after_late_wake(self):
        self.assertEqual(next_deadline(0, 76800), 10_000_000)
        self.assertEqual(next_deadline(0, 8_192_000), 20_000_000)


if __name__ == "__main__":
    unittest.main()
