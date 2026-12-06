from __future__ import annotations

import binascii
import struct
import unittest

from diagnostics.legacy.orin_read_attitude import (
    Attitude,
    AttitudeReader,
    ProtocolError,
    decode_attitude,
    next_poll_ns,
    read_request,
)


READ = bytes.fromhex("50 43 02 02 78 56 34 12") + bytes(22) + bytes.fromhex("59 78")
POSE = bytes.fromhex(
    "50 43 02 82 78 56 34 12 ef cd ab 89 "
    "00 00 00 3f 00 00 00 bf 00 00 00 3f 00 00 00 bf 01 00 8a b0"
)


def checksum(body: bytes) -> bytes:
    return body + struct.pack("<H", binascii.crc_hqx(body, 0xFFFF))


class PipelineSpi:
    def __init__(self):
        self.pending = bytes(32)
        self.corrupt_next = False

    def xfer2(self, data: list[int]) -> list[int]:
        request = bytes(data)
        magic, version, opcode, sequence = struct.unpack_from("<2sBBI", request)
        assert (magic, version, opcode) == (b"PC", 2, 2)
        assert request == checksum(request[:8] + bytes(22))
        reply, self.pending = self.pending, checksum(
            struct.pack("<2sBBII4fBB", b"PC", 2, 0x82, sequence, sequence * 10000,
                        1.0, 0.0, 0.0, 0.0, 1, 0)
        )
        if self.corrupt_next:
            self.corrupt_next = False
            reply = reply[:-1] + bytes([reply[-1] ^ 1])
        return list(reply)


class OrientationProtocolTest(unittest.TestCase):
    def test_fixed_vectors(self):
        self.assertEqual(read_request(0x12345678), READ)
        pose = decode_attitude(POSE, 0x12345678)
        self.assertEqual(pose, Attitude(0x89ABCDEF, (0.5, -0.5, 0.5, -0.5), True))
        stale = checksum(POSE[:28] + bytes(2))
        self.assertFalse(decode_attitude(stale, 0x12345678).valid)

    def test_bad_packets(self):
        corrupt = POSE[:-1] + bytes([POSE[-1] ^ 1])
        reserved = checksum(POSE[:29] + bytes([1]))
        for packet in (corrupt, POSE[:-1], reserved):
            with self.assertRaises(ProtocolError):
                decode_attitude(packet, 0x12345678)
        with self.assertRaises(ProtocolError):
            decode_attitude(POSE, 0x12345679)

    def test_pipeline_and_crc_recovery(self):
        spi = PipelineSpi()
        reader = AttitudeReader(spi)
        self.assertIsNone(reader.poll())
        self.assertEqual(reader.poll().timestamp_us, 10000)
        spi.corrupt_next = True
        with self.assertRaises(ProtocolError):
            reader.poll()
        self.assertEqual(reader.poll().timestamp_us, 30000)

    def test_schedule_never_catches_up_with_back_to_back_transfers(self):
        self.assertEqual(next_poll_ns(0, 300_000), 10_000_000)
        self.assertEqual(next_poll_ns(0, 9_000_000), 20_000_000)
        self.assertEqual(next_poll_ns(0, 48_000_000), 60_000_000)


if __name__ == "__main__":
    unittest.main()
