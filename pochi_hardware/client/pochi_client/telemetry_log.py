"""Bounded, asynchronous capture of every received CRC-checked Teensy state.

No extra robot connection. Queueing never waits for disk; the transmitter never
calls this code. Each .pchi file starts with MAGIC, followed by fixed records:
wall-clock ns (u64 LE), host monotonic receipt ns (u64 LE), 908-byte raw packet.
The raw positions are Teensy coordinates, before host calibration offsets.
"""
from __future__ import annotations
import csv
import json
import queue
import struct
import threading
import time
from pathlib import Path

from .protocol import STATE_PACKET_BYTES, decode_state

MAGIC = b"PCHILOG1"
TIMES = struct.Struct("<QQ")
RECORD_BYTES = TIMES.size + STATE_PACKET_BYTES


class TelemetryRecorder:
    def __init__(self, directory, *, max_file_bytes=32*1024*1024, max_files=16, capacity=4096):
        if capacity < 1 or max_files < 1 or max_file_bytes < len(MAGIC) + RECORD_BYTES:
            raise ValueError("log retention must fit at least one record and file")
        self.directory = Path(directory)
        self.max_file_bytes, self.max_files = max_file_bytes, max_files
        self.queue = queue.Queue(maxsize=capacity)
        self.stopping = threading.Event()
        self.enqueued = self.written = self.dropped = 0
        self.error = None
        self.path = None
        self.thread = threading.Thread(target=self._run, name="pochi-telemetry-log", daemon=True)
        self.thread.start()

    def record(self, packet, *, received_ns):
        if len(packet) != STATE_PACKET_BYTES:
            self.dropped += 1
            return
        if self.error is not None or self.stopping.is_set():
            self.dropped += 1
            return
        try:
            self.queue.put_nowait((time.time_ns(), received_ns, bytes(packet)))
            self.enqueued += 1
        except queue.Full:
            self.dropped += 1

    def status(self):
        return dict(path=str(self.path) if self.path else None, writtenPackets=self.written,
                    droppedPackets=self.dropped, queuedPackets=self.queue.qsize(),
                    error=str(self.error) if self.error else None,
                    maxBytes=self.max_file_bytes*self.max_files)

    def _run(self):
        file = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            metadata = dict(format="PCHILOG1", record_bytes=RECORD_BYTES,
                state_packet_bytes=STATE_PACKET_BYTES, timestamps="wall_clock_ns,host_monotonic_received_ns",
                coordinates="raw Teensy coordinates, before host calibration",
                current="filtered motor Iq, not DC bus current or instantaneous phase peak",
                current_poll_interval_us=5000, current_per_motor_nominal_hz=200/12,
                current_max_age_us=120000, missing_current="NaN; never substituted with zero")
            (self.directory / "format.json").write_text(json.dumps(metadata, indent=2)+"\n")
            last_flush = time.monotonic()
            while not self.stopping.is_set() or not self.queue.empty():
                try:
                    wall_ns, received_ns, packet = self.queue.get(timeout=.05)
                except queue.Empty:
                    if file: file.flush()
                    continue
                if file is None or file.tell()+RECORD_BYTES > self.max_file_bytes:
                    if file: file.close()
                    self.path = self.directory / (time.strftime("%Y%m%d_%H%M%S")+f"_{time.time_ns()}.pchi")
                    file = self.path.open("xb")
                    file.write(MAGIC)
                    # Only our own capture files are eligible for retention.
                    captures = sorted(self.directory.glob("*.pchi"))
                    for old in captures[:-self.max_files]:
                        old.unlink()
                file.write(TIMES.pack(wall_ns, received_ns))
                file.write(packet)
                self.written += 1
                if time.monotonic()-last_flush >= .1:
                    file.flush()
                    last_flush = time.monotonic()
        except Exception as exc:
            self.error = exc
        finally:
            if file: file.close()

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=5.)
        if self.thread.is_alive():
            self.error = TimeoutError("telemetry storage stalled; writer still draining")


def read_capture(path):
    with Path(path).open("rb") as file:
        if file.read(len(MAGIC)) != MAGIC:
            raise ValueError("invalid telemetry capture header")
        while True:
            record = file.read(RECORD_BYTES)
            if not record:
                return
            if len(record) != RECORD_BYTES:
                # A process/power loss can leave just the last record partial.
                return
            wall_ns, received_ns = TIMES.unpack_from(record)
            yield wall_ns, received_ns, decode_state(record[TIMES.size:])


def export_csv(paths, output):
    columns = ["wall_clock_ns", "received_ns", "state_sequence", "teensy_timestamp_us",
               "state_flags", "motor_id", "iq_current_a", "position_rad", "velocity_rad_s",
               "torque_nm", "motor_flags", "motor_status", "error_code_hex", "motor_age_us"]
    with Path(output).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for path in paths:
            for wall_ns, received_ns, state in read_capture(path):
                for m in state.motors:
                    writer.writerow([wall_ns, received_ns, state.header.sequence,
                        state.header.timestamp_us, state.header.flags, m.motor_id,
                        m.iq_current_a, m.position_rad, m.velocity_rad_s, m.torque_nm,
                        m.flags, m.status, f"0x{m.error_code:08X}", m.last_rx_age_us])


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Export received Pochi telemetry to per-motor CSV")
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_csv(args.captures, args.output)


if __name__ == "__main__":
    main()
