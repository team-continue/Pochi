"""Bounded, asynchronous capture of every CRC-checked state frame from the STM.

No extra robot connection: the client hands over the frames the SPI link has
already received, and queueing never waits for disk. Each .pchi file starts
with MAGIC, followed by fixed records: wall-clock ns (u64 LE), host monotonic
receipt ns (u64 LE), one raw cyclic SPI v5 state frame. Decoding a capture
applies no host calibration offsets unless they are passed in.
"""
from __future__ import annotations
import csv
import json
import queue
import struct
import threading
import time
from pathlib import Path

FRAME_BYTES = 808  # cycle::kFrameBytes; checked against the C++ module when reading.
MAGIC = b"PCHILOG2"
TIMES = struct.Struct("<QQ")
RECORD_BYTES = TIMES.size + FRAME_BYTES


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

    def record(self, frame, *, received_ns, wall_ns=None):
        if len(frame) != FRAME_BYTES or self.error is not None or self.stopping.is_set():
            self.dropped += 1
            return
        try:
            self.queue.put_nowait((time.time_ns() if wall_ns is None else wall_ns,
                                   received_ns, bytes(frame)))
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
            metadata = dict(format=MAGIC.decode(), record_bytes=RECORD_BYTES,
                state_frame_bytes=FRAME_BYTES, state_frame="main_1 cyclic SPI v5 (cyclic_protocol.hpp)",
                timestamps="wall_clock_ns,host_monotonic_received_ns",
                coordinates="raw motor feedback; host calibration offsets are not applied",
                current="motor Iq from slow Type 17 reads, about every 0.6 s per motor",
                missing="NaN; never substituted with zero")
            (self.directory / "format.json").write_text(json.dumps(metadata, indent=2)+"\n")
            last_flush = time.monotonic()
            while not self.stopping.is_set() or not self.queue.empty():
                try:
                    wall_ns, received_ns, frame = self.queue.get(timeout=.05)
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
                file.write(frame)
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


def read_capture(path, *, offsets=(0.,)*12):
    """Yield (wall_ns, received_ns, RobotState) for every valid record."""
    from . import _main1_link
    from .state import from_wire
    if _main1_link.FRAME_BYTES != FRAME_BYTES:
        raise ValueError("telemetry frame size differs from the link module")
    with Path(path).open("rb") as file:
        if file.read(len(MAGIC)) != MAGIC:
            raise ValueError("invalid telemetry capture header (older captures need the older tools)")
        while True:
            record = file.read(RECORD_BYTES)
            # A process/power loss can leave just the last record partial.
            if len(record) != RECORD_BYTES:
                return
            wall_ns, received_ns = TIMES.unpack_from(record)
            wire = _main1_link.decode_state(record[TIMES.size:], list(offsets))
            if wire is not None:
                yield wall_ns, received_ns, from_wire(wire)


def export_csv(paths, output, *, offsets=(0.,)*12):
    columns = ["wall_clock_ns", "received_ns", "state_sequence", "stm_timestamp_us",
               "enabled_mask", "motor_id", "iq_current_a", "position_rad", "velocity_rad_s",
               "torque_nm", "temperature_c", "bus_voltage_v", "motor_mode", "fault_code_hex",
               "motor_age_ms", "battery_voltage_v", "motor_bus_voltage_v", "total_current_a"]
    with Path(output).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for path in paths:
            for wall_ns, received_ns, state in read_capture(path, offsets=offsets):
                power = state.power
                for m in state.motors:
                    writer.writerow([wall_ns, received_ns, state.sequence, state.stm_time_us,
                        state.enabled_mask, m.motor_id, m.iq_current_a, m.position_rad,
                        m.velocity_rad_s, m.torque_nm, m.temperature_c, m.bus_voltage_v, m.mode,
                        f"0x{m.fault_code:08X}", m.age_ms, power.battery_voltage_v,
                        power.motor_voltage_v, power.total_current_a])


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Export received Pochi telemetry to per-motor CSV")
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_csv(args.captures, args.output)


if __name__ == "__main__":
    main()
