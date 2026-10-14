"""Bounded nonblocking CSV output; storage stalls cannot block motor commands."""
from __future__ import annotations
import csv
import queue
import threading
import time


class AsyncCsvWriter:
    def __init__(self, file, *, capacity=512):
        self.file = file
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped_rows = 0
        self.error = None
        self.stopping = threading.Event()
        self._final_row = None
        self.thread = threading.Thread(target=self._run, name="pochi-csv", daemon=True)
        self.thread.start()

    def writerow(self, row):
        if self.error is not None or self.stopping.is_set():
            self.dropped_rows += 1
            return
        try:
            self.queue.put_nowait(list(row))
        except queue.Full:
            self.dropped_rows += 1

    def _run(self):
        writer = csv.writer(self.file)
        last_flush = time.monotonic()
        try:
            while not self.stopping.is_set() or not self.queue.empty():
                try:
                    row = self.queue.get(timeout=.05)
                except queue.Empty:
                    self.file.flush()
                    continue
                writer.writerow(row)
                if time.monotonic() - last_flush >= .1:
                    self.file.flush()
                    last_flush = time.monotonic()
            if self._final_row is not None:
                writer.writerow(self._final_row)
            self.file.flush()
        except Exception as exc:
            self.error = exc
        finally:
            self.file.close()

    def close(self, *, final_row=None):
        # Called after disarm: the final record bypasses a full tick queue.
        self._final_row = list(final_row) if final_row is not None else None
        self.stopping.set()
        self.thread.join(timeout=5.)
        if self.thread.is_alive():
            self.error = TimeoutError("CSV storage stalled; writer still draining")
