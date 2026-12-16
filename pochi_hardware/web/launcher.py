"""Start one robot program (e.g. the V19 walk script) from the web UI.

The program runs on a pseudo-terminal because the hardware scripts read single
keypresses from a tty ([q] quit, [d] damping, ...). Browser keypresses are
forwarded to it, and its output is kept as a short scrollback for display.
"""
from __future__ import annotations

import collections
import json
import math
import os
import pty
import re
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().parent / "launcher_config.json"
DEFAULT_COMMAND = (
        "./pochi_hardware/run_v19_walk_stop.sh --mode standup-walk --yes "
        "--joystick-speed-limit 0.9"
)
OUTPUT_LINES = 200
SNAPSHOT_LINES = 80
# q lets the script torque off on its own; signals only follow if it ignores that.
STOP_ESCALATION_S = ((3.0, signal.SIGINT), (3.0, signal.SIGTERM), (2.0, signal.SIGKILL))
# The browser sends every 50 ms. 0.3 s dropped LB on ordinary Wi-Fi hiccups;
# keep this equal to TIMEOUT_S in pochi_hardware/src/web_joystick.py.
JOYSTICK_TIMEOUT_S = 0.6
JOYSTICK_TIMEOUT_MESSAGE = (
        "操縦権が外れたため LB を OFF にしました（通信の途切れなど）。LB を押し直してください。")

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][0-9A-Za-z]")


class ProcessLauncher:
    def __init__(self, config_path: Path = CONFIG_PATH, cwd: Path = REPO_ROOT) -> None:
        self._config_path = config_path
        self._cwd = cwd
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._master_fd: int | None = None
        self._joystick_fd: int | None = None
        self._joystick_owner: object | None = None
        self._joystick_received_at = 0.0
        self._joystick_enabled = False
        self._output: collections.deque[str] = collections.deque(maxlen=OUTPUT_LINES)
        self._partial = ""
        self._started_at: float | None = None
        self._exit_code: int | None = None
        self._running_command = ""
        self._stopping = False
        self.command = self._load_command()

    def _load_command(self) -> str:
        try:
            command = json.loads(self._config_path.read_text())["command"]
            if isinstance(command, str) and command.strip():
                return command
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return DEFAULT_COMMAND

    def set_command(self, command: object) -> None:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("launcher command must be a non-empty string")
        shlex.split(command)  # reject unbalanced quotes before saving
        with self._lock:
            self.command = command.strip()
            self._config_path.write_text(json.dumps({"command": self.command}, indent=2) + "\n")

    @property
    def running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def start(self, command: object = None) -> None:
        if command is not None:
            self.set_command(command)
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                raise ValueError("a program is already running; stop it first")
            if self._joystick_fd is not None:
                os.close(self._joystick_fd)
                self._joystick_fd = None
            argv = shlex.split(self.command)
            master, slave = pty.openpty()
            joystick_read, joystick_write = os.pipe2(os.O_NONBLOCK)
            try:
                process = subprocess.Popen(
                    argv, cwd=self._cwd, stdin=slave, stdout=slave, stderr=slave,
                    start_new_session=True, close_fds=True, pass_fds=(joystick_read,),
                    env={**os.environ, "PYTHONUNBUFFERED": "1", "TERM": "dumb",
                         "POCHI_WEB_JOYSTICK_FD": str(joystick_read)},
                )
            except OSError as exc:
                os.close(master)
                os.close(joystick_write)
                raise ValueError(f"cannot start {argv[0]!r}: {exc}") from exc
            finally:
                os.close(slave)
                os.close(joystick_read)
            self._process = process
            self._master_fd = master
            self._joystick_fd = joystick_write
            self._joystick_owner = None
            self._joystick_enabled = False
            self._output.clear()
            self._partial = ""
            self._started_at = time.time()
            self._exit_code = None
            self._running_command = self.command
            self._stopping = False
            self._output.append(f"$ {self.command}")
        threading.Thread(target=self._pump, args=(process, master), daemon=True).start()

    def _pump(self, process: subprocess.Popen[bytes], master: int) -> None:
        while True:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # EIO once the child closes the pty
                break
            if not chunk:
                break
            self._append(chunk.decode("utf-8", "replace"))
        exit_code = process.wait()
        with self._lock:
            if self._process is not process:
                os.close(master)
                return
            if self._partial:
                self._output.append(self._partial)
                self._partial = ""
            self._output.append(f"[exited with code {exit_code}]")
            self._exit_code = exit_code
            if self._joystick_fd is not None:
                os.close(self._joystick_fd)
                self._joystick_fd = None
            self._joystick_owner = None
            self._joystick_enabled = False
            if self._master_fd == master:
                self._master_fd = None
        os.close(master)

    def _append(self, text: str) -> None:
        text = _ANSI.sub("", text).replace("\r\n", "\n")
        with self._lock:
            for piece in re.split(r"(\n|\r)", text):
                if piece == "\n":
                    self._output.append(self._partial)
                    self._partial = ""
                elif piece == "\r":
                    self._partial = ""  # status lines redraw in place
                else:
                    self._partial += piece

    def _write_joystick(self, *, claimed: bool, enabled: bool = False, axes=(0, 0, 0), speed=0.2):
        if self._joystick_fd is None:
            raise ValueError("no program is running")
        frame = json.dumps(dict(at=time.monotonic(), claimed=claimed, enabled=enabled,
                                axes=axes, speed=speed)).encode() + b"\n"
        try:
            os.write(self._joystick_fd, frame)  # < PIPE_BUF, atomic and non-blocking
        except OSError as exc:
            self._joystick_enabled = False
            raise ValueError("joystick input is unavailable; restart the program") from exc

    def joystick(self, owner: object, message: dict):
        enabled, axes, speed = message.get("enabled"), message.get("axes"), message.get("speed")
        valid_number = lambda v: type(v) in (int, float) and math.isfinite(v)
        if (type(enabled) is not bool or not isinstance(axes, list) or len(axes) != 3 or
            not all(valid_number(v) and abs(v) <= 1 for v in axes) or
            not valid_number(speed) or not 0.1 <= speed <= 1):
            self.release_joystick(owner)
            raise ValueError("invalid joystick input")
        with self._lock:
            if self._stopping or self._process is None or self._process.poll() is not None:
                raise ValueError("no program is running")
            if self._joystick_owner is not None and self._joystick_owner is not owner:
                raise ValueError("別のブラウザが操縦中です")
            if self._joystick_owner is None and enabled:
                raise ValueError(JOYSTICK_TIMEOUT_MESSAGE)
            self._write_joystick(claimed=True, enabled=enabled, axes=axes, speed=speed)
            self._joystick_owner = owner
            self._joystick_received_at = time.monotonic()
            self._joystick_enabled = enabled

    def release_joystick(self, owner: object):
        with self._lock:
            if self._joystick_owner is not owner:
                return
            try:
                self._write_joystick(claimed=False)
            except ValueError:
                pass  # The child's independent watchdog still stops stale input.
            self._joystick_owner = None
            self._joystick_enabled = False

    def check_joystick_timeout(self):
        with self._lock:
            if self._joystick_owner is None or time.monotonic() - self._joystick_received_at < JOYSTICK_TIMEOUT_S:
                return
            try:
                self._write_joystick(claimed=True)
            except ValueError:
                pass
            self._joystick_owner = None
            self._joystick_enabled = False

    def send_key(self, key: object) -> None:
        if not isinstance(key, str) or not 1 <= len(key) <= 4:
            raise ValueError("launcher key must be a short string")
        with self._lock:
            if self._master_fd is None or self._process is None or self._process.poll() is not None:
                raise ValueError("no program is running")
            try:
                os.write(self._master_fd, key.encode())
            except OSError as exc:
                raise ValueError(f"cannot send key: {exc}") from exc

    def stop(self) -> None:
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None or self._stopping:
                return
            self._stopping = True
            if self._joystick_owner is not None:
                try:
                    self._write_joystick(claimed=True)
                except ValueError:
                    pass
                self._joystick_owner = None
                self._joystick_enabled = False
            if self._master_fd is not None:
                try:
                    os.write(self._master_fd, b"q")
                except OSError:
                    pass
        threading.Thread(target=self._escalate, args=(process,), daemon=True).start()

    def _escalate(self, process: subprocess.Popen[bytes]) -> None:
        for wait_s, sig in STOP_ESCALATION_S:
            try:
                process.wait(timeout=wait_s)
                return
            except subprocess.TimeoutExpired:
                pass
            with self._lock:
                self._output.append(f"[still running; sending {sig.name}]")
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                return

    def shutdown(self, timeout_s: float = 8.0) -> None:
        with self._lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        self.stop()
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            running = self._process is not None and self._process.poll() is None
            lines = list(self._output)
            if running and self._partial:
                lines.append(self._partial)
            return {
                "joystickClaimed": self._joystick_owner is not None,
                "joystickEnabled": self._joystick_enabled,
                "command": self.command,
                "runningCommand": self._running_command if running else "",
                "running": running,
                "stopping": running and self._stopping,
                "pid": self._process.pid if running and self._process else None,
                "startedAt": self._started_at,
                "exitCode": self._exit_code,
                "output": lines[-SNAPSHOT_LINES:],
            }
