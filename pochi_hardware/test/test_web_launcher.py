from __future__ import annotations

import sys
import time

import pytest

from pochi_hardware.web.launcher import DEFAULT_COMMAND, ProcessLauncher

# Mimics the hardware scripts: cbreak tty, single keypresses, [q] quits.
TTY_PROGRAM = """
import sys, termios, tty
fd = sys.stdin.fileno(); old = termios.tcgetattr(fd); tty.setcbreak(fd)
print("ready", flush=True)
while True:
    key = sys.stdin.read(1)
    print("got", repr(key), flush=True)
    if key == "q":
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        sys.exit(3)
"""


def _wait(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.02)


@pytest.fixture
def launcher(tmp_path):
    (tmp_path / "prog.py").write_text(TTY_PROGRAM)
    instance = ProcessLauncher(config_path=tmp_path / "config.json", cwd=tmp_path)
    yield instance
    instance.shutdown()


def test_default_command_is_v19_standup_walk(launcher):
    assert launcher.command == DEFAULT_COMMAND


def test_keys_reach_tty_program_and_stop_sends_q(launcher):
    launcher.start(f"{sys.executable} prog.py")
    _wait(lambda: "ready" in launcher.snapshot()["output"])
    with pytest.raises(ValueError):
        launcher.start()
    launcher.send_key("x")
    _wait(lambda: "got 'x'" in launcher.snapshot()["output"])
    launcher.stop()
    _wait(lambda: launcher.snapshot()["exitCode"] == 3)
    assert not launcher.snapshot()["running"]


def test_command_persists(launcher, tmp_path):
    launcher.set_command("echo hello")
    assert ProcessLauncher(config_path=tmp_path / "config.json").command == "echo hello"
    with pytest.raises(ValueError):
        launcher.set_command("echo 'unbalanced")
