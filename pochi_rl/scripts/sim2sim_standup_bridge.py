"""Preview the scripted stand-up controller through the real hardware web UI.

Physics-level tracking of ``StandUpController`` is already covered by
``play_standup.py`` (MuJoCo + viser). What that does *not* exercise is the
translation from pochi_rl's simulation joint order (``FL_hip_roll``,
``FL_hip_pitch``, ``FL_knee``, ``FR_...``, ...) into the hardware's CAN-ID
order, and that mapping is exactly what has to be right before this manoeuvre
ever runs on a real motor.

This script runs the controller open-loop (perfect tracking assumed: the only
feedback it uses is a small droop correction, and that closed-loop behaviour
was already checked in sim) and feeds its 12 targets, as joint positions, into
a simulated STM link. The unmodified production web server runs on top of that
link inside this process, so the production web UI renders the manoeuvre and
the CAN-ID mapping and joint signs can be eyeballed leg by leg before touching
hardware.

No SPI device and no robot are touched: the server is given a ``SimLink``, and
that link is built without torque permission, so the torque buttons in that
tab are refused.

Usage (from the repo root):

  uv run python pochi_rl/scripts/sim2sim_standup_bridge.py          # API on 127.0.0.1:8766

  # Point a web UI at it (the real API keeps port 8765):
  cd pochi_hardware/web && NEXT_PUBLIC_POCHI_WS_URL=ws://127.0.0.1:8766/ws npm run dev

Only the *names* are translated here: `MOTOR_SIGN` in
`pochi_rl.robot.pochi_constants` makes the model's joints turn the way the real
motors do, so an angle out of the controller is already the number the
firmware takes for that motor and the values pass through untouched. What this
script still proves is that the naming half lines up -- that a target meant for
the front-left knee reaches CAN ID 0 and not some other joint.

Watch, during "approach": the splayed hip rolls should visibly close in toward
the body, and all four legs should bend the same way.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
# Runs in the hardware venv (repo root): reach into both source trees, the same
# way run_standup_hardware.py does.
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "pochi_hardware" / "client"))
sys.path.insert(0, str(_ROOT / "pochi_rl" / "src"))

import uvicorn  # noqa: E402

from pochi_client import JOINT_BY_NAME, PochiClient  # noqa: E402
from pochi_client.sim_link import SimLink  # noqa: E402
from pochi_hardware.web.server import JOINT_LIMITS_RAD, create_app  # noqa: E402

from pochi_rl.control.standup import (  # noqa: E402
  COLLAPSED_JOINT_POS,
  StandUpConfig,
  StandUpController,
)
from pochi_rl.robot import JOINT_NAMES  # noqa: E402
from pochi_rl.task_spec import POCHI_TASK_SPEC  # noqa: E402

_LEG_TO_HARDWARE = {
  "FL": "front_left",
  "FR": "front_right",
  "RL": "rear_left",
  "RR": "rear_right",
}
_KIND_TO_HARDWARE = {"hip_roll": "hip", "hip_pitch": "thigh", "knee": "calf"}


def _joint_mapping() -> tuple[list[int], list[tuple[float, float]]]:
  """pochi_rl JOINT_NAMES index -> (hardware CAN id, firmware limit)."""
  motor_ids: list[int] = []
  limits: list[tuple[float, float]] = []
  for name in JOINT_NAMES:
    leg, kind = name.split("_", 1)
    hw_name = f"{_LEG_TO_HARDWARE[leg]}_{_KIND_TO_HARDWARE[kind]}"
    motor_ids.append(JOINT_BY_NAME[hw_name].motor_id)
    limits.append(JOINT_LIMITS_RAD[_KIND_TO_HARDWARE[kind]])
  return motor_ids, limits


def parse_args() -> argparse.Namespace:
  cfg = StandUpConfig()
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--host", default="127.0.0.1")
  p.add_argument(
    "--port",
    type=int,
    default=8766,
    help="port of the preview API -- not 8765, which belongs to the real robot",
  )
  p.add_argument(
    "--hold-s", type=float, default=3.0, help="pause once standing before looping"
  )
  p.add_argument("--settle-duration", type=float, default=cfg.settle_duration_s)
  p.add_argument("--approach-duration", type=float, default=cfg.approach_duration_s)
  p.add_argument("--rise-duration", type=float, default=cfg.rise_duration_s)
  return p.parse_args()


def _play(link: SimLink, args: argparse.Namespace, stop: threading.Event) -> None:
  motor_ids, limits = _joint_mapping()
  cfg = StandUpConfig(
    settle_duration_s=args.settle_duration,
    approach_duration_s=args.approach_duration,
    rise_duration_s=args.rise_duration,
  )
  controller = StandUpController(cfg)
  # The manoeuvre starts wherever the robot lands after motors are cut from
  # the crouch and it sinks onto its belly -- COLLAPSED_JOINT_POS, not the
  # crouch pose itself (see mujoco_driver.StandUpSim.reset). Starting from
  # the crouch pose instead makes "settle"/"approach" a no-op, since that
  # pose already equals the approach phase's own target.
  start = np.array([COLLAPSED_JOINT_POS[name] for name in JOINT_NAMES])
  controller.reset(start)
  q = start.copy()

  control_dt = POCHI_TASK_SPEC.control.sim_dt * POCHI_TASK_SPEC.control.decimation
  ticks_per_cycle = int(round((cfg.total_duration_s + args.hold_s) / control_dt))

  print("pochi_rl joint -> hardware CAN id:")
  for name, motor_id in zip(JOINT_NAMES, motor_ids, strict=True):
    leg, kind = name.split("_", 1)
    print(
      f"  {name:14s} -> CAN {motor_id:2d}  "
      f"({_LEG_TO_HARDWARE[leg]}_{_KIND_TO_HARDWARE[kind]})"
    )

  tick = 0
  warned: set[int] = set()
  next_tick = time.monotonic()
  last_status = 0.0
  while not stop.is_set():
    targets = controller.act(q, control_dt)
    q = targets  # perfect tracking: no independent plant, so state == command

    positions = [0.0] * 12
    for i, motor_id in enumerate(motor_ids):
      position = float(targets[i])
      low, high = limits[i]
      if not (low <= position <= high) and motor_id not in warned:
        warned.add(motor_id)
        print(
          f"WARNING: CAN {motor_id} ({JOINT_NAMES[i]}) target "
          f"{math.degrees(position):.1f} deg is outside the firmware limit "
          f"[{math.degrees(low):.1f}, {math.degrees(high):.1f}] deg -- "
          "would be clamped on real hardware",
          file=sys.stderr,
        )
      positions[motor_id] = position
    link.positions = positions  # reported as the encoder angles of the twelve joints

    now = time.monotonic()
    if now - last_status >= 0.5:
      last_status = now
      print(
        f"  t={controller._t:5.2f}s  phase={controller.phase:8s}  "
        f"target_height={controller.target_base_height:.3f} m"
      )

    tick += 1
    if tick >= ticks_per_cycle:
      controller.reset(start)
      q = start.copy()
      tick = 0

    next_tick += control_dt
    sleep_for = next_tick - time.monotonic()
    if sleep_for > 0:
      time.sleep(sleep_for)
    else:
      next_tick = time.monotonic()


def main() -> int:
  args = parse_args()
  # allow_mit=False: this link reports "torque locked", exactly like a firmware
  # built without MAIN1_ALLOW_MIT, so nothing in the UI can arm it.
  link = SimLink(allow_mit=False)
  stop = threading.Event()
  player = threading.Thread(target=_play, args=(link, args, stop), daemon=True)
  player.start()
  print(f"Preview API on http://{args.host}:{args.port} (simulated link, no robot). Ctrl-C to stop.")
  try:
    uvicorn.run(
      create_app(PochiClient(link)), host=args.host, port=args.port,
      ws_per_message_deflate=False, log_level="warning",
    )
  finally:
    stop.set()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
