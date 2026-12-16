#!/bin/sh
# Depth-camera student s18 (simulation only; first hardware trials).
# Depth input: the export's flat-ground image by default; add
# --depth-source realsense for the live D435 (480x270 @ 30 fps, fed at 25 Hz;
# if frames stop for >150 ms the flat-ground image is fed and logged).
# Defaults to --mode dryrun; pass --mode standup-walk --yes to move the robot.
# Gains and the 16 Nm / 5 rad/s target guard are pinned by the loader; the
# first-trial caps (0.2 m/s forward, 0.3 rad/s turn) may only be lowered,
# up to the trained 0.4 m/s / 0.5 rad/s.
# --reverse-heading: the camera is mounted on the robot's REAR for now, so the
# rear is the policy's front (forward = towards the camera). Remove the flag
# once the camera moves to the front mount.
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs/field_depth_s18
exec .venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --policy-profile field-depth-s18 --policy-joint-frame canonical --reverse-heading \
  --checkpoint pochi_rl/exports/student_general_s18_1000/student_policy.pt \
  --kp 40 --kd 1.5 \
  --walk-estimated-torque-limit-nm 16 --walk-target-rate-limit-rad-s 5 \
  --command-max-vx 0.2 --command-max-vy 0.01 --command-max-wz 0.3 \
  --log-file "logs/field_depth_s18/s18_$(date +%Y%m%d_%H%M%S).csv" \
  "$@"
