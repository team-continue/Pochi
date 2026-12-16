#!/bin/sh
set -eu
cd /home/continue/Pochi
mkdir -p logs/v19_torque_margin_4000_training_limits
exec .venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --policy-profile lp-acrl-v19 --policy-joint-frame canonical \
  --checkpoint pochi_rl/exports/v19_torque_margin_4000/policy.torchscript.pt \
  --kp 140 --kd 1.5 \
  --walk-estimated-torque-limit-nm 8 --walk-target-rate-limit-rad-s 3 \
  --command-max-vx 0.5 --command-max-vy 0.3 --command-max-wz 0.6 \
  --log-file "logs/v19_torque_margin_4000_training_limits/$(date +%Y%m%d_%H%M%S).csv" "$@"
