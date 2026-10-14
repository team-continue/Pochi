#!/bin/sh
set -eu
cd /home/continue/Pochi
mkdir -p logs/v19_noise_penalties_4000_limited
exec .venv/bin/python pochi_hardware/src/run_walk_hardware.py \
  --policy-profile lp-acrl-v19 --policy-joint-frame canonical \
  --checkpoint pochi_rl/exports/v19_noise_penalties_4000/policy.torchscript.pt \
  --kp 140 --kd 1.5 \
  --walk-estimated-torque-limit-nm 8 --walk-target-rate-limit-rad-s 3 \
  --log-file "logs/v19_noise_penalties_4000_limited/$(date +%Y%m%d_%H%M%S).csv" "$@"
