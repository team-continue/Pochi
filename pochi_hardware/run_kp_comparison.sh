#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python pochi_hardware/src/run_kp_comparison.py "$@"
