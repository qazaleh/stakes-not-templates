#!/usr/bin/env bash
# Persistent, sleep-inhibited launch of the resumable full extraction (survives remote-session disconnects).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who=ASIM --why="ASIM full scanner extraction" --mode=block \
  "$PY" experiments/full_scanner_v1/run_full_extraction.py run
