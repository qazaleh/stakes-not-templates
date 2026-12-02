#!/usr/bin/env bash
# Persistent, sleep-inhibited launch of the resumable scanner stage (waits for the extraction to finish first).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/env.sh
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
while pgrep -f "run_full_extraction.py" > /dev/null; do sleep 30; done
test -s experiments/full_scanner_v1/feature_manifest.jsonl
exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who=ASIM --why="ASIM full scanner training" --mode=block \
  "$PY" experiments/full_scanner_v1/run_full_scanner.py run --workers "${WORKERS:-14}"
