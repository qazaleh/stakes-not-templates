#!/usr/bin/env bash
# Run the full final validation detached and sleep-inhibited; the exit status is written to _work/<stage>_exit_code.
# Usage: experiments/final_scanner_validation/launch_final_validation.sh [stage]   (default: all)
set -u
cd "$(dirname "$0")/../.."
source scripts/env.sh >/dev/null
export PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STAGE="${1:-all}"
W=experiments/final_scanner_validation/_work
mkdir -p "$W"
systemd-inhibit --what=sleep:idle:handle-lid-switch --who=ASIM --why="ASIM final validation" --mode=block \
  "$PY" experiments/final_scanner_validation/run_final_validation.py "$STAGE"
echo $? > "$W/${STAGE}_exit_code"
