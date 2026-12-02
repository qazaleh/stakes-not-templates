#!/usr/bin/env bash
# Full benchmark: 6 (benchmark, model) jobs in sequence; stops at the first failure or memory blocker.
# Resumable: rerun the same command after an interruption.
set -u
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for job in "mmlu qwen2.5-3b-instruct" "mmlu smollm2-1.7b-instruct" "bbh qwen2.5-3b-instruct" \
           "bbh smollm2-1.7b-instruct" "ifeval qwen2.5-3b-instruct" "ifeval smollm2-1.7b-instruct"; do
  set -- $job
  echo "$(date '+%F %T') JOB START $1 $2"
  $PY scripts/run.py "$1" "$2" >> "logs/run_$1_$2.stdout" 2>&1
  rc=$?
  echo "$(date '+%F %T') JOB END $1 $2 exit=$rc"
  if [ $rc -ne 0 ]; then echo "STOPPED at $1 $2 (exit $rc); see logs/$1_$2.log"; exit $rc; fi
done
$PY scripts/analyze.py && $PY scripts/write_results.py
echo "$(date '+%F %T') ALL DONE"
