"""Full benchmark for one (benchmark, model). Resumable; refuses incompatible checkpoints.

  source scripts/env.sh && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 $PY scripts/run.py <mmlu|bbh|ifeval> <model_key>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import config as C  # noqa: E402
from asim_bench import runner as RN  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in C.BENCHMARKS or sys.argv[2] not in C.MODELS:
        raise SystemExit(__doc__)
    RN.run(sys.argv[1], sys.argv[2])
