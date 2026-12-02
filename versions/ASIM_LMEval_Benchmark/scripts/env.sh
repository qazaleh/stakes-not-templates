# Source before running anything in this experiment. The validated lm-eval 0.4.13 venv is used read-only; every cache
# and the IFEval dependencies (langdetect, immutabledict, NLTK punkt_tab) live inside this directory.
EXP="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export EXP
export HF_HOME="$EXP/.hf_home"
export HF_DATASETS_CACHE="$EXP/.hf_home/datasets"
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$EXP:$EXP/deps/site${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$EXP/deps/nltk_data"
export PY="$EXP/../LM_Harness_Baseline_Validation/.venv/bin/python"
