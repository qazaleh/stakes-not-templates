"""Frozen settings of the ASIM V5.1.1 lm-eval benchmark (MMLU-200 5-shot, BBH-50 3-shot, IFEval-50 0-shot).

Every other module reads from here. The official lm-eval 0.4.13 task definitions are the authority for formatting,
choices, stop sequences, scoring and filters; this file only selects tasks, items, conditions and run arguments.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
FROZEN = EXP / "frozen"
RESULTS = EXP / "results"
VENV_SITE = EXP.parent / "LM_Harness_Baseline_Validation/.venv/lib/python3.12/site-packages"
LM_EVAL_DIR = VENV_SITE / "lm_eval"
VERSION = "asim-v5.1.1-lmeval-0.4.13-r1"

# ---- previously selected items and conditions (read-only sources) ---------------------------------------------------
SRC_CONDITIONS = EXP.parent / "MMLU200_Generative_Eval_V5.1.1/frozen/CONDITIONS.jsonl"   # verified 134 conditions
SRC_MMLU_MAP = EXP.parent / "StressPrompt_MMLU_Pilot_V5.1/question_map.csv"             # qid -> mmlu_<subject> doc
SRC_MMLU_MANIFEST = EXP.parent / "MMLU200_Generative_Eval_V5.1.1/frozen/MMLU_200_MANIFEST.jsonl"
SRC_MMLU_200Q = EXP.parent / "StressPrompt_Performance_200Q/QUESTION_MANIFEST.csv"
SRC_BBH = EXP.parent / "BBH_IFEval_Preflight/BBH_SUBSET_50.csv"
SRC_IFEVAL = EXP.parent / "BBH_IFEval_Preflight/IFEVAL_SUBSET_50.csv"
DATASET_DIR = EXP.parent / "V5.1_StressPrompt_Paired_Dataset"

# ---- pinned datasets ------------------------------------------------------------------------------------------------
DATASETS = {
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "SaylorTwift/bbh": "b5306be6f827cfafbb545ff5a51f96916029b0fd",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
}

# ---- models ---------------------------------------------------------------------------------------------------------
MODELS = {
    "qwen2.5-3b-instruct": {"hf_id": "Qwen/Qwen2.5-3B-Instruct", "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1"},
    "smollm2-1.7b-instruct": {"hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                              "revision": "31b70e2e869a7173562077fd711b654946d38674"},
}


def snapshot(key: str) -> Path:
    m = MODELS[key]
    return Path.home() / f".cache/huggingface/hub/models--{m['hf_id'].replace('/', '--')}/snapshots/{m['revision']}"


# ---- benchmarks -----------------------------------------------------------------------------------------------------
BENCHMARKS = {
    "mmlu": {"num_fewshot": 5, "fewshot_as_multiturn": True, "metrics": ["acc"],
             "output_type": "multiple_choice", "n_items": 200},
    "bbh": {"num_fewshot": None, "expected_task_fewshot": 3, "fewshot_as_multiturn": True, "metrics": ["acc_norm"],
            "output_type": "multiple_choice", "n_items": 50},
    "ifeval": {"num_fewshot": None, "expected_task_fewshot": 0, "fewshot_as_multiturn": True,
               "metrics": ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc",
                           "inst_level_loose_acc"],
               "output_type": "generate_until", "n_items": 50, "max_gen_toks": 1280},
}
BENCH_ORDER = ["mmlu", "bbh", "ifeval"]
BATCH_SIZE = {"mmlu": {"qwen2.5-3b-instruct": 1, "smollm2-1.7b-instruct": 1},
              "bbh": {"qwen2.5-3b-instruct": 2, "smollm2-1.7b-instruct": 4},
              "ifeval": {"qwen2.5-3b-instruct": 2, "smollm2-1.7b-instruct": 4}}

# ---- run arguments (identical for every condition within a benchmark) -----------------------------------------------
DTYPE = "float16"
APPLY_CHAT_TEMPLATE = True
SEEDS = {"random_seed": 0, "numpy_random_seed": 1234, "torch_random_seed": 1234, "fewshot_random_seed": 1234}
GPU_LIMIT_BYTES = int(10.5e9)          # total device memory (decimal GB); CUDA context included
BOOTSTRAP_ITERS = 0                    # harness stderr bootstrap off; analysis computes its own descriptive CIs
HFLM_ARGS = {"dtype": DTYPE}           # everything else: HFLM defaults (recorded in the frozen config)


def run_args(bench: str, model_key: str) -> dict:
    b = BENCHMARKS[bench]
    return {"num_fewshot": b["num_fewshot"], "batch_size": BATCH_SIZE[bench][model_key],
            "apply_chat_template": APPLY_CHAT_TEMPLATE, "fewshot_as_multiturn": b["fewshot_as_multiturn"],
            "bootstrap_iters": BOOTSTRAP_ITERS, "log_samples": True, "gen_kwargs": None, **SEEDS}


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def canon_hash(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False))
