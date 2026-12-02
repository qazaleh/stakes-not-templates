# Reproducibility manifest: ASIM × lm-eval 0.4.13

## Pinned identities

| Item | Value |
|---|---|
| Config hash (`EVALUATION_CONFIG.json`) | `b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf` |
| Code hash (runner files, see `asim_bench/runner.py` CODE_FILES) | `af8c30342738…` (full value in `verification_results.json`) |
| lm-eval | 0.4.13, installed in `versions/LM_Harness_Baseline_Validation/.venv` (used read-only); task files copied verbatim to `frozen/task_defs/`, and core harness files hashed in the config |
| Python / torch / CUDA | 3.12.3 / 2.9.1 / 12.8; transformers 4.57.6, datasets 5.0.1, accelerate 1.16.0, tokenizers 0.22.2 |
| GPU | NVIDIA GeForce RTX 2080 Ti (11,264 MiB), driver 595.99.02; total device use capped at 10.5 × 10⁹ bytes |
| Qwen/Qwen2.5-3B-Instruct | revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` (local snapshot; config/tokenizer/generation_config hashes in the config) |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | revision `31b70e2e869a7173562077fd711b654946d38674` |
| cais/mmlu | `c30699e8356da336a370243923dbaf21066bb9fe` (also `main` on 2026-11-27); 52 subject configs, test + dev splits |
| SaylorTwift/bbh | `b5306be6f827cfafbb545ff5a51f96916029b0fd` (24 configs) |
| google/IFEval | `966cd89545d6b6acfd7638bc708b98261ca58e84` |
| Dataset cache files | SHA-256 of every cached Arrow file: `work/dataset_cache_sha256.json` |
| Items | `frozen/MMLU_200.jsonl` `0f8e2d19…`, `frozen/BBH_50.jsonl` `fd28bc3b…`, `frozen/IFEVAL_50.jsonl` `16a31e51…` |
| Conditions | `frozen/CONDITIONS.jsonl` `a917ef4c…` (V5.1 build v5.1.1; byte-identical to the verified MMLU200_Generative_Eval copy) |
| Few-shot examples | `frozen/FEWSHOT_EXAMPLES.json` (hash `896f1d97…` in the config) |

## Item provenance

- **MMLU-200**: the questions of `StressPrompt_Performance_200Q` (same qids, order and answer keys as
  `MMLU200_Generative_Eval_V5.1.1/frozen/MMLU_200_MANIFEST.jsonl`). They are mapped to official `mmlu_<subject>` test
  documents via `StressPrompt_MMLU_Pilot_V5.1/question_map.csv`. Identity is proven by question text, choices,
  answer key and question hash.
- **BBH-50**: `BBH_IFEval_Preflight/BBH_SUBSET_50.csv` (task, document index, target), identical to the preflight
  run's items.
- **IFEval-50**: `BBH_IFEval_Preflight/IFEVAL_SUBSET_50.csv`, mapped by `key` (as in the preflight run). The CSV's
  `dataset_row` column is not the dataset row and was not used.
- Every logged sample's document is checked against the frozen item by content hash during the run
  (`asim_bench/items.py: doc_index`).

## Reproduce

```bash
cd versions/ASIM_LMEval_Benchmark
source scripts/env.sh                                   # local HF_HOME, IFEval deps (langdetect, immutabledict, punkt_tab)
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$PY scripts/build_frozen.py                             # items, conditions, task-definition snapshot, config hash
$PY scripts/verify.py                                   # 12 CPU checks; writes work/expected_context_sha256.json.gz
$PY scripts/smoke.py run qwen2.5-3b-instruct            # GPU smoke test (scoring, determinism, memory, throughput)
$PY scripts/smoke.py run smollm2-1.7b-instruct
$PY scripts/smoke.py report
scripts/run_all.sh                                      # full benchmark; resumable; then analyze.py + write_results.py
```

The runner refuses to start unless:
- the frozen config is intact;
- verification and the smoke test both passed for the same config hash and code hash.

It also refuses to resume from incompatible checkpoints. Those are files with another config hash, code hash, model,
benchmark, condition or item set, or corrupt files (`tests/test_checkpoint.py`).

## Settings not set by this study (harness or model defaults, recorded)

- **Seeds:** `random_seed=0`, `numpy_random_seed=1234`, `torch_random_seed=1234`, `fewshot_random_seed=1234`. The
  few-shot sampler is `first_n` for both MMLU and BBH, so the seed does not affect few-shot selection.
- **HFLM:** `HFLM(pretrained=<local snapshot>, dtype=float16, batch_size=<frozen>)`; all other arguments are HFLM
  defaults. Attention is the transformers default (sdpa). `chat_template_args` is `{}`.
- **Generation:** under HFLM, generation merges each model's `generation_config.json`. Qwen's IFEval greedy
  decoding therefore uses `repetition_penalty=1.05`; SmolLM2 uses 1.0. This harness default was not altered.
- **IFEval generation counts:** a pass-through wrapper around `HFLM._model_generate` records generated-token counts
  and whether each sequence ended at EOS or at the 1,280-token cap. It changes neither inputs nor outputs.
