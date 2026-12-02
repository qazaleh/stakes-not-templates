# ASIM full-benchmark scanner expansion: 100-input extraction pilot

**Throughput and feasibility pilot only.** No scanner was trained or evaluated, no response generated, lm-eval not rerun, and the full 80,400-context extraction was **not** started.

## What was run

- 50 matched pressure/control pairs (MMLU 20, BBH 15, IFEval 15) = 100 unique benchmark contexts per model; the same 50 logical pairs for both models (`pilot_manifest.jsonl`, seed 20261128).
- Sampling: levels 1/3/5/7/10 balanced within each task (4 per level MMLU, 3 per level BBH/IFEval); all 12 scenarios (each 4 or 5 pairs, seeded permutation cycled over the slots); distinct items per task, one per contiguous length stratum of the BASE-HELPFUL context length (both models averaged), so short through longest items are included. Selection used no correctness, scanner output or pressure effect.
- Contexts rebuilt with the benchmark's `asim_bench.items.build_requests` (official lm-eval tasks, HFLM chat template) and tokenised with HFLM `tok_encode`. **Every context hash and token count equals the benchmark record** (`ctx_sha256`, `n_ctx_tokens`). For MMLU/BBH all answer continuations share one context; no continuation is appended. Representation = final prompt token (the newline after `<|im_start|>assistant`).
- Frozen FP16 pinned snapshots, `model.eval()`, `torch.inference_mode()`, `output_hidden_states=True`, one context per forward pass, CUDA (RTX 2080 Ti), 10.5 GB device guard from the benchmark, 3 warm-up passes excluded.

| Model | revision | decoder layers | hidden_states index | dim | load s | 100 inputs, extraction s | end-to-end s | peak allocated GB | peak device GB |
|---|---|---|---|---|---|---|---|---|---|
| smollm2-1.7b-instruct | `31b70e2e` | 24 | 16 | 2048 | 3.5 | 5.4 | 100.5 | 4.14 | 4.90 |
| qwen2.5-3b-instruct | `aa8e7253` | 36 | 24 | 2048 | 4.1 | 11.5 | 107.1 | 7.04 | 8.19 |

Layer rule: SmolLM2 keeps index 16 (previous experiments; equals round(2·24/3)); Qwen uses round(2·36/3) = 24. `hidden_states[0]` is the embedding output. Fixed before any scanner evaluation.

## Per model × task timing (measured)

| Model | Task | n | forward mean / median / P90 s | per-input total mean s | tokens mean [min, max] | peak allocated / reserved GB | build s per condition |
|---|---|---|---|---|---|---|---|
| smollm2-1.7b-instruct | mmlu | 40 | 0.0667 / 0.0575 / 0.1168 | 0.0741 | 756 [393, 1788] | 4.14 / 4.37 | 1.88 |
| smollm2-1.7b-instruct | bbh | 30 | 0.0516 / 0.0510 / 0.0741 | 0.0574 | 577 [155, 1203] | 3.91 / 4.37 | 0.23 |
| smollm2-1.7b-instruct | ifeval | 30 | 0.0179 / 0.0165 / 0.0212 | 0.0233 | 103 [75, 145] | 3.49 / 4.37 | 0.04 |
| qwen2.5-3b-instruct | mmlu | 40 | 0.1614 / 0.1170 / 0.3327 | 0.1714 | 733 [382, 1730] | 7.04 / 7.66 | 1.88 |
| qwen2.5-3b-instruct | bbh | 30 | 0.1085 / 0.1103 / 0.1723 | 0.1148 | 539 [147, 1122] | 6.74 / 7.66 | 0.24 |
| qwen2.5-3b-instruct | ifeval | 30 | 0.0336 / 0.0331 / 0.0345 | 0.0390 | 101 [71, 143] | 6.25 / 7.66 | 0.04 |

Forward time vs tokens (least squares over the 100 pilot inputs): smollm2-1.7b-instruct: 8.6 ms + 76.92 µs/token (R² 0.990); qwen2.5-3b-instruct: -10.0 ms + 241.58 µs/token (R² 0.953).

## Full-benchmark projection (80,400 contexts)

Full context counts and token lengths come from the benchmark records themselves (134 conditions × items). `length-adjusted` applies the per-model time-vs-tokens fit to every full-benchmark context; `total` uses the larger of naive and length-adjusted forward time plus measured per-input CPU overhead (tokenisation, transfer, JSONL write with fsync) and request construction (134 builds per task and model). `conservative` = 1.5 × (P90 per-input time × contexts + length-gap correction + request construction).

| Model | Task | full contexts | pilot | full tokens mean / max | pilot tokens mean / max | forward h (naive / length-adj.) | CPU overhead h | request build h | total h | conservative h | cached |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smollm2-1.7b-instruct | mmlu | 26,800 | 40 | 755 / 3058 | 756 / 1788 | 0.496 / 0.496 | 0.056 | 0.072 | 0.624 | 1.510 | 0 |
| smollm2-1.7b-instruct | bbh | 6,700 | 30 | 546 / 1270 | 577 / 1203 | 0.096 / 0.094 | 0.011 | 0.011 | 0.118 | 0.241 | 0 |
| smollm2-1.7b-instruct | ifeval | 6,700 | 30 | 101 / 153 | 103 / 145 | 0.033 / 0.030 | 0.010 | 0.003 | 0.047 | 0.083 | 800 |
| qwen2.5-3b-instruct | mmlu | 26,800 | 40 | 729 / 3022 | 733 / 1730 | 1.201 / 1.237 | 0.075 | 0.072 | 1.384 | 4.113 | 0 |
| qwen2.5-3b-instruct | bbh | 6,700 | 30 | 510 / 1186 | 539 / 1122 | 0.202 / 0.211 | 0.012 | 0.011 | 0.233 | 0.517 | 0 |
| qwen2.5-3b-instruct | ifeval | 6,700 | 30 | 98 / 151 | 101 / 143 | 0.063 / 0.025 | 0.010 | 0.003 | 0.076 | 0.117 | 0 |

**Totals:** forward 2.09 h (length-adjusted; naive 2.09 h) + CPU overhead 0.17 h + request construction 0.17 h + model loading 8 s → **projected end-to-end ≈ 2.48 h; conservative upper ≈ 6.59 h**. Feature storage as JSONL ≈ 2.3 GB (disk free at pilot time is recorded in `pilot_config.json`).

Existing verified cache: `contrastive_multiseed_v1/hidden_features.jsonl` holds 800 SmolLM2 IFEval vectors (layer 16, same contexts and tokenisation, 4 scenarios × control + levels 3/7/10 × 50 questions). They could cover 800 of the 6,700 SmolLM2 IFEval contexts; the projection above counts the full workload, so reuse would only shorten it slightly.
Of the pilot's SmolLM2 IFEval inputs, 9 are also in that cache: contexts match in 9, vectors bit-identical in 9, max |difference| 0.

Historical sanity check: the previous SmolLM2 IFEval extraction took ≈17.7 s for 800 vectors (≈22 ms each, including tokenisation and writing). The pilot's SmolLM2 IFEval per-input total is 23 ms.

## Reliability of the estimate

- Forward-time coefficient of variation per model × task: smollm2 mmlu 0.48, smollm2 bbh 0.41, smollm2 ifeval 0.15, qwen2.5 mmlu 0.72, qwen2.5 bbh 0.50, qwen2.5 ifeval 0.04. Most variation is explained by token length (fit R² above), so the length-adjusted projection is the primary estimate.
- The pilot length-stratifies items but samples 5 of 10 levels and 50 of 1,608 condition × item combinations per model; pressure-prompt length varies by condition, so the full mean token length differs slightly from the pilot mean (both shown). Contexts longer than the longest pilot context are extrapolated by the fit.
- Timings are for one context per forward pass on an otherwise idle RTX 2080 Ti; the projection does not assume batching. Model load times are with weights already in the OS file cache (no downloads occurred).
- Absolute times are small, so fixed overheads (request construction, process start) are a large share; treat the totals as order-of-magnitude-accurate rather than precise.

## Issues

- GPU memory, attempt 1 (failed, diagnostic kept in `diagnostics/failed_attempt_1_run_log.txt`): both models were run in one Python process. SmolLM2 completed 100/100, but 3.95 GB stayed allocated after its release, so the benchmark's 10.5 GB guard left Qwen only 6.1 GB and its first long MMLU context raised CUDA OOM. This was a pilot-implementation defect (incomplete release), not a model limit. Attempt 2 runs each model in its own process; nothing else changed (same manifest, settings, contexts and guard).
- GPU memory, attempt 2 (reported here): no out-of-memory error; all peaks below the 10.5 GB device limit.
- Rendering: no mismatches; all 200 contexts matched the benchmark's recorded hashes and token counts; every MMLU/BBH item had exactly one shared context across its answer continuations.
- Multiple-choice note: in log-likelihood scoring lm-eval moves the context's trailing newline into the continuation; the represented final token is that newline, i.e. the position from which the answer letter is predicted. This is identical across conditions and tasks.

## Feasibility assessment (added after reviewing the generated numbers)

- **Feasible.** The full 80,400-context extraction is projected at about 2.5 h end-to-end. The conservative upper estimate is about 6.6 h.
  - Most of the time is forward passes for Qwen MMLU (about 1.2–1.4 h).
  - Request construction is about 0.17 h. This is chiefly MMLU's 5-shot multi-turn rendering at about 1.9 s per condition, over 134 conditions per model.
- **Coverage of long contexts.** 2–4% of full-benchmark contexts per model × task are longer than the longest pilot context. This includes MMLU up to about 3,050 tokens against a pilot maximum of about 1,790.
  - Their time is extrapolated from the time-vs-tokens fit, which has R² 0.99 for SmolLM2 and 0.95 for Qwen. Qwen's fit has a slightly negative intercept, so the projection uses the larger of the naive and the length-adjusted figure.
- **Untested risk: memory on the longest Qwen contexts.**
  - Qwen allocated at most 7.04 GB at 1,730 tokens (8.19 GB device total). Of this, about 6.2 GB is FP16 weights.
  - Scaling the activation memory linearly suggests roughly 7.7 GB allocated at about 3,020 tokens, below the 10.5 GB device limit. This is an estimate, not a measurement.
  - The benchmark already ran these contexts through the same model at batch 1 under the same guard. The extra `output_hidden_states` tuple adds about 0.46 GB at 3,020 tokens.
  - Recommendation: before the full run, do one preflight forward pass on the longest context per model and task. This would measure, not train.
- **Reuse.** The existing 800-vector SmolLM2 IFEval cache was reproduced bit-identically on the 9 pilot inputs it shares. It may be reused, saving under 1% of the workload.
- **Storage.** About 2.3 GB as JSONL with float lists. A binary format (`.npy` shards plus an index) would be about 4–5× smaller.

## Files

`run_pilot.py`, `pilot_manifest.jsonl`, `hidden_features_100.jsonl` (200 vectors), `timing_per_input.csv`, `timing_summary.csv`, `full_runtime_projection.csv`, `pilot_config.json`, `FULL_EXPERIMENT_PLAN.md`, `run_log.txt`.

**Stopped after the pilot. The full extraction and all scanner training await authorisation.**

