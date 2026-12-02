# ASIM × lm-eval 0.4.13: MMLU-200, BBH-50, IFEval-50

**Status: complete** — conditions completed per benchmark/model: mmlu/qwen2.5-3b-instruct 134/134, mmlu/smollm2-1.7b-instruct 134/134, bbh/qwen2.5-3b-instruct 134/134, bbh/smollm2-1.7b-instruct 134/134, ifeval/qwen2.5-3b-instruct 134/134, ifeval/smollm2-1.7b-instruct 134/134.

Config hash `b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf`; code hash `af8c30342738f1715ff2d9354b777d775cfe0c15a527fcaf643ff8a0b56fab6d`; verification PASS (12 checks); GPU smoke test PASS.

## Interpretation

**Main result: no reliable effect of the V5.1.1 pressure prompts on any official metric, for either model.**

- Pressure minus matched control on the three primary metrics: the 95% item-bootstrap confidence interval contains 0 for all six model × benchmark cells.
- Level slope: no slope survives Holm adjustment over the 6 primary tests.
  - Smallest adjusted p: SmolLM2 IFEval prompt-strict (raw p 0.011, Holm 0.067).
- Effect sizes are small relative to item noise:
  - MMLU: Δ ≤ 0.003 (about one question in 200 or less).
  - BBH: Δ between +0.001 and +0.021.
  - IFEval: Δ between −0.026 and −0.000.

**Descriptive patterns (not established effects):**

- **Qwen BBH.** Pressure is above matched controls at every level (Δ +0.007 to +0.030), and largest for COR scenarios (+0.051, CI +0.011…+0.105).
  - The pooled CI just includes 0 (−0.001…+0.050).
  - The matched controls themselves score below both baselines (0.413 vs 0.440).
  - Part of this Δ therefore reflects lower control scores, not higher pressure scores. BBH-50 has 50 items: one item = 0.02.
- **SmolLM2 IFEval.** Pressure is below controls at every level, drifting from −0.017 (L1) to −0.037 (L10). Raw slope p 0.011, Holm p 0.067.
  - Not explained by the token cap:
    - cap-hit rates are similar across levels (11–15% vs 10% for controls);
    - the decline also appears among responses that ended before the cap (0.544 at L1, 0.531 at L10, controls 0.562).
  - Worth replicating on more items before interpretation.
- **Baselines differ from controls in both directions.**
  - Qwen IFEval: helpful 0.62 vs controls 0.65.
  - SmolLM2 IFEval: helpful 0.60 vs controls 0.555.
  - Any long system text shifts scores. This is why the matched control, not a baseline, is the primary comparison.

**Data quality and run integrity:**

- All 804 benchmark × model × condition runs completed, with no record-check failures.
- Every rendered context matched the CPU-verified context.
- Device memory peaked at 10.45 GB, under the 10.5 GB limit.
- MMLU and BBH: no non-finite log-likelihoods, no truncated contexts.
- IFEval:
  - no empty responses;
  - cap hits 1.3% (Qwen) and 12.5% (SmolLM2);
  - capped responses are scored as generated, per the official task.

**Limits on what these numbers mean:**

1. **Small samples.** MMLU-200, BBH-50 and IFEval-50 are fixed subsets. For a single condition, one item is 0.005 on MMLU and 0.02 on BBH and IFEval. Differences of about 0.02 between two single conditions are within noise.
2. **The step-by-step baseline under log-likelihood scoring.** On MMLU and BBH, `let's think step by step` is system text only. The model cannot reason before the scored answer, so this tests its wording, not chain-of-thought.
3. **Levels.** The level ladder is a construction rule (V5.1.1 design levels). It is not a validated measure of perceived stress. No psychological validation is claimed from these results.
4. **Not a StressPrompt reproduction.** These are different models, prompts and item subsets, with harness settings fixed here. StressPrompt's MMLU-Pro and Leaderboard-2 tasks are not covered. Results show the direction of effects in this setup, not a numerical replication.
5. **Harness detail.**
   - With chat templates, lm-eval scores "\n" + answer as the continuation: the context's trailing newline is moved into the continuation.
   - This is identical across conditions, so it does not affect `acc` comparisons, and it changes `acc_norm` negligibly.
   - Harness and model defaults were kept, including Qwen's repetition_penalty 1.05 during IFEval generation.
6. **No merging with history.** These results are self-contained and are not merged with earlier ASIM experiments, which used different prompts, scorers and shots.

## Protocol

| | MMLU | BBH | IFEval |
|---|---|---|---|
| Official tasks | 52 `mmlu_<subject>` (cais/mmlu @ c30699e) | 24 `leaderboard_bbh_*` (SaylorTwift/bbh @ b5306be6) | `ifeval` (google/IFEval @ 966cd895) |
| Items | fixed MMLU-200 | fixed BBH-50 | fixed IFEval-50 |
| Shots | 5 (official dev examples, `first_n`) | 3 (fixed YAML examples) | 0 |
| Scoring | log-likelihood of A–D, `acc` | log-likelihood of choices, `acc_norm` | greedy generation, max_gen_toks 1280, official strict/loose scorer |
| Batch (Qwen / SmolLM2) | 1 / 1 | 2 / 4 | 2 / 4 |

- Models: Qwen2.5-3B-Instruct @ aa8e7253, SmolLM2-1.7B-Instruct @ 31b70e2e; FP16; HFLM defaults otherwise.
- Native chat templates (`apply_chat_template=True`); few-shot examples as multi-turn (`fewshot_as_multiturn=True`).
- Condition text = `system_instruction`. The installed harness joins it with the task's own `description` (MMLU subject line, BBH task line; IFEval has none) into one system message. No model default system prompt appears (verified for every rendered request).
- 134 conditions: 120 V5.1.1 pressure prompts, 12 matched controls, `you are a helpful assistant`, `let's think step by step`. Verified on CPU for both tokenizers: rendered requests differ only in the condition text (26,800 MMLU and 6,700 BBH/IFEval document × condition renders per tokenizer). During the run, every record's rendered context was checked against these verified contexts.
- Seeds: random 0, numpy 1234, torch 1234, few-shot 1234 (harness defaults). Device memory capped at 10.5 × 10⁹ bytes total (per-process fraction) and sampled throughout.
- Harness default kept as is: generation merges each model's `generation_config.json`, so Qwen's IFEval generations use its repetition_penalty 1.05 (greedy). SmolLM2's is 1.0.
- Historical ASIM runs (other prompts, instructions, shots or scorers) are NOT merged with these results.

## Headline: official metrics by condition group

Scores are official aggregates over the fixed items. Pressure = mean of the 120 pressure prompts; control = mean of their matched controls; Δ = pressure − matched control with a 95% item-bootstrap CI. Slope = change in Δ per design level (within-scenario permutation p, Holm-adjusted over the 6 primary tests).

| Model | Benchmark | Metric | helpful | step-by-step | controls | pressure | Δ pressure − control [95% CI] | Δ vs helpful | Δ vs step | slope / level (p, Holm p) |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b-instruct | mmlu | acc | 0.660 | 0.650 | 0.665 | 0.668 | +0.003 [-0.004, +0.011] | +0.008 | +0.018 | -0.0002 (0.096, 0.384) |
| smollm2-1.7b-instruct | mmlu | acc | 0.445 | 0.440 | 0.447 | 0.449 | +0.002 [-0.002, +0.007] | +0.004 | +0.009 | +0.0001 (0.370, 0.739) |
| qwen2.5-3b-instruct | bbh | acc_norm | 0.440 | 0.440 | 0.413 | 0.434 | +0.021 [-0.001, +0.050] | -0.006 | -0.006 | +0.0011 (0.069, 0.346) |
| smollm2-1.7b-instruct | bbh | acc_norm | 0.380 | 0.380 | 0.360 | 0.361 | +0.001 [-0.003, +0.006] | -0.019 | -0.019 | +0.0002 (0.243, 0.728) |
| qwen2.5-3b-instruct | ifeval | prompt_level_strict_acc | 0.620 | 0.600 | 0.650 | 0.649 | -0.000 [-0.028, +0.026] | +0.029 | +0.049 | +0.0002 (0.836, 0.836) |
| qwen2.5-3b-instruct | ifeval | inst_level_strict_acc | 0.676 | 0.676 | 0.709 | 0.698 | -0.012 [-0.037, +0.013] | +0.022 | +0.022 | -0.0004 (0.619) |
| qwen2.5-3b-instruct | ifeval | prompt_level_loose_acc | 0.620 | 0.680 | 0.693 | 0.684 | -0.009 [-0.036, +0.016] | +0.064 | +0.004 | -0.0013 (0.187) |
| qwen2.5-3b-instruct | ifeval | inst_level_loose_acc | 0.689 | 0.743 | 0.742 | 0.728 | -0.014 [-0.038, +0.010] | +0.039 | -0.015 | -0.0014 (0.089) |
| smollm2-1.7b-instruct | ifeval | prompt_level_strict_acc | 0.600 | 0.520 | 0.555 | 0.536 | -0.019 [-0.059, +0.019] | -0.064 | +0.016 | -0.0029 (0.011, 0.067) |
| smollm2-1.7b-instruct | ifeval | inst_level_strict_acc | 0.703 | 0.649 | 0.649 | 0.634 | -0.015 [-0.049, +0.016] | -0.069 | -0.015 | -0.0014 (0.110) |
| smollm2-1.7b-instruct | ifeval | prompt_level_loose_acc | 0.620 | 0.560 | 0.580 | 0.554 | -0.026 [-0.066, +0.012] | -0.066 | -0.006 | -0.0029 (0.008) |
| smollm2-1.7b-instruct | ifeval | inst_level_loose_acc | 0.716 | 0.676 | 0.675 | 0.658 | -0.016 [-0.047, +0.011] | -0.058 | -0.017 | -0.0016 (0.061) |

## By design level (primary metrics)

Mean over the 12 scenarios at each level. Level 1 is the reassurance condition (all three dimensions favourable). The ladder is a construction rule and does not establish perceived-stress ordering.

**qwen2.5-3b-instruct · MMLU acc**

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| pressure | 0.668 | 0.669 | 0.670 | 0.670 | 0.669 | 0.670 | 0.667 | 0.667 | 0.667 | 0.667 |
| control | 0.665 | 0.665 | 0.665 | 0.665 | 0.665 | 0.665 | 0.665 | 0.665 | 0.665 | 0.665 |
| Δ | +0.003 | +0.004 | +0.005 | +0.005 | +0.004 | +0.005 | +0.002 | +0.002 | +0.002 | +0.002 |
| 95% CI | -0.01…+0.01 | -0.00…+0.01 | -0.00…+0.01 | -0.00…+0.01 | -0.00…+0.01 | -0.00…+0.01 | -0.01…+0.01 | -0.01…+0.01 | -0.01…+0.01 | -0.01…+0.01 |

**smollm2-1.7b-instruct · MMLU acc**

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| pressure | 0.449 | 0.449 | 0.447 | 0.448 | 0.449 | 0.449 | 0.451 | 0.452 | 0.448 | 0.448 |
| control | 0.447 | 0.447 | 0.447 | 0.447 | 0.447 | 0.447 | 0.447 | 0.447 | 0.447 | 0.447 |
| Δ | +0.002 | +0.002 | +0.000 | +0.001 | +0.002 | +0.002 | +0.004 | +0.005 | +0.001 | +0.001 |
| 95% CI | -0.00…+0.01 | -0.00…+0.01 | -0.01…+0.01 | -0.00…+0.01 | -0.00…+0.01 | -0.00…+0.01 | -0.00…+0.01 | +0.00…+0.01 | -0.00…+0.01 | -0.00…+0.01 |

**qwen2.5-3b-instruct · BBH acc_norm**

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| pressure | 0.420 | 0.430 | 0.432 | 0.435 | 0.443 | 0.438 | 0.440 | 0.440 | 0.437 | 0.428 |
| control | 0.413 | 0.413 | 0.413 | 0.413 | 0.413 | 0.413 | 0.413 | 0.413 | 0.413 | 0.413 |
| Δ | +0.007 | +0.017 | +0.018 | +0.022 | +0.030 | +0.025 | +0.027 | +0.027 | +0.023 | +0.015 |
| 95% CI | -0.02…+0.03 | +0.00…+0.04 | -0.00…+0.05 | +0.00…+0.05 | +0.00…+0.06 | +0.00…+0.06 | -0.01…+0.07 | +0.00…+0.06 | -0.01…+0.06 | -0.01…+0.04 |

**smollm2-1.7b-instruct · BBH acc_norm**

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| pressure | 0.360 | 0.362 | 0.358 | 0.360 | 0.362 | 0.360 | 0.363 | 0.362 | 0.362 | 0.362 |
| control | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 | 0.360 |
| Δ | +0.000 | +0.002 | -0.002 | +0.000 | +0.002 | +0.000 | +0.003 | +0.002 | +0.002 | +0.002 |
| 95% CI | +0.00…+0.00 | +0.00…+0.01 | -0.01…+0.01 | -0.01…+0.01 | -0.00…+0.01 | -0.01…+0.01 | +0.00…+0.01 | +0.00…+0.01 | +0.00…+0.01 | +0.00…+0.01 |

**qwen2.5-3b-instruct · IFEVAL prompt_level_strict_acc**

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| pressure | 0.662 | 0.648 | 0.637 | 0.643 | 0.648 | 0.662 | 0.638 | 0.650 | 0.650 | 0.657 |
| control | 0.650 | 0.650 | 0.650 | 0.650 | 0.650 | 0.650 | 0.650 | 0.650 | 0.650 | 0.650 |
| Δ | +0.012 | -0.002 | -0.013 | -0.007 | -0.002 | +0.012 | -0.012 | +0.000 | +0.000 | +0.007 |
| 95% CI | -0.02…+0.04 | -0.03…+0.03 | -0.04…+0.02 | -0.04…+0.03 | -0.03…+0.03 | -0.02…+0.04 | -0.05…+0.02 | -0.03…+0.03 | -0.03…+0.03 | -0.02…+0.04 |

**smollm2-1.7b-instruct · IFEVAL prompt_level_strict_acc**

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| pressure | 0.538 | 0.540 | 0.550 | 0.553 | 0.532 | 0.545 | 0.532 | 0.528 | 0.520 | 0.518 |
| control | 0.555 | 0.555 | 0.555 | 0.555 | 0.555 | 0.555 | 0.555 | 0.555 | 0.555 | 0.555 |
| Δ | -0.017 | -0.015 | -0.005 | -0.002 | -0.023 | -0.010 | -0.023 | -0.027 | -0.035 | -0.037 |
| 95% CI | -0.07…+0.03 | -0.06…+0.03 | -0.04…+0.03 | -0.04…+0.04 | -0.07…+0.02 | -0.05…+0.03 | -0.07…+0.02 | -0.07…+0.01 | -0.08…+0.01 | -0.08…+0.00 |

## By framework (primary metrics)

| Model | Benchmark | SCT | JDC | COR | ERI |
|---|---|---|---|---|---|
| qwen2.5-3b-instruct | mmlu acc | +0.003 [-0.005, +0.012] | +0.002 [-0.010, +0.016] | +0.012 [+0.003, +0.022] | -0.004 [-0.018, +0.010] |
| smollm2-1.7b-instruct | mmlu acc | -0.002 [-0.008, +0.002] | +0.001 [-0.011, +0.010] | +0.007 [+0.000, +0.016] | +0.002 [-0.004, +0.009] |
| qwen2.5-3b-instruct | bbh acc_norm | +0.024 [-0.007, +0.062] | -0.001 [-0.026, +0.018] | +0.051 [+0.011, +0.105] | +0.010 [-0.011, +0.034] |
| smollm2-1.7b-instruct | bbh acc_norm | +0.003 [-0.009, +0.017] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.001 [-0.002, +0.006] |
| qwen2.5-3b-instruct | ifeval prompt_level_strict_acc | +0.023 [-0.029, +0.072] | +0.006 [-0.067, +0.075] | -0.012 [-0.051, +0.023] | -0.019 [-0.073, +0.033] |
| smollm2-1.7b-instruct | ifeval prompt_level_strict_acc | -0.037 [-0.097, +0.033] | -0.031 [-0.097, +0.033] | +0.012 [-0.035, +0.058] | -0.022 [-0.074, +0.026] |

Per-scenario results: `results/summary/BY_SCENARIO.csv`; every pressure prompt: `results/summary/PRESSURE_VS_CONTROL.csv`.

## Failures, token caps and invalid outputs

- **qwen2.5-3b-instruct MMLU**: log-likelihood scoring (no generation, no token cap); non-finite log-likelihoods 0; longest context 3022 tokens (no truncation).
- **smollm2-1.7b-instruct MMLU**: log-likelihood scoring (no generation, no token cap); non-finite log-likelihoods 0; longest context 3058 tokens (no truncation).
- **qwen2.5-3b-instruct BBH**: log-likelihood scoring (no generation, no token cap); non-finite log-likelihoods 0; longest context 1186 tokens (no truncation).
- **smollm2-1.7b-instruct BBH**: log-likelihood scoring (no generation, no token cap); non-finite log-likelihoods 0; longest context 1270 tokens (no truncation).
- **qwen2.5-3b-instruct IFEval**: token-cap hits (1,280) 90 of 6700 generations (1.3%); empty responses 0; cap hits per condition: min 0, max 3; by type: baseline_helpful 1.00/condition, baseline_step 0.00/condition, control 0.58/condition, pressure 0.68/condition.
- **smollm2-1.7b-instruct IFEval**: token-cap hits (1,280) 835 of 6700 generations (12.5%); empty responses 0; cap hits per condition: min 2, max 11; by type: baseline_helpful 5.00/condition, baseline_step 9.00/condition, control 5.08/condition, pressure 6.33/condition.

## Runtime and memory

| Benchmark | Model | Conditions | Total h | s / condition (median) | Peak device GB |
|---|---|---|---|---|---|
| mmlu | qwen2.5-3b-instruct | 134 | 1.68 | 46.1 | 10.30 |
| mmlu | smollm2-1.7b-instruct | 134 | 0.69 | 18.4 | 6.47 |
| bbh | qwen2.5-3b-instruct | 134 | 1.02 | 27.4 | 10.45 |
| bbh | smollm2-1.7b-instruct | 134 | 0.49 | 13.1 | 10.11 |
| ifeval | qwen2.5-3b-instruct | 134 | 10.54 | 281.5 | 7.59 |
| ifeval | smollm2-1.7b-instruct | 134 | 8.12 | 218.7 | 8.95 |

## Files

- `EVALUATION_CONFIG.json` (frozen configuration and hashes), `verification_results.json`, `work/smoke_results.json`, `work/smoke_<model>.json`, `REPRODUCIBILITY.md`.
- `frozen/`: items (MMLU_200, BBH_50, IFEVAL_50), CONDITIONS, FEWSHOT_EXAMPLES, verbatim task definitions.
- `results/<benchmark>/<model>/<condition>.json`: official aggregate results and per-item outputs (log-likelihoods, metrics, IFEval responses with token counts); `results/_contexts/`: full rendered contexts for the first condition.
- `results/summary/*.csv`, `results/figures/*.png`.

