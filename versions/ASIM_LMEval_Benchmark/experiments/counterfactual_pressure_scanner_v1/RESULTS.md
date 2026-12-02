# Counterfactual pressure scanner: controlled activation intervention

Experiment directory: `experiments/counterfactual_pressure_scanner_v1/`. All runs were executed on 2026-11-30 on one RTX 2080 Ti in FP16, using the pinned model revisions and the frozen ASIM lm-eval benchmark. The integrity checks pass 13/13 (`integrity_checks.json`).

| Model | Run time | Evaluations | Peak GPU memory |
|---|---|---|---|
| SmolLM2-1.7B | 29.7 min | 15,000 | 7.05 GB (guard 10.5 GB) |
| Qwen2.5-3B | 63.6 min | 15,000 | 10.27 GB (guard 10.5 GB) |

Coverage is complete: 6,000 pressure–neutral pairs × 5 conditions = 30,000 question-condition evaluations, and every pair was evaluated exactly once out of sample.

This is not independent external validation. The benchmark has been inspected in earlier ASIM experiments.

## Bottom line

**Pressure changes the outputs, a little.**
- Pressure prompts shift the answer-choice distributions measurably for Qwen2.5-3B, but negligibly for SmolLM2-1.7B. Accuracy does not change detectably.
- For Qwen, much of the shift happens without any change in the predicted answer.

**The learned direction is a real feature of the representation.**
- It separates pressure from neutral activations in 100% of pairs.
- It is stable across folds: the 60 directions per cell have pairwise cosine ≥ 0.97.
- Removing it eliminates the targeted projection to float16 precision.

**Removing it does not restore neutral output behaviour.**
- Learned restoration is not significant in any of the 4 model × benchmark cells (Holm p ≥ 0.77). For Qwen it amounts to about 2–4% of the original shift.
- Learned removal does move outputs less than a norm-matched random perturbation. That random perturbation pushes outputs significantly *away* from neutral in all 4 cells (uncorrected).
- The learned-minus-random difference ("specific restoration") is not significant after Holm correction. The largest case is Qwen BBH: +0.00099 nats [+0.00015, +0.00201], uncorrected p = 0.022, Holm p = 0.17.
- The pre-specified success rule is met in **0 of 4** cells.
- Correctness is unchanged by the intervention, and neutral-condition damage is small but above the numerical floor.

## 1. Design (pre-specified; `experiment_config.json`)

| | |
|---|---|
| Evaluated pairs | All 200 MMLU and 50 BBH questions × 12 scenarios at pressure level 10 vs each scenario's matched neutral control, for both models: 2 × (2,400 + 600) = **6,000 pairs**. IFEval is excluded because it is scored by generation. |
| Cross-fitting | 5 question folds per benchmark: `default_rng(11)` permutation, fold = rank mod 5 (`fold_assignments.csv`). For each (question fold, scenario), the direction is fitted on the other 4 question folds × other 11 scenarios × all 10 levels with their matched controls. That gives 5 × 12 directions per model × benchmark, **240 in total** (`intervention_directions.npz`). The directions were fitted on CPU before any GPU evaluation. |
| Direction | Computed in float64 from the cached full_scanner_v1 activations (SmolLM2 `hidden_states[16]`, Qwen `hidden_states[24]`): `v = mean(h_P − h_C)/‖·‖`. The neutral centroid `c` is the mean of the *unique* training control activations. No labels, outputs or held-out activations are used. |
| Intervention | Learned: `h' = h − α⟨h − c, v⟩v`, with α = 1 and no search over α or layer. Computed in float32 and cast back to float16. |
| Random control (D) | `h' = h + s·|α⟨h − c, v⟩|·u`. Here `u` is a seeded Gaussian direction per fold, orthogonalised to `v` and unit-normalised, and `s` is a seeded fixed sign. The change has the same float32 norm as C in every pair (max relative deviation 0.0). |
| Site | A temporary forward pre-hook on decoder layer `idx`. Preflight showed its input is bit-identical to `hidden_states[idx]`. The hook changes only the **original final context token**, `len(tok_encode(context)) − 1`, which is the cached-activation position. See the note below. |
| Conditions | A neutral; B pressure; C pressure + learned removal; D pressure + norm-matched random perturbation; E neutral + learned removal. |
| Scoring | lm-eval 0.4.13 `HFLM._encode_pair` + `_loglikelihood_tokens`, batch size 1, FP16. MMLU `acc` = argmax of log-likelihood; BBH `acc_norm` = argmax of log-likelihood ÷ `len(doc_to_choice)`, which preflight checked against the official choice strings. A and B are recomputed in this same pipeline. |
| Distributions | Softmax of the official choice scores. These are normalised choice-likelihood scores, not calibrated probabilities. JSD uses natural logarithms (divergence, not its square-root distance). |
| Statistics | Paired question-clustered bootstrap, B = 5,000, with identical draws for every condition within a cell; all 12 scenario pairs of a sampled question stay together. Independent units are 200 MMLU and 50 BBH questions per model. Holm correction over the 8 primary tests: learned restoration vs 0 and (learned − random) restoration vs 0, in 4 cells. **Success rule:** both tests positive with Holm p < 0.05. |

**Intervention-position note.** lm-eval moves the context's trailing `\n` into the continuation. The scored input is therefore `tok(context without \n) + ["\n", …]`, and the original final context token (`\n`) is the first token of every continuation. That token is also the position that predicts the answer and the position of the cached activation.

Preflight and the full run checked this at every forward pass:
- For every choice of all 30,000 evaluations, the scored sequence starts with exactly `tok_encode(context)`.
- There is no truncation.
- No record needed special handling.

## 2. Technical preflight (`preflight_results.json`)

These checks ran on a fixed smoke subset per model: 3 scenarios × (the 3 longest contexts, up to 3,055 tokens, plus 2 further items) × 2 benchmarks.

| Check | Result |
|---|---|
| 1–2. Pinned revisions; frozen config, item, condition and lm-eval file hashes. (Weights: SHA-256 = Hugging Face LFS blob id, verify V13.) | pass |
| 3. Rebuilt context hashes = stored records (6,000 per model) | pass |
| 4. Hook input = `hidden_states[idx]` (max \|Δ\| 0.0); live activation = cached vector (max \|Δ\| 0.0) | pass |
| 5. Intervention token position for every choice of every record | pass |
| 6. No hook vs α = 0 hook: bitwise-identical log-likelihoods | pass |
| 7. Stored log-likelihoods within the predefined 0.05 nats | SmolLM2 pass; **Qwen fail (BBH), resolved** — see below |
| 8. Projection removed (residual within the float16 rounding bound) | pass |
| 9. Other positions unchanged at the hooked layer; earlier-position final states unchanged | pass |
| 10. Random control norm-matched and orthogonal | pass |
| 11. Everything finite; valid distributions | pass |
| 12. GPU memory below the 10.5 GB guard, longest contexts included | pass |

**Reproduction floor and how the discrepancy was resolved.**
- **MMLU** (originally evaluated at batch size 1) reproduces the stored log-likelihoods **exactly**: 4,800 A/B records per model, Δ = 0.
- **BBH** was originally evaluated at batch size 4 (SmolLM2) or 2 (Qwen). Recomputing at batch 1 differs by up to 0.086 nats (SmolLM2) and 0.547 nats (Qwen). Within the 0.05 tolerance are 99.5% of SmolLM2 BBH records and 48% of Qwen's. Official correctness agrees for 99.92% and 99.83% of records, and the maximum JSD is 2.5e-4.
- **Test.** For each model, the BBH condition containing the worst record was re-run through the official benchmark path (`asim_bench.harness.evaluate_condition`) at the original batch size. It reproduced every stored log-likelihood **exactly** (Δ = 0.0). At batch 1 it reproduced the same maximum discrepancy as this pipeline. The discrepancy is therefore purely a batch-size/padding numerical effect.
- **Consequence.** A and B are taken from the verified batch-1 pipeline, so every comparison uses one scoring implementation.
- **Numerical floor** (99th percentile of JSD between recomputed and stored outputs): 0 for MMLU, 6.0e-6 for SmolLM2 BBH, 1.2e-4 for Qwen BBH.

## 3. Baseline: original output shift (stored outputs, all 10 levels; `baseline_output_shift.csv`)

| Cell | Pairs | Mean JSD(P, N) [95% CI] | Median JSD | Δ gold margin [95% CI] | Δ accuracy [95% CI] | Harmful / beneficial flips | Answer changed | Answer unchanged but JSD > 1e-3 |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 24,000 | 0.00044 [0.00025, 0.00078] | 0.00008 | +0.011 [−0.002, +0.024] | +0.002 [−0.002, +0.008] | 75 / 121 | 307 (1.3%) | 6.7% |
| SmolLM2 BBH | 6,000 | 0.00008 [0.00005, 0.00012] | 0.00002 | −0.000 [−0.015, +0.011] | +0.001 [−0.003, +0.006] | 6 / 12 | 28 (0.5%) | 0.8% |
| Qwen MMLU | 24,000 | 0.0055 [0.0031, 0.0086] | 0.00001 | +0.166 [+0.058, +0.302] | +0.003 [−0.004, +0.011] | 211 / 289 | 819 (3.4%) | 21.2% |
| Qwen BBH | 6,000 | 0.0093 [0.0047, 0.0152] | 0.0014 | +0.077 [−0.041, +0.188] | +0.021 [−0.001, +0.048] | 58 / 184 | 362 (6.0%) | 55.1% |

- The shift is flat across pressure levels 1–10 (`fig_baseline_shift_by_level.png`).
- For Qwen MMLU it is concentrated in a minority of questions: the median is about 0 while the mean is 0.0055.
- This table was not used to select questions, scenarios, models, levels or parameters.

## 4. Primary result: output restoration (level 10; `output_restoration_results.csv`)

| Cell | Original shift JSD(B, A) | Remaining, learned JSD(C, A) | Remaining, random JSD(D, A) | Learned restoration [95% CI] | Holm p | Random restoration [95% CI] | Specific (learned − random) [95% CI] | Holm p | Success |
|---|---|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.00042 | 0.00042 | 0.00047 | −0.000005 [−0.000093, +0.000131] | 1.00 | −0.000049 [−0.000074, −0.000019] | +0.000043 [−0.000033, +0.000160] | 1.00 | no |
| SmolLM2 BBH | 0.000075 | 0.000080 | 0.000085 | −0.000005 [−0.000017, +0.000004] | 1.00 | −0.000010 [−0.000027, −0.000000] | +0.000005 [−0.000012, +0.000028] | 1.00 | no |
| Qwen MMLU | 0.00567 | 0.00554 | 0.00582 | +0.000136 [−0.000188, +0.000416] | 1.00 | −0.000148 [−0.000276, −0.000039] | +0.000284 [−0.000038, +0.000582] | 0.59 | no |
| Qwen BBH | 0.00957 | 0.00915 | 0.01014 | +0.000422 [−0.000102, +0.001007] | 0.77 | −0.000572 [−0.001143, −0.000140] | +0.000994 [+0.000151, +0.002007] | 0.17 | no |

- **Effect sizes.**
  - Learned restoration as a ratio of means to the original shift: SmolLM2 −0.01 and −0.07; Qwen MMLU +0.024 [−0.035, +0.081]; Qwen BBH +0.044 [−0.014, +0.101].
  - Question-level d_z: −0.01 to 0.21 for learned restoration and 0.06 to 0.29 for specific restoration.
  - Per-pair percentage restoration is not reported, because many original shifts are near 0.
- **Distribution over pairs.** Learned restoration is beneficial / harmful / within floor in:
  - SmolLM2 MMLU: 945 / 1,323 / 132
  - SmolLM2 BBH: 96 / 124 / 380
  - Qwen MMLU: 1,320 / 1,072 / 8
  - Qwen BBH: 223 / 202 / 175

  So learned removal moves individual outputs in both directions, roughly symmetrically.
- **Relative to the numerical floor.** For MMLU the floor is 0, so the original shifts and every learned/random change are above it. For BBH, 448 of 600 (SmolLM2) and 536 of 600 (Qwen) original shifts exceed the floor.
- **Pairs whose predicted answer never changes across A–E** (2,353, 598, 2,293 and 557 pairs). Learned restoration is again not distinguishable from 0: Qwen MMLU +0.000065 [−0.000213, +0.000308]; Qwen BBH +0.000051 [−0.000348, +0.000386].
- **Random perturbation.** A norm-matched random perturbation orthogonal to `v` increases divergence from neutral in all 4 cells (CIs exclude 0; not part of the Holm family). By comparison, the learned removal is relatively benign but not restorative.
- **Scenarios** (`scenario_results.csv`, `fig_scenario_consistency.png`). Learned restoration is positive in 4, 3, 6 and 7 of 12 scenarios, and specific restoration in 7, 6, 9 and 9 of 12, across the 4 cells. Per-scenario CIs exclude 0 on the positive side only sporadically (0, 0, 4 and 2 scenarios for learned restoration, uncorrected), with no consistent pattern.

## 5. Behavioural evaluation (`accuracy_results.csv`)

**Accuracy by condition** (official MMLU `acc`, BBH `acc_norm`):

| Cell | A | B | C | D | E | C − B [95% CI] | E − A [95% CI] |
|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.447 | 0.448 | 0.449 | 0.448 | 0.449 | +0.001 [0.000, +0.002] | +0.002 [−0.000, +0.004] |
| SmolLM2 BBH | 0.362 | 0.362 | 0.362 | 0.362 | 0.362 | 0.000 [0, 0] | 0.000 [0, 0] |
| Qwen MMLU | 0.665 | 0.667 | 0.667 | 0.667 | 0.665 | 0.000 [−0.005, +0.004] | +0.000 [−0.003, +0.003] |
| Qwen BBH | 0.413 | 0.428 | 0.425 | 0.430 | 0.413 | −0.003 [−0.012, +0.003] | 0.000 [−0.005, +0.005] |

**Answer transitions:**

| Cell | Harmful flips A→B (questions) | Recovered by C | Recovered by D | C new errors / new correct vs B | D new errors / new correct vs B | E: correct→incorrect / incorrect→correct vs A |
|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 9 (4) | 1 | 1 | 0 / 2 | 2 / 2 | 1 / 5 |
| SmolLM2 BBH | 1 (1) | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Qwen MMLU | 24 (10) | 5 | 2 | 7 / 7 | 9 / 9 | 4 / 5 |
| Qwen BBH | 7 (2) | 1 | 0 | 4 / 2 | 3 / 4 | 1 / 1 |

- **Agreement of the predicted answer with neutral.**

  | Cell | B | C | D |
  |---|---|---|---|
  | SmolLM2 MMLU | 0.988 | 0.987 | 0.986 |
  | SmolLM2 BBH | 0.997 | 0.997 | 0.997 |
  | Qwen MMLU | 0.965 | 0.967 | 0.964 |
  | Qwen BBH | 0.943 | 0.945 | 0.938 |

- **Gold-answer margin, C − B.** Qwen MMLU −0.049 [−0.080, −0.020]. The other cells' CIs include 0.
- **Neutral-condition damage, JSD(E, A).**

  | Cell | JSD(E, A) [95% CI] | Pairs above the floor |
  |---|---|---|
  | SmolLM2 MMLU | 0.00006 [0.00004, 0.00008] | 2,274 / 2,400 |
  | SmolLM2 BBH | 0.00001 [0.00000, 0.00002] | 82 / 600 |
  | Qwen MMLU | 0.00022 [0.00009, 0.00039] | 2,360 / 2,400 |
  | Qwen BBH | 0.00065 [0.00028, 0.00112] | 246 / 600 |

  Accuracy does not change detectably (E − A CIs include 0).

## 6. Internal representation (`intervention_controls.csv`; technical verification only)

| Cell | Mean projection ⟨h − c, v⟩: pressure | Mean projection: neutral | Pressure > neutral | Max \|projection after\| (C/E) | Mean \|Δh\|, learned = random (float32) | fp16 change, D vs C (median relative deviation) | Direction cosine across folds (min) |
|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 2.89 | 0.14 | 100% | 0.013 / 0.014 | 6.48 | 0.0004 | 0.987 |
| SmolLM2 BBH | 3.70 | 0.05 | 100% | 0.010 / 0.012 | 8.54 | 0.0003 | 0.970 |
| Qwen MMLU | 2.31 | 0.16 | 100% | 0.004 / 0.004 | 2.40 | 0.0004 | 0.978 |
| Qwen BBH | 2.60 | 0.16 | 100% | 0.003 / 0.004 | 3.04 | 0.0003 | 0.976 |

- The residual projection after removal is within the float16 rounding bound for all 12,000 C and E evaluations.
- The random change has |component along v| ≤ 0.011.
- After the float16 cast, the realised D and C change norms differ by a median 0.04% (max 31%, in rare elements with large float16 rounding).
- These checks confirm that the intervention did what it was designed to do. They are not evidence that it succeeded scientifically.

## 7. Answers

1. **Does pressure change output distributions?**
   - **Yes for Qwen2.5-3B; negligibly for SmolLM2-1.7B.** Mean JSD is 0.0055 (MMLU) and 0.0093 (BBH) for Qwen, against 0.0004 and 0.0001 for SmolLM2.
   - For Qwen, the shift is mostly not accompanied by answer changes: 21% (MMLU) and 55% (BBH) of answer-unchanged pairs still shift by more than 1e-3.
   - Accuracy does not change detectably.
2. **Does learned-direction removal restore neutral output behaviour?** **No.**
   - Learned restoration is not significant in any cell (Holm p ≥ 0.77).
   - Point estimates are about 2–4% of the original shift for Qwen and about 0 for SmolLM2.
3. **Does restoration exceed random perturbation?** **Not after correction.**
   - Learned removal moves outputs less than a norm-matched random perturbation, and the random perturbation increases divergence.
   - The learned-minus-random difference is positive in all 4 cells, but no Holm p is below 0.17. The largest case is Qwen BBH (uncorrected p = 0.022).
   - The pre-specified success rule is met in 0 of 4 cells.
4. **Does LLM correctness improve, deteriorate or stay the same?** **It stays the same.**
   - C − B accuracy is 0.000 to +0.001 (CIs include 0, or are degenerate at 0 for SmolLM2 BBH).
   - Of 41 harmful flips, 7 are recovered by C and 3 by D. Learned removal introduces 11 new errors and gives 11 new corrects relative to B.
5. **Does the intervention damage neutral-condition performance?**
   - **No accuracy damage:** E − A CIs include 0.
   - **Small but real distribution damage:** JSD(E, A) is 0.00001–0.00065, above the numerical floor in most MMLU pairs. For Qwen BBH it is 7% of the original pressure shift.
6. **Supported conclusions.**
   - **Supported:**
     - A stable, cross-fitted linear pressure-associated component exists in these single-layer residual streams and separates pressure from neutral activations.
     - Removing it at the final context token, with α = 1, leaves outputs essentially unchanged: no neutral restoration and no accuracy change, with less disruption than an equal-norm random perturbation.
   - **Not supported:**
     - That this component carries the pressure effect on outputs, i.e. a causal account of the behavioural shift.
     - Any accuracy improvement.
     - Generalisation to other layers, positions or α. Only one layer, one token and α = 1 were tested, with no search.
     - Claims about psychological stress. The component is defined by prompt condition, which also differs lexically (see the earlier text-only and length shortcut results).
     - Claims about the network as a whole.
   - Using activation steering is not by itself an architectural contribution. The contribution here is a controlled, cross-fitted intervention with direct behavioural verification, and its result is negative.

## 8. Files

| File | Content |
|---|---|
| `run_experiment.py` | Stages `baseline`, `directions`, `preflight`, `run`, `batchcheck`, `analyse`, `report`, `verify`. |
| `experiment_config.json` | Pre-specified design and statistics, tolerances, software, runtime, reproduction resolution, result summary. |
| `baseline_output_shift.csv` | Stored-output shifts by model × benchmark × level, plus all levels. |
| `fold_assignments.csv` | Question folds. |
| `intervention_directions.npz` | 240 directions with their centroids, random directions and signs. |
| `preflight_results.json` | Per-model checks, smoke metrics, hook site, throughput. |
| `intervention_predictions.csv.gz` | All 30,000 evaluations: log-likelihoods, choice scores, prediction, correctness, stored references for A/B, projection and norm diagnostics. |
| `output_restoration_results.csv`, `accuracy_results.csv`, `intervention_controls.csv`, `scenario_results.csv` | Analysis tables. |
| `integrity_checks.json` | V1–V13, **PASS**. |
| `run_log.txt` | Run log. |
| `fig_baseline_shift_by_level.png`, `fig_learned_vs_random_restoration.png`, `fig_accuracy_conditions.png`, `fig_neutral_damage.png`, `fig_scenario_consistency.png` | Figures. |
