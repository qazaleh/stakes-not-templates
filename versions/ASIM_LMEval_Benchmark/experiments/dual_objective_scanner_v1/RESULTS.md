# Dual-objective MLP scanner (pressure + behaviour): results

`experiments/dual_objective_scanner_v1/`. This run used one seed (11) and was executed on 2026-11-30, CPU only. It reuses the cached hidden states and the existing folds; no LLM inference or feature extraction was run. Integrity checks passed 14/14 (`integrity_checks.json`).

## Bottom line

- **Correctness prediction.** A shared encoder with a pressure head and a behaviour head does not reliably predict LLM correctness. What it does predict is mostly question difficulty, not pressure effects.
- **Pressure-induced behaviour change.** The scanner does not predict it.
- **Pressure detection.** Joint training lowered pressure-detection AUC compared with the original pressure-only MLP. The difference was significant in 2 of 6 cells; pressure detection was preserved in only 1 of 6 cells.
- **Joint vs. behaviour-only training.** No pre-specified multi-task vs. behaviour-only comparison was significant after Holm correction. The pre-registered multi-seed trigger therefore did not fire, and no additional seeds were run.

## 1. Setup

| | |
|---|---|
| Data | 80,400 cached float16 hidden states from full_scanner_v1, **one layer per model**: SmolLM2-1.7B-Instruct `hidden_states[16]` (of 24) and Qwen2.5-3B-Instruct `hidden_states[24]` (of 36). 804 lm-eval result files. Official per-question correctness: MMLU `acc`, BBH `acc_norm`, IFEval `prompt_level_strict_acc`. |
| Folds | The existing protocol, unchanged: 12 leave-one-scenario-out folds × 6 model/benchmark cells = 72. Train = 11 scenarios × train questions; validation = 11 scenarios × validation questions; test = held-out scenario × test questions. Questions are disjoint across splits (MMLU 120/40/40, BBH and IFEval 30/10/10). |
| Network | Shared `Linear(2048,64)-GELU-Dropout(0.1)`, followed by a pressure head `Linear(64,1)` and a behaviour head `Linear(64,2)`. The behaviour head outputs a correctness logit and a gold-margin value. Pressure and neutral inputs go through the same weights. |
| Loss | `L_total = L_pressure + L_correctness + 0.5 L_paired_change + 0.5 L_margin_change`. The margin term is used for MMLU and BBH only. |
| Loss details | `L_pressure` is the original balanced BCE. In `L_correctness`, each unique (condition, question) counts once: control rows repeated across the 10 levels get weight 1/10. `L_paired_change` is the MSE between σ(b_P) − σ(b_C) and y_P − y_C. `L_margin_change` is a Huber loss (δ = 1) between m_P − m_C and the observed gold-margin change ÷ its training-pair SD. |
| Variants | Every variant uses the same scaler, data, optimiser and schedule, and the same seed-11 initial encoder. Encoder equality is asserted in every fold. **Original pressure-only MLP:** retrained through the original `train_one` code; it reproduces the saved seed-11 scores exactly (max deviation 0.0). **Behaviour-only MLP:** the same network trained on `L_behavior` only. **Multi-task MLP:** trained on `L_total`. |
| Training | AdamW (lr 1e-3, weight decay 0.01), full batch, gradient clip 1.0, patience 20, at most 120 epochs. These are the original MLP settings; there was no hyperparameter search. The checkpoint is selected at the minimum **validation** value of each variant's own objective. |
| Leak control | Behavioural outcomes are targets only, never inputs. Test-question outcomes are set to NaN inside every fold job before fitting. Check I9 flipped every test correctness label in one fold, and all of that fold's outputs stayed bit-identical. |
| Statistics | Question-clustered paired bootstrap: test questions are resampled with identical draws for every method; B = 2,000; seed 20261130. AUC is a U-statistic computed only within the held-out scenario. AP and Spearman are computed per fold and then averaged. Brier and MAE are per-sample losses. Holm correction is applied within the pre-specified families A, B1, B2, C1 and C2 (`experiment_config.json`). |
| Evaluability | A metric is evaluable only with ≥ 10 events from ≥ 3 distinct test questions. Task B requires this for each class; Task C requires it for harmful flips and for non-zero changes. |
| Score-only methods | PCA(1) and the pressure-only MLP output scores, not probabilities. For the Task B probability metrics, a logistic (Platt) map fitted on the fold's validation samples converts their scores to P(correct). |

Note on intervals: they are percentile intervals. With few event questions the bootstrap distribution can be skewed, so an interval may not contain the point estimate. The figures draw the intervals as computed.

## 2. Task A — pressure detection (pressure-vs-neutral ROC-AUC, held-out scenario)

The rule fixed in advance: multi-task "preserves" pressure detection in a cell if the lower bound of the 95% CI of (multi-task − original MLP) is above −0.02.

| Cell | PCA(1) | Original MLP (seed 11) | Original MLP (10-seed mean) | Multi-task | Multi-task − original MLP [95% CI] | Holm p | Preserved |
|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.511 | 0.782 | 0.788 | 0.712 | −0.070 [−0.111, −0.034] | **0.006** | no |
| SmolLM2 BBH | 0.537 | 0.840 | 0.838 | 0.802 | −0.037 [−0.092, +0.001] | 0.195 | no |
| SmolLM2 IFEval | 0.536 | 0.858 | 0.840 | 0.738 | −0.120 [−0.193, −0.037] | 0.052 | no |
| Qwen MMLU | 0.517 | 0.971 | 0.976 | 0.975 | +0.003 [−0.004, +0.011] | 0.387 | **yes** |
| Qwen BBH | 0.540 | 0.961 | 0.956 | 0.952 | −0.009 [−0.021, +0.001] | 0.202 | no (borderline) |
| Qwen IFEval | 0.508 | 0.857 | 0.869 | 0.647 | −0.210 [−0.296, −0.115] | **0.006** | no |

- The multi-task pressure head remains well above PCA(1) in all 6 cells (+0.14 to +0.46; exploratory).
- **Why multi-task loses pressure accuracy.** The checkpoint is chosen on validation `L_total`. Correctness is mostly a property of the question, and train and validation questions are disjoint. As a result, the validation behaviour loss starts rising almost immediately and pulls the stopping point earlier. Median best epochs (`training_diagnostics.csv`):

  | Cell | Multi-task | Pressure-only |
  |---|---|---|
  | Qwen IFEval | 1 | 13 |
  | SmolLM2 IFEval | 1 | 4 |
  | SmolLM2 MMLU | 7 | 20 |
  | Qwen MMLU | 22.5 | 28.5 |
  | Qwen BBH | 37 | 57.5 |
  | SmolLM2 BBH | 15.5 | 19 |

  The behaviour-only MLP selects **epoch 1** in 5 of 6 cells (Qwen MMLU: 7).
- **Overfitting on the correctness term.** At the selected multi-task checkpoint, the median training vs. validation correctness loss is 0.114 vs 0.749 (Qwen MMLU), 0.069 vs 1.137 (Qwen BBH) and 0.050 vs 1.054 (SmolLM2 BBH).
- **Untested alternative.** Selecting the checkpoint on the pressure loss alone, or stopping each head separately, might recover pressure accuracy. That would be a post-hoc design change and was not run.

## 3. Task B — direct correctness prediction (every held-out prompt–question sample: control + L1–L10)

| Cell | Correct / incorrect samples | Test questions with constant correctness | PCA(1)* | Original MLP* | Behaviour-only | Multi-task [95% CI] | Multi-task vs 0.5, Holm (B1) | Multi-task − behaviour-only [95% CI], Holm (B2) |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 1717 / 3563 | 39 / 40 | 0.834 | 0.446 | 0.740 | 0.668 [0.483, 0.854] | 0.162 | −0.072 [−0.171, +0.009], 0.498 |
| SmolLM2 BBH | 528 / 792 | 10 / 10 | 1.000 | 0.549 | 1.000 | 0.921 [0.656, 1.000] | **0.025** | −0.079 [−0.344, 0.000], 1.000 |
| SmolLM2 IFEval | 631 / 689 | 4 / 10 | 0.102 | 0.593 | 0.117 | 0.118 [0.014, 0.328] | **0.025** (below chance) | 0.000 [−0.002, +0.001], 1.000 |
| Qwen MMLU | 3448 / 1832 | 36 / 40 | 0.577 | 0.449 | 0.654 | 0.672 [0.498, 0.832] | 0.162 | +0.018 [−0.045, +0.088], 1.000 |
| Qwen BBH | 301 / 1019 | 8 / 10 | 0.612 | 0.541 | 0.703 | 0.926 [0.743, 0.990] | **0.006** | +0.223 [−0.113, +0.549], 1.000 |
| Qwen IFEval | 821 / 499 | 5 / 10 | 0.371 | 0.418 | 0.738 | 0.736 [0.323, 0.978] | 0.199 | −0.002 [−0.009, +0.001], 1.000 |

\* PCA(1) and the original MLP are scored through the validation Platt map.

Values in the four method columns are ROC-AUC for predicting a correct answer.

| Cell | Brier: multi-task | Brier: behaviour-only | Brier: training base rate | PR-AUC (incorrect): multi-task | PR-AUC (incorrect): behaviour-only | Incorrect prevalence |
|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.246 | 0.204 | 0.241 | 0.795 | 0.817 | 0.675 |
| SmolLM2 BBH | 0.167 | 0.096 | 0.249 | 0.957 | 1.000 | 0.600 |
| SmolLM2 IFEval | 0.338 | 0.348 | 0.252 | 0.357 | 0.357 | 0.522 |
| Qwen MMLU | 0.288 | 0.236 | 0.227 | 0.437 | 0.509 | 0.347 |
| Qwen BBH | 0.358 | 0.251 | 0.242 | 0.978 | 0.911 | 0.772 |
| Qwen IFEval | 0.234 | 0.233 | 0.235 | 0.716 | 0.719 | 0.378 |

- **Task B mostly measures question difficulty.**
  - In the multiple-choice cells, 80–100% of test questions have the same correctness under all 132 conditions.
  - Only 0–6% of the correctness variance is within-question. The figure is 23–28% for IFEval and Qwen BBH.
  - So Task B ranks 10–40 held-out questions by difficulty, and with so few questions the AUCs swing widely (0.10 to 1.00).
  - The behaviour-only network stops at epoch 1, close to its random initialisation. Its high AUCs (SmolLM2 BBH 1.000) show that, with 4 correct vs 6 incorrect questions, almost any direction in the hidden states separates them.
- The **multi-task AUC is above chance after Holm** only for SmolLM2 BBH and Qwen BBH. It is **significantly below chance** for SmolLM2 IFEval (0.118), where PCA(1) and behaviour-only are equally inverted (0.10–0.12).
- **Calibration.** The multi-task Brier score is never significantly better than the training base rate. It is significantly worse in SmolLM2 IFEval (+0.086 [+0.022, +0.178]), and significantly worse than behaviour-only in SmolLM2 MMLU and Qwen MMLU (exploratory).

## 4. Task C — pressure-induced behavioural impact (pairs: level l vs matched neutral, same question)

Predicted impact for the behaviour heads is P̂(correct | pressure) − P̂(correct | neutral). For the score-only methods it is −(score_P − score_C). Neutral-condition confidence (control top-1 − top-2 margin, multiple-choice only) is used as a harm score; its sign was fixed on non-test questions.

**Events** (identical for every method; 12 folds × test questions × 10 levels):

| Cell | Pairs | Harmful flips (number of questions) | Non-zero changes (number of questions) | Harmful-flip metrics evaluable | Spearman evaluable |
|---|---|---|---|---|---|
| SmolLM2 MMLU | 4800 | 0 (0) | 1 (1) | no | no |
| SmolLM2 BBH | 1200 | 0 (0) | 0 (0) | no | no |
| SmolLM2 IFEval | 1200 | 115 (4) | 168 (6) | yes | yes |
| Qwen MMLU | 4800 | 35 (4) | 141 (4) | yes | yes |
| Qwen BBH | 1200 | 23 (2) | 94 (2) | no | no |
| Qwen IFEval | 1200 | 89 (5) | 130 (5) | yes | yes |

**Evaluable cells:**

| Cell | Spearman(predicted, Δcorrect): multi-task | Spearman: behaviour-only | Harmful-flip AUC: multi-task [95% CI] | AUC: behaviour-only | AUC: original MLP | AUC: PCA(1) | AUC: neutral confidence | MAE Δcorrect: multi-task / behaviour-only / zero-change |
|---|---|---|---|---|---|---|---|---|
| SmolLM2 IFEval | −0.075 [−0.211, +0.046] | −0.109 | 0.292 [0.073, 0.558] | 0.247 | 0.575 | 0.566 | — | 0.149 / 0.150 / **0.140** |
| Qwen MMLU | +0.031 [−0.002, +0.081] | +0.003 | 0.636 [0.332, 0.747] | 0.264 | 0.630 | 0.460 | **0.959 [0.694, 0.991]** | 0.081 / 0.069 / **0.029** |
| Qwen IFEval | +0.083 [−0.061, +0.231] | +0.098 | 0.560 [0.294, 0.886] | 0.587 | 0.394 | 0.504 | — | 0.118 / 0.119 / **0.108** |

**Gold-margin change** (MMLU and BBH only; continuous, so all four cells are evaluable):

| Cell | Spearman: multi-task [95% CI] | Spearman: behaviour-only | Margin MAE: multi-task / behaviour-only / zero-change |
|---|---|---|---|
| SmolLM2 MMLU | −0.126 [−0.260, +0.010] | +0.062 | 0.078 / 0.078 / 0.078 |
| SmolLM2 BBH | +0.246 [−0.143, +0.527] | +0.311 [+0.026, +0.490] | 0.027 / 0.027 / 0.028 |
| Qwen MMLU | −0.168 [−0.312, +0.005] | −0.063 | 0.794 / 0.700 / **0.684** |
| Qwen BBH | −0.142 [−0.372, +0.137] | +0.163 | 0.491 / 0.416 / **0.419** |

- **Family C1** (multi-task Task C metrics vs their null value, 10 tests): every Holm p ≥ 0.62.
- **Family C2** (multi-task − behaviour-only, 10 evaluable tests): every Holm p ≥ 0.36. The largest uncorrected difference goes *against* multi-task: Qwen IFEval harmful-flip AUC −0.027 [−0.050, −0.003], uncorrected p = 0.036.
- **MAE vs the zero-change baseline:**
  - **Correctness change:** both behaviour heads are worse than the zero-change baseline in all 6 cells (CIs exclude 0), because flips are rare.
  - **Gold margin:** the multi-task head is significantly worse than zero-change in Qwen MMLU (+0.110), Qwen BBH (+0.072) and SmolLM2 MMLU (+0.001). Behaviour-only is never different from zero-change.
- **Neutral-condition confidence** (gold-free; no hidden states) remains the strongest predictor of harmful flips. In Qwen MMLU it reaches 0.959, against 0.636 for the multi-task head (difference −0.323 [−0.603, −0.208], exploratory). This replicates scanner_behavioral_link_v1.

## 5. Answers

1. **Can the new scanner detect pressure and predict answer correctness simultaneously?**
   - **Pressure: yes.** The pressure head reaches AUC 0.65–0.98 and beats PCA(1) in all 6 cells.
   - **Correctness: not reliably.** The multi-task AUC is above chance after Holm correction in 2 of 6 cells (both BBH, with 10 test questions each). It is significantly *below* chance in SmolLM2 IFEval and not significant in the other 3.
   - What correctness signal exists is mostly question difficulty: 80–100% of multiple-choice test questions never change correctness.
   - The Brier score is never better than the training base rate.

2. **Does it preserve the original MLP's pressure detection?**
   - **No, in general.** It is preserved by the pre-specified rule only in Qwen MMLU (1 of 6 cells).
   - It is significantly lower after Holm correction in SmolLM2 MMLU (−0.070) and Qwen IFEval (−0.210), and lower but not significantly so in the other 3.
   - The proximate cause is earlier checkpoint selection, driven by the validation behaviour loss.

3. **Can it predict actual pressure-induced behavioural changes?**
   - **No.** Harmful flips are evaluable in only 3 of 6 cells, each with 4–5 event questions. No multi-task harmful-flip AUC, Δcorrect Spearman or margin-change Spearman differs from chance after Holm correction.
   - Its predicted changes have higher MAE than predicting "no change".
   - Neutral-condition confidence predicts Qwen MMLU harmful flips far better.

4. **Does joint training provide an advantage over independently trained MLPs?**
   - **No.** Against behaviour-only, no B2 or C2 test favours multi-task after Holm correction, so the pre-registered trigger for additional seeds did not fire.
   - Against the independently trained pressure-only MLP, joint training gives equal or lower pressure-detection AUC.

5. **What claims are supported?**
   - **Supported:**
     - Pressure context can be decoded from these single-layer hidden states by the multi-task network's pressure head, well above PCA(1).
     - Adding behavioural targets, with checkpoint selection on the combined validation loss, reduced pressure-detection AUC in this one-seed run.
     - Neutral-condition confidence is the best available signal of harmful flips for Qwen MMLU.
   - **Not supported:**
     - The scanner predicts LLM errors or pressure-induced performance changes.
     - Multi-task learning improves behaviour prediction or pressure detection.
     - Any multi-layer claim: one hidden layer per model was used.
     - Architectural novelty: the network is the original MLP with an extra linear head.
     - That predicting errors would improve LLM accuracy: nothing here tests that.
     - Causal or psychological "stress" interpretations.
   - A working pressure head does not imply a working behaviour head; the results show exactly that dissociation.

## 6. Limitations

- **One seed.** The multi-seed confirmation was conditional on a meaningful improvement, which did not occur.
- **Fixed design choices.** The loss weights (1, 0.5, 0.5) and the combined-loss checkpoint rule were fixed in advance and not tuned. A different stopping rule could change the Task A result; that is untested.
- **Few test questions and few events.** There are 10–40 test questions per cell. Flips are concentrated in 2–6 questions, and SmolLM2 MMLU/BBH have 0 harmful flips. CIs are wide, and percentile intervals can be skewed.
- **One layer per model.** Every result uses a single hidden layer per model.
- **IFEval outcomes.** IFEval correctness uses prompt-level strict accuracy and can be affected by generation-length truncation; scanner_behavioral_link_v1 reports the token-cap sensitivity. IFEval has no margin target.
- **Score-only methods.** The Task B probability metrics for PCA(1) and the original MLP depend on a one-feature Platt map fitted on validation samples.

## 7. Files

| File | Content |
|---|---|
| `run_experiment.py` | Stages `prepare`, `smoke`, `run`, `analyse`, `report`, `verify` (`seeds` exists, but was not used: the trigger did not fire). |
| `experiment_config.json` | Pre-specification (loss, checkpoint rule, Holm families, preservation rule, multi-seed trigger), software versions, runtime (72 folds in 212 s with 10 workers), result summary. |
| `pressure_detection_results.csv` | Task A: methods and comparisons. |
| `behavior_prediction_results.csv` | Task B: methods and comparisons. |
| `behavioral_impact_results.csv` | Task C: methods and comparisons. |
| `test_predictions.csv.gz` | All 15,840 held-out sample predictions from every method. |
| `training_diagnostics.csv`, `training_curves.csv.gz` | Best and stopping epochs, per-component losses at the selected epoch, and full loss curves. |
| `neutral_confidence_orientation.json` | Sign of the neutral-confidence score, fixed on non-test questions. |
| `integrity_checks.json` | I1–I14, overall **PASS**. Covers: behaviour recomputation; context hashes (80,400 matched); item order; 72 folds present; identical initialisation; PCA(1) and MLP reproduction (max deviation 0.0); determinism; the test-label-flip leak test; training-only margin scale; statistics vs sklearn/scipy; identical held-out samples; inputs unchanged; no changes outside this directory except `.gitignore`. |
| `fig_pressure_detection.png` | Task A figure. |
| `fig_behavior_prediction.png` | Task B figure. |
| `fig_behavioral_impact.png` | Task C figure. |
