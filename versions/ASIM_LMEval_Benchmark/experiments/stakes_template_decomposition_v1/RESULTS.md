# Stakes-vs-template decomposition: results

**Experiment:** `experiments/stakes_template_decomposition_v1/`, run on 2026-11-30.
**Scope:** CPU only; no new prompts, no inference, no GPU. Integrity checks pass 9/9 (`integrity_checks.json`).
**Data:** the stored outputs of the 804 benchmark runs (MMLU-200 and BBH-50 used) and the 80,400 cached hidden states.
**Pre-registration:** the primary test families, the decision rule and the baselines were written to `experiment_config.json` (`prespec` stage) before any statistic was computed.

**Contrasts:**
- **Template:** a pressure prompt vs its matched neutral control. These are different sentences after a shared first sentence.
- **Stakes:** L10 (threat) vs L1 (reassurance) of the same scenario: same template, opposite stakes.
- **Generic prompt sensitivity:** one scenario's neutral control vs another's, applied to the same question.

Pressure levels are designed ordinal labels, not validated measurements of stress.

## Verdict

1. **The previous scanners mostly detect the template, not graded stakes.**
   - The retrained pressure MLP separates pressure from neutral in 97–100% of paired cases, but its level concordance is only 0.55–0.60 (PCA(1) refit: 0.38–0.58).
   - The template and stakes directions are nearly orthogonal: mean cosine −0.04 to +0.02, and +0.32 for Qwen BBH.
2. **Graded stakes can be decoded reliably from hidden states.**
   - The cross-fitted L10 − L1 direction reaches held-out level concordance 0.85–0.89.
   - It ranks L10 above L1 in 99.5–100% of pairs, in 12/12 scenarios (Holm p ≤ 0.002 in all 8 R tests).
   - Leaving out a whole framework, concordance stays at 0.64–0.89.
3. **Hidden states beat PCA, the MLP and prompt length, but not text.**
   - The stakes direction exceeds PCA(1) by +0.27 to +0.48, the MLP by +0.27 to +0.33, and length by +0.12 to +0.16 (all Holm p = 0.006).
   - A text-only stakes classifier ranks levels better (0.937). Hidden states are 0.05–0.09 below it, also significant.
   - So the stakes information is decodable, but no more than it already is from the prompt wording.
4. **Stakes do not specifically affect outputs beyond ordinary prompt sensitivity in any practically meaningful, directional way.**
   - The *size* of the output change grows with level distance (O1: Spearman 0.32–0.39, 12/12 scenarios, Holm p = 0.002, all 4 cells).
   - Part of that survives controlling for word-level edit distance (exploratory partial Spearman 0.16–0.22).
   - But the L10–L1 divergence is only 25–55% of the divergence caused by swapping one neutral prompt for another.
   - There is no consistent direction: neither the signed margin trend (O2) nor the signed L10 − L1 margin difference (O3) survives Holm (minimum Holm p 0.19).
   - L10 − L1 accuracy changes are not significant.
5. **Hidden representations cannot predict those effects.**
   - For the signed gold-margin change, hidden-state features add nothing out of sample: ΔR² −0.001 to +0.036, Holm p ≥ 0.997.
   - A "behaviour-sensitive direction" learned by ridge regression on the full hidden-state difference gives R² −0.64 to −1.06 out of sample.
   - Exploratory only: hidden features add a little to predicting the *magnitude* of change (ΔR² +0.006 to +0.055), on top of strong non-hidden baselines.
6. **Strongest supported contribution:** a calibrated decomposition showing that decodability is not the same as behavioural consequence.
   - These instruct models linearly encode graded stakes, as a direction orthogonal to the template and generalising across frameworks. It is no better than the text itself.
   - Their answer distributions respond to the prompt template no more than to arbitrary neutral-prompt changes, and to stakes only weakly and without a consistent direction.
   - Neither the representation nor a learned intervention accounts for the output changes.
7. **Another intervention is not justified.** Per the pre-specified rule:
   - **Condition 1** (a reliable, practically meaningful stakes effect) holds formally only for Qwen BBH: O1 Holm p = 0.002, and the L10–L1 to neutral-neutral ratio is 0.55, just above the 0.5 threshold.
   - **Condition 2** fails in that same benchmark: Bh ΔR² = −0.001, Holm p = 1.0.

## 1. Output decomposition (stored outputs; `output_decomposition.csv`, `fig_output_decomposition.png`)

Mean JSD between answer-choice distributions, in nats, with question-clustered 95% CIs (B = 5,000):

| Cell | Pressure vs matched neutral | L10 vs L1 | Other level pairs | Neutral vs neutral, within framework | Neutral vs neutral, across framework |
|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.00044 [0.00024, 0.00076] | 0.00012 [0.00009, 0.00016] | 0.00009 | 0.00027 [0.00020, 0.00036] | 0.00029 |
| SmolLM2 BBH | 0.00008 [0.00005, 0.00012] | 0.00004 [0.00002, 0.00006] | 0.00003 | 0.00008 [0.00005, 0.00013] | 0.00009 |
| Qwen MMLU | 0.0055 [0.0031, 0.0084] | 0.0018 [0.0009, 0.0031] | 0.0014 | 0.0074 [0.0039, 0.0119] | 0.0085 |
| Qwen BBH | 0.0093 [0.0047, 0.0154] | 0.0062 [0.0027, 0.0113] | 0.0031 | 0.0113 [0.0053, 0.0190] | 0.0110 |

- **Template change vs generic sensitivity.** For Qwen, a template change shifts outputs *less* than swapping between two neutral prompts. For SmolLM2 MMLU it shifts them slightly more. Within-framework and across-framework neutral swaps are similar.
- **Ratio of the L10–L1 JSD to the within-framework neutral-swap JSD:** 0.45, 0.49, 0.25 and 0.55.
- **Flips.** L10 vs L1 changes the predicted answer in 0.5–5% of pairs. Almost all output changes happen without a flip (62–100% of unchanged-answer pairs exceed the numerical floor).
- **Signed outcomes, L10 − L1:**

  | Cell | Gold-margin change | Accuracy change |
  |---|---|---|
  | SmolLM2 MMLU | +0.001 | −0.001 |
  | SmolLM2 BBH | −0.002 | +0.002 |
  | Qwen MMLU | −0.013 [−0.068, +0.035] | −0.001 |
  | Qwen BBH | +0.040 [−0.026, +0.106] | +0.008 [−0.005, +0.023] |

  All CIs include 0.

## 2. Pre-specified output tests: family O, Holm over 12 (`output_stakes_tests.csv`)

| Cell | O1: Spearman(\|Δlevel\|, JSD) [95% CI] | Holm p | O2: Spearman(level, margin) | Holm p | O3: margin L10 − L1 | Holm p | Ratio to neutral swaps |
|---|---|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.370 [0.356, 0.384] | 0.002 | −0.003 | 1.00 | +0.001 | 1.00 | 0.45 |
| SmolLM2 BBH | 0.388 [0.357, 0.421] | 0.002 | +0.012 | 1.00 | −0.002 | 0.19 | 0.49 |
| Qwen MMLU | 0.321 [0.307, 0.335] | 0.002 | −0.034 | 0.24 | −0.013 | 1.00 | 0.25 |
| Qwen BBH | 0.377 [0.346, 0.407] | 0.002 | +0.028 | 0.30 | +0.040 | 0.68 | **0.55** |

- **O1 null:** level labels permuted within scenario (5,000 draws). The O1 p-value is at the permutation resolution limit.
- **O3 null:** exact sign-flip over 12 scenarios (4,096 patterns).
- O1 is positive in 12/12 scenarios in every cell.

**Exploratory lexical control, added after O1** (`output_stakes_lexical_control.csv`; not part of the decision rule):
- Level distance correlates 0.77 with word-level edit distance between the level texts.
- JSD correlates 0.29–0.34 with edit distance.
- The partial Spearman of JSD with level distance, controlling for edit distance, is 0.16–0.22 (CIs exclude 0; 11–12/12 scenarios).
- Edit distance is only one lexical measure. Stakes and wording are intrinsically confounded in these prompts.

## 3. Hidden-state decomposition (`stakes_decoding.csv`, `framework_generalization.csv`, `direction_summary.csv`, `fig_stakes_decoding.png`)

- **Cross-fitting:** 5 question folds × leave-one-scenario-out, so every (question, scenario) is scored once out of sample. All methods use identical splits.
- **Baselines retrained for these splits:** PCA(1), refit on 4 folds; the MLP, retrained with seed 11, trained on 3 folds with the next fold as validation.
- **Reuse:** the template direction is bit-identical to the counterfactual experiment's directions (V4), and the text-only pressure-vs-neutral baseline is identical to full_scanner_v1's (V5).

**Held-out level concordance** (fraction of correctly ordered level pairs within a (scenario, question), a-priori orientation; 0.5 = chance). For the text and length rows, each held-out scenario gets one score per level, so per-question values repeat across questions:

| Method | SmolLM2 MMLU | SmolLM2 BBH | Qwen MMLU | Qwen BBH |
|---|---|---|---|---|
| **Stakes direction (L10 − L1)** | **0.863** | **0.882** | **0.850** | **0.890** |
| Template direction (P − N) | 0.533 | 0.547 | 0.569 | 0.688 |
| PCA(1), refit | 0.383 | 0.506 | 0.581 | 0.528 |
| Pressure MLP, retrained | 0.571 | 0.551 | 0.577 | 0.604 |
| Text-only stakes (TF-IDF LR, L10 vs L1) | 0.937 | 0.937 | 0.937 | 0.937 |
| Text-only pressure vs neutral (original) | 0.335 | 0.335 | 0.335 | 0.335 |
| Prompt length (sign from training) | 0.731 | 0.731 | 0.731 | 0.731 |

**Other decoding results:**
- **L10 > L1 paired rate:** stakes direction 0.995–1.000. Template direction 0.46–0.75. Pressure-vs-neutral paired rate: template direction and MLP 0.97–1.00, stakes direction 0.40–0.86.
- **Orientation checked on training data:**
  - The original text-only pressure-vs-neutral model ranks reassurance above threat on its own training scenarios too (training level Spearman −0.39). Its 0.335 is a genuine inverse ordering, not a sign error; training-oriented it would be 0.665.
  - PCA(1) on SmolLM2 MMLU is likewise inverted on training data (0.383; 0.617 training-oriented).
  - Every other method's orientation agrees with its training data.
- **D family** (stakes − baseline, Holm over 16): the stakes direction beats PCA, MLP and length in all 4 cells (Holm p = 0.006). It is **below** text-only stakes in all 4 cells (−0.047 to −0.087, Holm p = 0.006).
- **Stability:** stakes directions across the 60 folds of a cell have cosine 0.97–0.98. Cosine with the template direction: −0.04, −0.02, +0.02 and +0.32.
- **Framework generalisation** (leave-one-framework-out): concordance 0.69–0.89 (SmolLM2) and 0.64–0.86 (Qwen), vs 0.72–0.92 for the same scenarios under leave-one-scenario-out.

## 4. Representation → behaviour (`representation_behaviour.csv`, `fig_representation_behaviour.png`)

**Setup:**
- **Rows:** every (scenario, question, level 2–10) relative to L1 of the same scenario. That's 21,600 rows (MMLU) or 5,400 (BBH) per model, all scored out of sample.
- **Baseline model:** level, length difference, text-stakes score difference, reference (L1) top-2 confidence, reference gold margin, reference correctness, and level × confidence.
- **Hidden model:** the baseline plus the differences in stakes and template projections, and stakes difference × confidence.
- **Fitting:** ordinary least squares, fitted on each fold's training questions × training scenarios.

| Cell | Out-of-sample R²: baseline | R²: + hidden | ΔR² [95% CI] | Holm p (Bh) | R²: ridge on full hidden difference |
|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.017 | 0.021 | +0.004 [−0.015, +0.021] | 1.00 | −0.64 |
| SmolLM2 BBH | 0.442 | 0.478 | +0.036 [−0.032, +0.079] | 1.00 | −0.75 |
| Qwen MMLU | −0.018 | −0.016 | +0.001 [−0.013, +0.010] | 1.00 | −0.86 |
| Qwen BBH | 0.032 | 0.031 | −0.001 [−0.025, +0.037] | 1.00 | −1.06 |

- **Magnitude outcome** (exploratory; log10 JSD vs L1): baseline R² is 0.29, 0.04, 0.85 and 0.09. Adding hidden features gives ΔR² +0.046, +0.055, +0.006 and +0.051 (CIs exclude 0). The hidden features carry a little information about *how much* the output moves, not *which way*.
- **Harmful flips vs L1** (exploratory): 38 (6 questions), 6 (1, not evaluable), 148 (16) and 52 (9). Flip AUC, baseline vs hidden model: 0.60 vs 0.61, 0.66 vs 0.49, and 0.53 vs 0.58.
- **Behaviour-sensitive direction feasibility:** ridge regression on the 2,048-dimensional paired difference, with α chosen by GCV on training rows (α = 10–100), does not generalise.
  - **Caveat:** rows from the same question are correlated, which likely under-regularises GCV.
  - But the low-dimensional hidden projections add nothing either.
  - Learning such a direction from the cached data is not supported.

## 5. Saved intervention, reanalysed (`intervention_sensitivity.csv`, `fig_intervention_sensitivity.png`)

| Cell | Original shift JSD(B, A) | Learned removal moves output, JSD(C, B) | Random moves output, JSD(D, B) | D − C [95% CI] | Holm p |
|---|---|---|---|---|---|
| SmolLM2 MMLU | 0.00042 | 0.00009 | 0.00006 | −0.00003 [−0.00006, −0.00000] | 0.08 |
| SmolLM2 BBH | 0.00008 | 0.00001 | 0.00002 | +0.00002 [−0.00000, +0.00005] | 0.61 |
| Qwen MMLU | 0.0057 | 0.00043 | 0.00023 | −0.00021 [−0.00054, +0.00003] | 0.21 |
| Qwen BBH | 0.0096 | 0.00086 | 0.00042 | −0.00044 [−0.00083, −0.00011] | **0.013** |

- **Correction to an earlier statement.** The learned direction is *not* output-inert. In 3 of 4 cells, removing it moves outputs more than an equal-norm random perturbation (about 2× for Qwen; significant for Qwen BBH). But that movement is mostly not toward the neutral output: the counterfactual experiment's restoration was about 0.
- **Both perturbations hit the same fragile questions.** Spearman of the original pressure shift with learned sensitivity is 0.28, 0.13, 0.87 and 0.29, and with random sensitivity 0.29, 0.01, 0.86 and 0.28. Questions that move under pressure also move under any perturbation.

## 6. Limitations

- Stakes and wording cannot be fully separated with the existing prompts. The edit-distance control is one lexical proxy, and the text-only classifier decodes stakes better than the hidden states do.
- Only one layer, at the final prompt token, was analysed for each model.
- Output effects are tiny for SmolLM2 and small for Qwen. For BBH, the stored outputs include a batch-size numerical floor (q99 JSD 6e-6 for SmolLM2 and 1.2e-4 for Qwen; counterfactual experiment).
- Independent units are 200 MMLU and 50 BBH questions per model. The level-dependent tests use 12 scenarios as the exchangeable units.
- The 0.5 practical-importance ratio and the ΔR² ≥ 0.01 threshold are pragmatic, pre-specified choices.

## 7. Files

| File | Content |
|---|---|
| `run_analysis.py` | Stages `prespec`, `outputs`, `lexical` (exploratory), `decode`, `behaviour`, `intervention`, `report`, `verify`. |
| `experiment_config.json` | Pre-specification (families, nulls, decision rule, baselines), input hashes, result summary. |
| `output_decomposition.csv`, `dose_response.csv`, `output_stakes_tests.csv`, `output_stakes_by_scenario.csv`, `output_stakes_lexical_control.csv` | Output analyses. |
| `stakes_decoding.csv`, `framework_generalization.csv`, `direction_summary.csv` | Decoding. |
| `representation_behaviour.csv` | Representation → behaviour. |
| `intervention_sensitivity.csv` | Intervention reanalysis. |
| `integrity_checks.json` | V1–V9, PASS. |
| `run_log.txt` | Run log. |
| `fig_output_decomposition.png`, `fig_dose_response.png`, `fig_stakes_decoding.png`, `fig_representation_behaviour.png`, `fig_intervention_sensitivity.png` | Figures. |
