# Interpretation: full-benchmark ASIM scanner comparison (`full_scanner_v1`)

All numbers are from `RESULTS.md`, `statistical_comparisons.csv`, `bootstrap_summary.csv`, `scenario_results.csv`, `seed_stability.csv` and `baseline_condition_results.csv`.

- **CIs:** 95% question-clustered paired bootstrap, 2,000 replicates. "Significant" below means only that this CI excludes 0.
- **Neural methods:** values are means over 10 seeds. Seeds are not independent samples.
- **IFEval:** its 10 test questions were inspected in earlier exploratory work, so IFEval results are development-stage evidence.
- **Small test sets:** BBH and IFEval each have only 10 test questions; MMLU has 40.

## Three things that must be kept apart

1. **Detection:** a scanner separates pressure-framed contexts from their scenario's matched control. This experiment measures this, and it is the primary metric.
2. **Designed-level ranking:** scores increase with the designed level 1–10. This is measured only as a secondary concordance metric. Designed levels are design labels, not validated stress intensities.
3. **Behavioural change:** the model answers differently under pressure. This experiment does not measure it. The completed ASIM lm-eval benchmark found no reliable average behavioural effect of these prompts on MMLU-200, BBH-50 or IFEval-50. Detectability of the prompt in the hidden state is therefore not evidence of an effect on behaviour, and nothing here concerns psychological stress in LLMs.

## 1. Do supervised representation methods outperform the PCA-style scanner?

**Yes, in all 6 model × task cells, by a large margin.**

- **PCA-style scanner:** near chance on unseen scenarios. Scenario-mean ROC-AUC is 0.508–0.540.
- **Supervised methods:** 0.780–0.987.
- **Paired differences:** Logistic − PCA is +0.248 to +0.470. MLP − PCA is +0.270 to +0.458. Gated − PCA is +0.248 to +0.470. All 18 CIs exclude 0.

The PCA result is not "no signal". For this held-out PCA case, a pressure prompt outranks *its own question's* control often: the paired rate is 0.60–0.86, and the same-question AUC is 0.86 for SmolLM2 · BBH. Across questions, however, the first principal component mainly encodes question identity, so the cross-question AUC is about 0.50. An unsupervised direction is therefore not a usable pressure detector here.

## 2. Does logistic regression or the Standard MLP perform better?

**Logistic regression is at least as good, and better where the evidence is clear.**

| Model · Task | MLP − Logistic | 95% CI | CI excludes 0? |
|---|---:|---|---|
| SmolLM2 · MMLU | −0.041 | [−0.086, +0.004] | No |
| SmolLM2 · BBH | +0.047 | [−0.036, +0.129] | No |
| SmolLM2 · IFEval | −0.098 | [−0.130, −0.045] | Yes |
| Qwen · MMLU | −0.012 | [−0.024, −0.003] | Yes |
| Qwen · BBH | +0.007 | [−0.006, +0.019] | No |
| Qwen · IFEval | −0.081 | [−0.130, −0.015] | Yes |

- **Significant cells:** the CI excludes 0 in 3 cells, and in all of them the MLP is worse.
- **BBH:** in both models the MLP beats logistic regression in 10 of 10 seeds, but the question-bootstrap CI includes 0. With 10 BBH test questions this is not evidence of an advantage.
- **Training behaviour:** the MLP also varies across seeds (between-seed SD 0.002–0.032), and on Qwen MMLU and BBH it often trains to the 120-epoch limit.

## 3. Does the Gated Residual V2 improve over plain logistic regression?

**No.**

- **Size of the difference:** the Gated − Logistic difference is below 0.002 AUC in every cell. The largest is Qwen · BBH at +0.0016 [−0.0014, +0.0049]. No in-task CI excludes 0.
- **Why it stays tied:** the model starts exactly at the logistic score; this exact-equality check at initialisation passed in all 720 Gated runs.
  - The gate opens only slightly: the mean gate is 0.076–0.24, against 0.076 at initialisation.
  - The correction is tiny relative to the linear score. The mean |correction| is 0.0001–0.16, against mean |linear score| 3.3–6.2.
  - The correction changes the score's sign in at most 270 of 52,800 Qwen MMLU test scores, and 0 of 52,800 for SmolLM2 MMLU.
- **Early stopping:** it frequently stops within 1–3 epochs. The exception is Qwen MMLU and BBH, where the gate opens further, still without a measurable AUC gain.
- **Conclusion:** the gate does not contribute an improvement on this benchmark. The architecture behaves as a slightly perturbed logistic regression. This matches the earlier `gated_residual_v1` and `gated_residual_v2` IFEval-only experiments.

Gated − MLP differences simply mirror MLP − Logistic.

## 4. Do the scanners generalise to unseen pressure scenarios?

**Within a task, the supervised scanners do, with clear variation across scenarios.** Every test uses a held-out scenario, and its matched control, on held-out questions.

Per-scenario logistic AUC:

| Model | Task | Range |
|---|---|---|
| SmolLM2 | MMLU | 0.72–0.88 |
| SmolLM2 | BBH | 0.73–0.83 |
| SmolLM2 | IFEval | 0.84–0.95 |
| Qwen | MMLU | 0.95–1.00 |
| Qwen | BBH | 0.88–1.00 |
| Qwen | IFEval | 0.86–1.00 |

- **Hardest held-out scenarios:** SCT-C, JDC-A and SCT-A. Their logistic AUC averaged over model × task is 0.84–0.89; the easiest scenarios reach 0.93–0.94.
- **By model:** Qwen2.5-3B representations separate pressure from control much better than SmolLM2-1.7B: logistic 0.946–0.986, against 0.785–0.919.

## 5. Do the scanners transfer across tasks?

**Only partially.** Frozen source scanners evaluated on another task's test questions, with the scenario hold-out kept, drop substantially:

| Model | Logistic, in-task | Logistic, cross-task | Best cross-task pair |
|---|---:|---:|---|
| SmolLM2 | 0.785–0.919 | 0.55–0.65 | — |
| Qwen | 0.946–0.986 | 0.62–0.83 | MMLU → BBH, 0.831 |

- **PCA:** stays near chance in transfer (0.43–0.62).
- **Method differences:** they are small and inconsistent in transfer. Of the pre-specified MLP − Logistic comparisons, 3 of 12 cross-task CIs exclude 0, two favouring logistic regression and one favouring the MLP.
- **Conclusion:** the detected direction is partly task-specific. The task context, meaning the prompt format and question type, shifts the representation enough that a scanner fitted on one task is not reliable on another.
- **Scope:** no SmolLM2 ↔ Qwen transfer was attempted, because the representation spaces differ.

## 6. Do they capture anything beyond prompt wording?

**This experiment cannot show that they do, and two results argue for caution.**

**(a) The text-only shortcut baseline is perfect.**
- TF-IDF + logistic regression on the condition text alone, with the same held-out scenarios, reaches ROC-AUC 1.000 in every cell, while never seeing an LLM representation.
- Every representation method is significantly *below* it. Logistic − text is −0.014 to −0.215; all CIs exclude 0.
- Pressure vs matched control is therefore fully separable from the condition wording, even for unseen scenarios, because 99–129 of each held-out scenario's 134–154 n-grams also occur in the training scenarios.
- The representation scanners recover most, but not all, of this textual signal. Nothing here shows that they detect a "pressure state" beyond what the wording already determines.

**(b) The learned direction is not pressure-specific.**
- The two baseline system prompts contain no pressure framing. Even so, the supervised scanners score them above the matched controls:

  | Model | BASE-HELPFUL vs control | BASE-STEP vs control |
  |---|---:|---:|
  | Qwen, logistic | 0.94–1.00 | 0.96–1.00 |
  | SmolLM2, logistic | 0.70–0.78 | 0.70–0.82 |

- For Qwen, pressure contexts score *below* BASE-STEP: pressure-vs-BASE-STEP AUC is 0.013 on MMLU, 0.23 on BBH and 0.26 on IFEval.
- So, at least for Qwen, the scanner separates "matched-control text" from other system texts, rather than ranking pressure above every non-pressure prompt.
- The matched controls were designed to match their scenario, so this may reflect a shared control template rather than pressure itself.
- Any use of these scanners as pressure detectors would need negatives beyond the matched controls.

**Designed-level ranking is weak.**
- Supervised level concordance is 0.55–0.75, where 0.5 means no ordering. Detection is therefore much stronger than level ranking.
- Excluding level 1 (reassurance) changes AUC by at most 0.003.

## 7. Are the results stable across seeds?

- **Gated V2:** essentially seed-invariant. Between-seed SD ≤ 0.002, because it stays at the deterministic logistic solution.
- **Standard MLP:** between-seed SD 0.002 (Qwen MMLU) to 0.032 (SmolLM2 IFEval). This is small relative to the gaps from PCA, but comparable to some MLP − Logistic differences.
- **Deterministic methods:** PCA, logistic regression and the text baseline are deterministic given the split.
- **Not covered:** seed variation is not sampling uncertainty. The question bootstrap captures the latter. Split-to-split variation was not studied, because there is a single pre-registered split per task.

## 8. Which conclusions are supported?

**Supported:**
- Pressure-framed V5.1.1 contexts are linearly detectable from a mid-depth final-token hidden state in both models, on unseen questions and unseen scenarios within a task. Supervised scanners reach AUC 0.78–0.99 (Qwen > SmolLM2).
- Supervised methods clearly outperform the PCA-style scanner, which is near chance across questions.
- Neither the Standard MLP nor the Gated Residual V2 improves on L2-regularised logistic regression. The MLP is significantly worse in 3 of 6 cells; the Gated model equals logistic regression to within 0.002 AUC.
- Cross-task transfer is partial and well below in-task performance.

**Not supported:**
- That the scanners detect stress, a pressure state or anything beyond the prompt wording. A text-only model is perfect, and baseline prompts without pressure are scored as "pressure-like".
- That detectability implies a behavioural effect. The benchmark found no reliable behavioural effect.
- That the gated architecture adds value, or any novelty claim for it.
- Strong claims about BBH and IFEval. Each has 10 test questions, and IFEval is development-stage. Absolute-AUC bootstrap intervals for these tasks are shifted upward; see the CI caveat in `RESULTS.md`.

## Execution notes affecting the record (no effect on the scientific protocol)

- **Branch sanity check:** one fold (SmolLM2 / BBH / COR-B) failed it. The deviation between the float32 torch logistic branch and sklearn's float64 score was 1.049e-5, against an absolute tolerance of 1e-5. The check was given an additional relative bound (1e-6 × max|score|), and only that fold was rerun. See `REPRODUCIBILITY.md`.
- **Scanner start delay:** the scanner started about 10.4 h after extraction finished, because of a process-name-matching wait in the operator's monitoring, which `REPRODUCIBILITY.md` describes. Features and protocol were unaffected.
