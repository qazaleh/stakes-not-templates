# ASIM — final scanner validation

Re-analysis of the completed `full_scanner_v1` experiment (80,400 frozen final-token hidden states; SmolLM2-1.7B `hidden_states[16]`, Qwen2.5-3B `hidden_states[24]`; MMLU-200, BBH-50, IFEval-50; 12 leave-one-scenario-out folds × question-disjoint 60/20/20 splits; 10 neural seeds). No LLM inference, no feature extraction and no neural retraining were performed; the only new fits are StandardScaler / PCA / logistic regression on the cached features.

**Scope.** Everything here concerns *detection of pressure-framed prompts in hidden states*. It says nothing about psychological stress, answer quality or behaviour; the completed benchmark found no reliable behavioural effect of these prompts.

## 1. Experimental setup

- Methods: original PCA-style scanner (StandardScaler + PCA(1), oriented on training data), StandardScaler → PCA(k) → logistic regression (k ∈ [1, 2, 5, 10, 20, 50] and validation-selected k), full logistic regression (C = 0.01), Standard MLP (2048→64→1), Gated Residual V2, text-only TF-IDF, two length-only baselines.
- Primary metric: ROC-AUC of pressure vs the held-out scenario's matched control on test questions, per scenario, then averaged over the 12 scenarios (neural: then over seeds).
- Uncertainty: corrected question-clustered paired procedures (BOOTSTRAP_VALIDATION.md); primary interval `jackknife_t`; corrected bootstrap 5,000 replicates, seed 20261128. Test questions: MMLU 40, BBH 10, IFEval 10 (IFEval test questions were inspected in earlier exploratory work: development-stage evidence).

## 2. Integrity result: PASS

16/16 independent checks passed (INTEGRITY_AUDIT.md): complete hash-verified coverage of 80,400 vectors; splits re-derived; leave-one-scenario-out isolation; train-only preprocessing (the original PCA(1) and logistic-regression test scores are reproduced from training rows only); validation-only early stopping (1,440/1,440 runs); matched controls; seeds; identical test sets; text baseline reproduced without leakage; every saved AUC recomputed from raw predictions.

## 3. Final corrected PCA vs MLP comparison (in-task, levels 1–10)

| Model | Task | PCA(1) | MLP | MLP − PCA(1) | Original CI | Corrected bootstrap CI | Primary CI (jackknife_t) | Conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.511 | 0.780 | +0.270 | [+0.218, +0.323] | [+0.218, +0.328] | [+0.212, +0.327] | a > b |
| SmolLM2-1.7B | BBH-50 | 0.537 | 0.832 | +0.295 | [+0.153, +0.391] | [+0.159, +0.423] | [+0.124, +0.467] | a > b |
| SmolLM2-1.7B | IFEval-50 | 0.536 | 0.821 | +0.285 | [+0.199, +0.358] | [+0.214, +0.358] | [+0.201, +0.370] | a > b |
| Qwen2.5-3B | MMLU-200 | 0.517 | 0.975 | +0.458 | [+0.434, +0.471] | [+0.439, +0.474] | [+0.440, +0.476] | a > b |
| Qwen2.5-3B | BBH-50 | 0.540 | 0.955 | +0.414 | [+0.327, +0.461] | [+0.339, +0.470] | [+0.326, +0.502] | a > b |
| Qwen2.5-3B | IFEval-50 | 0.508 | 0.865 | +0.357 | [+0.240, +0.470] | [+0.237, +0.462] | [+0.204, +0.509] | a > b |

Claim A — **Supported**: MLP - PCA(1) is positive with the corrected 95% CI excluding 0 in 6/6 model/task cells (differences +0.270 to +0.458); the MLP wins all 12 held-out scenarios in every cell (tie band ±0.01); unchanged when level 1 is excluded (6/6). The CI-excludes-0 conclusion differs between the original and the corrected procedure in 0/6 cells.

## 4. Fair supervised PCA comparison

- **Supervision at one dimension adds nothing:** PCA(1)+LR − original PCA(1) = +0.000 to +0.000 (a one-dimensional logistic regression can only choose the sign and scale of the same component).
- **Supervision with more components:** held-out AUC of PCA(k)+LR is highest at k = 50 in every cell; the validation-selected k is 50 in all 72 folds, i.e. the upper end of the pre-specified grid, so the supervised PCA family is still improving at k = 50 and its k → 2,048 limit is the full logistic regression. Validation-selected PCA(k)+LR − PCA(1) = +0.049 to +0.394 (significantly positive in 6/6 cells). The leading principal components carry question/task variance, not pressure: label information is needed to find the pressure direction, and it lies outside the first few components.
- **All 2,048 dimensions (linear):** full logistic regression − validation-selected PCA(k)+LR = +0.010 to +0.261 (significantly positive in 2/6).
- **Nonlinearity:** Standard MLP − full logistic regression = -0.098 to +0.047: significantly better in 0/6 cells, significantly worse in 3/6. Standard MLP − validation-selected PCA(k)+LR = -0.087 to +0.220 (significantly positive in 2/6, negative in 1/6).

**Conclusion.** The MLP's advantage over the original PCA scanner is explained by *supervised label information used across many dimensions of the representation*. A plain linear supervised classifier on the same representation achieves at least as much; there is no evidence that nonlinearity is needed or that the MLP architecture adds anything beyond supervised linear read-out.

## 5. MLP vs logistic regression

| Model | Task | LogReg | MLP | MLP − LogReg [primary CI] | Conclusion | Seeds MLP > LogReg |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.822 | 0.780 | -0.041 [-0.090, +0.007] | inconclusive | 0% |
| SmolLM2-1.7B | BBH-50 | 0.785 | 0.832 | +0.047 [-0.060, +0.155] | inconclusive | 100% |
| SmolLM2-1.7B | IFEval-50 | 0.919 | 0.821 | -0.098 [-0.146, -0.049] | a < b | 0% |
| Qwen2.5-3B | MMLU-200 | 0.986 | 0.975 | -0.012 [-0.023, -0.001] | a < b | 0% |
| Qwen2.5-3B | BBH-50 | 0.948 | 0.955 | +0.007 [-0.009, +0.023] | inconclusive | 100% |
| Qwen2.5-3B | IFEval-50 | 0.946 | 0.865 | -0.081 [-0.160, -0.001] | a < b | 0% |

Claim B — **Unsupported**: MLP vs full logistic regression: significantly better in 0/6 cells, significantly worse in 3/6 (differences -0.098 to +0.047). MLP vs validation-selected PCA(k)+LR: significantly better in 2/6, worse in 1/6 (differences -0.087 to +0.220).

## 6. Overfitting assessment

Category counts over the six model/task cells: 4 × mixed or insufficient evidence, 2 × evidence of stable generalisation.

- **Training dynamics.** Past the selected epoch, the (dropout-mode) training loss keeps falling while the validation loss rises in 23%–100% of runs per cell: the classical overfitting signature appears in training. Early stopping on question-disjoint validation data selects the checkpoint before this divergence, and every saved prediction comes from that checkpoint.
- **Gap at the selected checkpoint.** The MLP's median validation/training loss ratio is 1.13–11.51; the full logistic regression's ratio on the same rows is 4.67–29.58. The logistic regression nearly separates the training rows (very small training loss) and is over-confident on validation rows, so its loss ratio is large even where its held-out AUC is better; loss gaps therefore do not rank the two models' held-out discrimination. (The MLP's training loss includes dropout, which inflates it.)
- **Seed stability.** Between-seed SD of the MLP's scenario-mean test AUC is 0.002–0.032 (largest for SmolLM2 · IFEval, whose best epochs are 3–5).
- **Relation to held-out AUC.** Across the 120 runs of a cell, Spearman ρ between test AUC and the best epoch is -0.38 to +0.40, and between test AUC and the selected validation loss -0.25 to +0.74; runs within a cell share data, so these are descriptive only.

**Answer.** Overfitting is not a plausible explanation for the MLP's improvement over PCA. Overfitting lowers performance on data that were not used for fitting, and the MLP − PCA(1) differences (+0.27 to +0.46) are measured on test questions of a held-out scenario that never entered training, scaling, early stopping or selection (integrity I2–I5, I13); only leakage could manufacture such an improvement, and none was found. The improvement is also present in every one of the 72 held-out scenario folds and for every seed. Overfitting may contribute to the MLP doing *worse than plain logistic regression* in three cells, but the training-dynamics evidence for that is mixed (category column above), so it is not asserted.

## 7. Shortcut assessment

- **The task is inherently easy from the condition wording alone.** A bag-of-n-grams classifier trained on 11 scenarios ranks every pressure text of an unseen scenario above its matched control (AUC 1.000 in all cells). The reason is structural: each pressure text keeps its control's first sentence but replaces the control's neutral logistics sentences (e.g. 'Each question arrives as a separate message' / 'is presented in a separate message'; the word 'each' occurs in the control and in none of the ten levels in 12/12 scenarios) by consequence / preparation-support / expectation sentences. Level 1 (reassurance) uses the same pressure slots with positive wording, which is why it is detected as 'pressure'.
- **Length is a strong secondary cue.** Pressure texts are on average shorter than their controls (203 vs 214 characters); a length-only classifier (characters + words, fitted on the training scenarios) reaches AUC 0.858 on held-out scenarios, characters alone 0.804. The SmolLM2 MLP does not exceed this length-only baseline (MLP − length-only significantly positive in 0/3 SmolLM2 cells, negative in 1/3); the Qwen MLP does (2/3). Context token counts (which include the question) give 0.499–0.510, because question length dominates comparisons across questions.
- **Hidden-state scanners vs text.** No representation method reaches the text-only baseline; the supervised scanners recover most of the template signal from the final-token state. Supervised scanners also score the two baseline prompts (no pressure framing) above the matched controls (Qwen logistic regression AUC ≈ 0.94–1.00), consistent with a 'not-the-control-template' direction rather than a pressure-specific one.
- **What this does not imply.** It does not invalidate the empirical MLP-vs-PCA comparison: both read out the same frozen representations on the same test sets, and the comparison concerns which read-out recovers the available information. Conversely, high hidden-state detectability is not evidence of an internal psychological stress variable.

Claim D — **Unsupported**: A TF-IDF classifier on the condition text alone reaches AUC 1.000-1.000 on the same held-out scenarios; the MLP is significantly below it in 3/6 cells. Length-only baselines reach 0.858-0.858 (characters/words) and 0.499-0.510 (context tokens). Because the condition wording alone separates the classes perfectly, this design cannot show that hidden states carry information beyond the prompt text.

## 8. Scenario generalisation

| Model | Task | Scenarios MLP wins / tie / PCA wins | MLP − PCA range | Fold×seed runs MLP > PCA |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 12/0/0 | +0.180 to +0.327 | 100% |
| SmolLM2-1.7B | BBH-50 | 12/0/0 | +0.260 to +0.361 | 100% |
| SmolLM2-1.7B | IFEval-50 | 12/0/0 | +0.223 to +0.358 | 100% |
| Qwen2.5-3B | MMLU-200 | 12/0/0 | +0.413 to +0.493 | 100% |
| Qwen2.5-3B | BBH-50 | 12/0/0 | +0.369 to +0.448 | 100% |
| Qwen2.5-3B | IFEval-50 | 12/0/0 | +0.192 to +0.449 | 100% |

## 9. Cross-task generalisation

| Model | Source → target | PCA(1) | LogReg | MLP | Gated | MLP degradation vs target-trained | MLP − PCA(1) [primary CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | mmlu → bbh | 0.504 | 0.650 | 0.638 | 0.650 | -0.194 | +0.133 [+0.040, +0.227] |
| SmolLM2-1.7B | mmlu → ifeval | 0.505 | 0.573 | 0.584 | 0.573 | -0.237 | +0.079 [-0.006, +0.164] |
| SmolLM2-1.7B | bbh → mmlu | 0.536 | 0.606 | 0.589 | 0.606 | -0.191 | +0.053 [+0.023, +0.083] |
| SmolLM2-1.7B | bbh → ifeval | 0.431 | 0.633 | 0.632 | 0.633 | -0.190 | +0.200 [+0.115, +0.286] |
| SmolLM2-1.7B | ifeval → mmlu | 0.504 | 0.552 | 0.539 | 0.552 | -0.241 | +0.035 [+0.029, +0.041] |
| SmolLM2-1.7B | ifeval → bbh | 0.487 | 0.611 | 0.584 | 0.611 | -0.248 | +0.097 [+0.065, +0.130] |
| Qwen2.5-3B | mmlu → bbh | 0.569 | 0.831 | 0.741 | 0.831 | -0.213 | +0.172 [+0.029, +0.316] |
| Qwen2.5-3B | mmlu → ifeval | 0.517 | 0.645 | 0.638 | 0.646 | -0.227 | +0.121 [+0.017, +0.226] |
| Qwen2.5-3B | bbh → mmlu | 0.481 | 0.703 | 0.689 | 0.702 | -0.286 | +0.208 [+0.170, +0.246] |
| Qwen2.5-3B | bbh → ifeval | 0.503 | 0.631 | 0.609 | 0.631 | -0.256 | +0.106 [+0.030, +0.182] |
| Qwen2.5-3B | ifeval → mmlu | 0.526 | 0.619 | 0.648 | 0.619 | -0.327 | +0.122 [+0.084, +0.160] |
| Qwen2.5-3B | ifeval → bbh | 0.618 | 0.658 | 0.670 | 0.658 | -0.285 | +0.052 [-0.088, +0.192] |

Claim C — **Partially supported**: Held-out questions and held-out scenarios within a task: see Claim A (supported). Cross-task transfer (frozen scanners, 12 source/target pairs): MLP - PCA significantly positive in 10/12 and negative in 0/12; the MLP loses 0.190 to 0.327 AUC relative to a scanner trained on the target task (cross-task MLP AUC 0.539-0.741).

## 10. Gated Residual findings

| Model | Task | Gated − LogReg [primary CI] | Paired rank rate Gated / LogReg | Comparisons reordered | Gate mean (init) | Mean |correction| / mean |linear score| | Sign changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | +0.0000 [-0.0000, +0.0000] | 1.0000 / 1.0000 | 0.0000 | 0.076 (0.076) | 0.0003 / 6.16 | 0 of 52,800 |
| SmolLM2-1.7B | BBH-50 | -0.0000 [-0.0000, +0.0000] | 1.0000 / 1.0000 | 0.0000 | 0.076 (0.076) | 0.0001 / 5.01 | 0 of 13,200 |
| SmolLM2-1.7B | IFEval-50 | +0.0001 [-0.0001, +0.0003] | 1.0000 / 1.0000 | 0.0001 | 0.080 (0.076) | 0.0031 / 3.84 | 1 of 13,200 |
| Qwen2.5-3B | MMLU-200 | +0.0001 [-0.0004, +0.0007] | 1.0000 / 1.0000 | 0.0007 | 0.145 (0.076) | 0.0921 / 5.94 | 270 of 52,800 |
| Qwen2.5-3B | BBH-50 | +0.0016 [-0.0034, +0.0066] | 1.0000 / 1.0000 | 0.0031 | 0.240 (0.076) | 0.1595 / 3.38 | 52 of 13,200 |
| Qwen2.5-3B | IFEval-50 | -0.0000 [-0.0001, +0.0000] | 1.0000 / 1.0000 | 0.0001 | 0.080 (0.076) | 0.0046 / 3.29 | 3 of 13,200 |

Claim E — **Unsupported**: Gated - logistic regression: |difference| <= 0.0016 AUC; CI excludes 0 with Gated better in 0/6 cells; gate opens from 0.076 to a mean of 0.076-0.240; at most 0.0031 of pressure/control comparisons are reordered relative to logistic regression. Conclusion: Gated Residual V2 is numerically a slightly perturbed logistic regression; it does not improve ROC-AUC, paired ranking or cross-scenario/cross-task generalisation, and it should not be presented as an architectural improvement.

## 11. Final conclusion

1. **Supervised read-outs beat the PCA scanner — robustly.** On unseen questions of unseen scenarios, the Standard MLP exceeds the original PCA(1) scanner by +0.270 to +0.458 AUC (significant in 6/6 cells under every corrected procedure; better in 72/72 held-out scenario folds). This survives the bootstrap correction, the level-1 exclusion, every seed, and the integrity audit; it is not explained by overfitting or leakage.
2. **But the MLP is not the reason.** The gain comes from supervision across many dimensions: PCA(1)+LR gains nothing, PCA(k)+LR is best at k = 50 (the top of the grid), and plain logistic regression on all 2,048 dimensions is at least as good as the MLP (MLP significantly better in 0/6 cells, significantly worse in 3/6). Gated Residual V2 equals logistic regression (|Δ| ≤ 0.0016).
3. **The detected signal is the prompt template.** The condition text alone separates pressure from control perfectly (TF-IDF AUC 1.000) and text length alone reaches 0.858; supervised scanners also rate non-pressure baseline prompts above the matched controls. The experiment therefore shows that hidden states encode the prompt-framing distinction, not that they encode a pressure- or stress-specific variable.
4. **Generalisation is within-task.** Frozen scanners transfer poorly to other benchmarks (MLP AUC 0.539–0.741, 0.190–0.327 below target-trained scanners), although still above PCA in most pairs.
5. **No behavioural claim.** Detectability says nothing about answer quality; the completed benchmark found no reliable behavioural effect of these prompts.

## Definitive results table (in-task, held-out scenarios and questions, levels 1–10)

| Model | Task | Original PCA(1) | Val-selected PCA(k)+LR | Full logistic | Standard MLP | Gated V2 | Text-only | MLP − PCA(1) | MLP − best sup. PCA | MLP − PCA(1) 95% CI (primary) | MLP − PCA(1) 95% CI (corrected bootstrap) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.511 | 0.560 (k: 50-50) | 0.822 | 0.780 | 0.822 | 1.000 | +0.270 | +0.220 | [+0.212, +0.327] | [+0.218, +0.328] |
| SmolLM2-1.7B | BBH-50 | 0.537 | 0.747 (k: 50-50) | 0.785 | 0.832 | 0.785 | 1.000 | +0.295 | +0.085 | [+0.124, +0.467] | [+0.159, +0.423] |
| SmolLM2-1.7B | IFEval-50 | 0.536 | 0.909 (k: 50-50) | 0.919 | 0.821 | 0.919 | 1.000 | +0.285 | -0.087 | [+0.201, +0.370] | [+0.214, +0.358] |
| Qwen2.5-3B | MMLU-200 | 0.517 | 0.897 (k: 50-50) | 0.986 | 0.975 | 0.987 | 1.000 | +0.458 | +0.077 | [+0.440, +0.476] | [+0.439, +0.474] |
| Qwen2.5-3B | BBH-50 | 0.540 | 0.935 (k: 50-50) | 0.948 | 0.955 | 0.949 | 1.000 | +0.414 | +0.020 | [+0.326, +0.502] | [+0.339, +0.470] |
| Qwen2.5-3B | IFEval-50 | 0.508 | 0.882 (k: 50-50) | 0.946 | 0.865 | 0.946 | 1.000 | +0.357 | -0.017 | [+0.204, +0.509] | [+0.237, +0.462] |

Best supervised PCA = validation-selected PCA(k)+LR (k chosen per fold on validation AUC; the range of selected k is shown). Primary CI = `jackknife_t`; the corrected 5,000-replicate bootstrap CI is shown for comparison. Cross-task transfer: section 9.

## Claims

| Claim | Status |
|---|---:|
| A. The Standard MLP outperforms the original single-component PCA-style scanner in detecting pressure-framed prompts on held-out questions and scenarios. | Supported |
| B. The Standard MLP outperforms competitive supervised PCA and full-dimensional linear classifiers. | Unsupported |
| C. The Standard MLP provides better generalisation than PCA. | Partially supported |
| D. The MLP detects something beyond obvious prompt-text differences. | Unsupported |
| E. The Gated Residual improves over the ordinary linear classifier. | Unsupported |

Reports: INTEGRITY_AUDIT.md, BOOTSTRAP_VALIDATION.md, OVERFITTING_ANALYSIS.md, PCA_FAIR_COMPARISON.md, SHORTCUT_ANALYSIS.md, GENERALIZATION_ANALYSIS.md, CLAIMS_AND_LIMITATIONS.md.
