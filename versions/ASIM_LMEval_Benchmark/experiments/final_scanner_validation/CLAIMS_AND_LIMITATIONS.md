# Claims and limitations

Each claim was evaluated with pre-specified rules in `run_final_validation.py` (corrected primary interval `jackknife_t`; a comparison counts as significant only if its primary 95% CI excludes 0 and the three corrected procedures agree).

## Claim A: The Standard MLP outperforms the original single-component PCA-style scanner in detecting pressure-framed prompts on held-out questions and scenarios.

**Supported.** The corrected, question-clustered paired intervals exclude zero in every model/task cell under all three corrected procedures, the MLP wins every held-out scenario fold for every seed, and excluding the reassurance level changes nothing. The comparison is on the same frozen representations and identical test sets, so it is a fair test of the two read-outs. The claim is restricted to detection of the prompt framing.

*Evidence:* MLP - PCA(1) is positive with the corrected 95% CI excluding 0 in 6/6 model/task cells (differences +0.270 to +0.458); the MLP wins all 12 held-out scenarios in every cell (tie band ±0.01); unchanged when level 1 is excluded (6/6). The CI-excludes-0 conclusion differs between the original and the corrected procedure in 0/6 cells.

## Claim B: The Standard MLP outperforms competitive supervised PCA and full-dimensional linear classifiers.

**Unsupported.** The MLP is significantly better than plain L2-regularised logistic regression on the same 2,048-dimensional state in 0/6 cells and significantly worse in 3/6; against the validation-selected PCA(k)+LR it is significantly better in 2/6 cells (where 50 components are still too few) and worse in 1/6. A simpler supervised method (full logistic regression) is never significantly worse than the MLP, so no architectural advantage of the MLP can be claimed.

*Evidence:* MLP vs full logistic regression: significantly better in 0/6 cells, significantly worse in 3/6 (differences -0.098 to +0.047). MLP vs validation-selected PCA(k)+LR: significantly better in 2/6, worse in 1/6 (differences -0.087 to +0.220).

## Claim C: The Standard MLP provides better generalisation than PCA.

**Partially supported.** Generalisation to new questions and to unseen pressure scenarios of the same benchmark is strongly supported. Transfer of a frozen scanner to a different benchmark is weak for every method (large AUC losses relative to target-trained scanners); the MLP still ranks above PCA in most transfer pairs, but this is a statement about PCA failing, not about the MLP transferring well, and the MLP is not consistently better than logistic regression in transfer (significantly better in 1/12 pairs, worse in 1/12).

*Evidence:* Held-out questions and held-out scenarios within a task: see Claim A (supported). Cross-task transfer (frozen scanners, 12 source/target pairs): MLP - PCA significantly positive in 10/12 and negative in 0/12; the MLP loses 0.190 to 0.327 AUC relative to a scanner trained on the target task (cross-task MLP AUC 0.539-0.741).

## Claim D: The MLP detects something beyond obvious prompt-text differences.

**Unsupported.** The condition text alone is a perfect classifier on the same held-out scenarios, and even text length alone is competitive with the SmolLM2 scanners. Pressure and control prompts differ systematically in sentence templates, and supervised scanners score non-pressure baseline prompts as more 'pressure-like' than the matched controls. The design therefore cannot show that the hidden-state scanners capture anything beyond prompt wording; this claim is unsupported (not refuted, but untestable with these controls).

*Evidence:* A TF-IDF classifier on the condition text alone reaches AUC 1.000-1.000 on the same held-out scenarios; the MLP is significantly below it in 3/6 cells. Length-only baselines reach 0.858-0.858 (characters/words) and 0.499-0.510 (context tokens). Because the condition wording alone separates the classes perfectly, this design cannot show that hidden states carry information beyond the prompt text.

## Claim E: The Gated Residual improves over the ordinary linear classifier.

**Unsupported.** The gated model reproduces logistic regression to within 0.002 AUC in every cell, reorders at most 0.3% of pressure/control comparisons, leaves the paired ranking unchanged and does not improve transfer. Its gate barely opens in four of six cells. It is a slightly perturbed linear classifier, not an improvement.

*Evidence:* Gated - logistic regression: |difference| <= 0.0016 AUC; CI excludes 0 with Gated better in 0/6 cells; gate opens from 0.076 to a mean of 0.076-0.240; at most 0.0031 of pressure/control comparisons are reordered relative to logistic regression.

## Strongest supported contribution

A leakage-audited, question- and scenario-disjoint evaluation shows that supervised linear read-outs of a mid-depth final-token hidden state detect pressure-framed system prompts in two instruction-tuned LLMs on unseen scenarios and unseen questions (logistic regression AUC 0.785–0.986), whereas the unsupervised single-component PCA scanner is at chance (0.508–0.540); the difference (+0.25 to +0.47) is robust to a corrected clustered bootstrap, all seeds, and the exclusion of reassurance prompts.

## Most important negative result

Neither nonlinearity nor the gated architecture helps: the Standard MLP is never significantly better than logistic regression (significantly worse in 3/6 cells), and Gated Residual V2 is numerically identical to logistic regression. The original PCA-style scanner does not detect pressure framing on unseen scenarios at all.

## Most important limitation

The pressure/control distinction is fully determined by the prompt wording: a text-only classifier reaches AUC 1.000 and text length alone 0.858, because pressure and control prompts use different sentence templates; supervised scanners also flag non-pressure baseline prompts. The scanners therefore detect prompt framing, not a demonstrated internal stress or pressure variable. Further limits: 10 test questions for BBH and IFEval (IFEval test questions were seen in earlier exploratory work), two small models, one layer per model, and no reliable behavioural effect of these prompts in the underlying benchmark.

## Contribution paragraph (publication-ready)

We evaluate whether the framing of a system prompt as high-pressure can be read out of an instruction-tuned language model's hidden state, using a protocol designed to rule out the usual shortcuts: question-disjoint train/validation/test splits, leave-one-scenario-out evaluation over twelve pressure scenarios, matched neutral controls, ten training seeds, an independent integrity audit, and a question-clustered bootstrap corrected for the within-question pairs of the pooled AUC. Across two models (SmolLM2-1.7B, Qwen2.5-3B) and three task families, supervised linear probes on the final-token state reach held-out-scenario AUCs of 0.78–0.99, while a single-component PCA scanner remains at chance. A nonlinear MLP and a linear-anchored gated residual network do not improve on logistic regression, probes transfer only partially across tasks, and a text-only baseline on the prompt wording is already perfect. The contribution is therefore methodological: a careful, negative-control-aware benchmark showing that supervised linear read-out — not unsupervised PCA and not added architectural complexity — is what recovers prompt-framing information, together with explicit evidence that this information coincides with lexical template differences rather than a pressure-specific internal state.

## Abstract (university project report)

Can a language model's hidden state reveal that it has been placed under a pressure-framed instruction? We built the Adaptive Stress Injection Machine (ASIM) benchmark — 120 pressure prompts in 12 scenarios with matched neutral controls — and extracted 80,400 final-token hidden states from SmolLM2-1.7B-Instruct and Qwen2.5-3B-Instruct on MMLU, BBH and IFEval items. Scanners were trained on 11 scenarios and tested on the held-out scenario with unseen questions. A one-component PCA scanner performed at chance (AUC 0.51–0.54), whereas supervised scanners detected pressure framing well (logistic regression 0.78–0.99; MLP 0.78–0.97); the advantage over PCA (+0.27 to +0.46 for the MLP) was significant in all six model/task combinations after correcting the clustered bootstrap. A nonlinear MLP and a gated residual variant gave no gain over logistic regression, cross-task transfer was weak (MLP AUC 0.54–0.74), and a classifier on the prompt text alone was perfect. We conclude that hidden states linearly encode the framing of the prompt, but the evidence does not support a pressure-specific internal variable or any behavioural effect.
