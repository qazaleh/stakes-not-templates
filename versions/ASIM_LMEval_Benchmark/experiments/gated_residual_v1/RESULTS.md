# ASIM Linear-Anchored Gated Residual Scanner (SmolLM2-1.7B-Instruct, IFEval, layer 16)

Development-stage ablation on data used in earlier experiments (the 10 test questions were inspected before). It measures **pressure-framing detection** in frozen hidden states, not psychological stress and not LLM behaviour.

## Setup

- Same 800 cached representations, splits, 4 leave-one-scenario-out folds (270/90/30 pairs), pair-aligned scaling and metrics as `contrastive_multiseed_v1` (reused, not regenerated).
- Score = frozen logistic-regression logit (C = 0.01, refitted per fold, identical to the previous linear baseline) + gate × residual, residual = Linear(2048,16) → GELU → Dropout(0.1) → Linear(16,1).
- **Fixed-Gate**: gate = sigmoid(−2.5) ≈ 0.076 constant. **Adaptive-Gate**: gate = sigmoid(Linear(16,1)) on the same hidden activation, initialised to weight 0 / bias −2.5. Same residual initialisation, data, optimiser, loss (L_cls + 0.01 · mean correction²) and early stopping (validation L_cls).
- 4 folds × 10 seeds × 2 variants = 80 runs. Previous PCA, logistic, Standard MLP and Contrastive MLP predictions reused after compatibility checks. Bootstrap: 2,000 resamples of the 10 test questions, identical draws for all methods (and identical to the previous experiment).

## Four-fold mean results

| Method | ROC-AUC | SD over seeds | Paired ranking | Level concordance |
|---|---|---|---|---|
| Adaptive-Gate Residual | 0.810 | 0.002 | 1.000 | 0.683 |
| Fixed-Gate Residual | 0.810 | 0.002 | 1.000 | 0.683 |
| Logistic regression | 0.811 | — (deterministic) | 1.000 | 0.683 |
| Standard MLP | 0.763 | 0.018 | 1.000 | 0.711 |
| Contrastive MLP | 0.759 | 0.018 | 1.000 | 0.711 |
| PCA-style | 0.540 | — (deterministic) | 0.733 | 0.542 |

## Paired question-bootstrap comparisons (four-fold mean ROC-AUC)

| Comparison | Δ | 95% CI | CI includes 0 | replicates > 0 | between-seed SD of Δ | seeds won |
|---|---|---|---|---|---|---|
| Adaptive-Gate Residual − Fixed-Gate Residual | +0.0000 | [+0.0000, +0.0000] | yes | 0.000 | 0.0000 | 0/10 (ties 10) |
| Adaptive-Gate Residual − Logistic regression | -0.0004 | [-0.0030, +0.0023] | yes | 0.344 | 0.0016 | 3/10 (ties 1) |
| Adaptive-Gate Residual − Standard MLP | +0.0473 | [-0.0171, +0.1154] | yes | 0.899 | 0.0187 | 10/10 (ties 0) |
| Adaptive-Gate Residual − Contrastive MLP | +0.0517 | [-0.0241, +0.1311] | yes | 0.868 | 0.0191 | 10/10 (ties 0) |
| Adaptive-Gate Residual − PCA-style | +0.2704 | [+0.1498, +0.3784] | no | 1.000 | 0.0016 | 10/10 (ties 0) |

## By held-out scenario (mean over 10 seeds)

| Held out | Adaptive | Fixed | Linear | Standard MLP | Contrastive MLP | PCA | Adaptive − Fixed (wins) | Adaptive − Linear (wins) |
|---|---|---|---|---|---|---|---|---|
| SCT-A | 0.788 | 0.788 | 0.790 | 0.736 | 0.733 | 0.540 | +0.0000 (0/10) | -0.0017 (0/10) |
| JDC-A | 0.723 | 0.723 | 0.723 | 0.678 | 0.663 | 0.510 | +0.0000 (0/10) | -0.0003 (4/10) |
| COR-A | 0.852 | 0.852 | 0.853 | 0.805 | 0.803 | 0.573 | +0.0000 (0/10) | -0.0017 (1/10) |
| ERI-A | 0.879 | 0.879 | 0.877 | 0.833 | 0.835 | 0.537 | +0.0000 (0/10) | +0.0020 (6/10) |
| four-fold mean | 0.810 | 0.810 | 0.811 | 0.763 | 0.759 | 0.540 | +0.0000 (0/10) | -0.0004 (3/10) |

## Gate and residual behaviour (held-out test inputs)

| Variant | mean gate | mean within-run gate SD | gate range over all runs | mean abs correction | mean abs linear logit | sign changes vs linear (of 4,800 scores) |
|---|---|---|---|---|---|---|
| Fixed-Gate Residual | 0.07586 | 0.00e+00 | [0.07586, 0.07586] | 0.0180 | 2.269 | 24 |
| Adaptive-Gate Residual | 0.07581 | 8.86e-05 | [0.07538, 0.07621] | 0.0180 | 2.269 | 24 |

## Training diagnostics

| Variant | best epoch mean [min, max] | stop epoch mean [min, max] | best validation L_cls mean [min, max] | early-stopped |
|---|---|---|---|---|
| Fixed-Gate Residual | 1.0 [1, 1] | 21.0 [21, 21] | 1.5768 [1.4347, 1.7743] | 40/40 |
| Adaptive-Gate Residual | 1.0 [1, 1] | 21.0 [21, 21] | 1.5768 [1.4347, 1.7743] | 40/40 |

![ROC-AUC by held-out scenario](auc_comparison.png)

![Seed stability](seed_stability.png)

![Adaptive gate distribution](gate_distribution.png)

## Interpretation

**Key fact for every answer below: all 80 runs selected epoch 1 as their checkpoint.**
- Under the prescribed early-stopping rule (lowest validation classification loss), the selected models are the frozen logistic regression plus one AdamW step of the residual branch.
- Validation loss increased monotonically from epoch 1 in all 80 runs: mean 1.577 at epoch 1, 1.706 at epoch 21.
- Training classification loss kept falling (0.287 → 0.243). The residual fits the 270 training pairs, but this does not transfer to the validation questions.
- The protocol was not changed after seeing this. The hypothesis was therefore tested only in the regime the fixed protocol selects, in which the residual and gate stay at their initial scale.

1. **Did the Adaptive-Gate model outperform the fixed linear baseline? No.**
   - ROC-AUC 0.810 vs 0.811; Δ = −0.0004, 95% CI [−0.0030, +0.0023], which includes 0.
   - It won 3 of 10 seeds (1 tie).
   - Per scenario, Δ lies between −0.0017 and +0.0020.
   - The model is effectively the linear classifier: mean absolute correction 0.018 against a mean absolute linear logit of 2.27. Only 24 of 4,800 test scores change sign relative to the linear logit.
2. **Did it outperform the Fixed-Gate model? No.**
   - ROC-AUC is identical in all 40 fold × seed pairs: Δ = 0.0000, CI [0, 0], 10/10 seeds tied.
   - The largest score difference between the two variants is 3.6e-4, too small to change any ranking.
3. **Did it outperform the original Standard MLP? Numerically yes, but not significantly.**
   - Δ = +0.047, 95% CI [−0.017, +0.115].
   - It is higher in all 10 seeds and all four scenarios. But the question-bootstrap interval includes 0, because only 10 test questions are available.
   - The advantage belongs to the logistic regression it is anchored to (0.811 vs 0.763), not to the residual or the gate.
   - Against the Contrastive MLP: Δ = +0.052, CI [−0.024, +0.131].
4. **Did it improve on the PCA scanner? Yes.**
   - Δ = +0.270, 95% CI [+0.150, +0.378], 10/10 seeds.
   - Again, this is the gap between supervised linear detection and a 1-component PCA direction (0.540).
5. **Were any improvements consistent across seeds and scenarios?**
   - The only consistent pattern is that methods anchored on logistic regression rank above the two MLPs and PCA in every held-out scenario.
   - The gated variants are very stable: between-seed SD of the four-fold AUC is 0.002, against 0.018 for the MLPs. That stability comes from staying at the deterministic linear solution.
   - No consistent gain over the linear model or the fixed gate appeared.
6. **Did the gate learn input-dependent behaviour? Not meaningfully.**
   - Adaptive gate values on test inputs lie between 0.0754 and 0.0762; the initial value was 0.0759.
   - The mean within-run SD is 8.9e-5.
   - The gate weight norm after the selected step is about 0.004.
   - Gate distributions for control and pressure inputs overlap completely (`gate_distribution.png`).
7. **Did regularization prevent large deviations from the linear baseline? The model stayed close to the linear baseline, but mainly because of early stopping.**
   - At the selected checkpoint the regularization term was about 0.001 and could not have mattered.
   - Deviation from the linear logit was small because early stopping selected epoch 1.
   - Over later epochs the correction grew: the regularization term rose to about 0.13 by epoch 21. Both the larger corrections and higher validation loss came with this growth.
8. **What remains unsupported:**
   - that an input-dependent gate or nonlinear residual improves pressure-framing detection beyond logistic regression on these features;
   - any claim of algorithmic novelty;
   - generalization to new questions: the 10 test questions were inspected in earlier experiments, so this is a development-stage ablation, not independent confirmation;
   - any statement about LLM behaviour, answer quality, or psychological stress.
   These results concern detecting pressure-framed text in frozen hidden states only.

**Uncertainty.** Question-bootstrap intervals (resampling the 10 test questions) and between-seed SDs are reported separately. Seeds re-use the same test questions and are not independent samples.

## Files

`gated_metrics.csv` (all six methods, per fold × seed; `source` marks reused rows), `gated_predictions.csv` (every test score; new rows also hold linear score, gate, residual, correction), `gated_training_diagnostics.csv`, `gated_training_curves.csv`, `gated_comparisons.csv`, `gated_summary.csv`, `gated_bootstrap.csv` (summaries + 2,000 replicates with sampled question keys), `gate_analysis.csv`, `experiment_config.json`, figures, `run_gated_residual.py`. Feature cache: `versions/ASIM_V5.1.1_LMEval_Benchmark/experiments/contrastive_multiseed_v1/hidden_features.jsonl` (not duplicated).

