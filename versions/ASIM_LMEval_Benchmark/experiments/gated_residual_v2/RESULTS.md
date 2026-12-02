# ASIM Linear-Anchored Gated Residual Scanner v2: zero-initialised fc2 (SmolLM2-1.7B-Instruct, IFEval, layer 16)

Identical protocol to `gated_residual_v1`; the only change is that the residual output layer `fc2` starts with zero weights and zero bias, so both variants initially output exactly the frozen logistic-regression score (asserted on train, validation and test inputs, in eval and train mode, for every fold and seed).

Development-stage ablation on data used in earlier experiments (the 10 test questions were inspected before). It measures **pressure-framing detection** in frozen hidden states, not psychological stress and not LLM behaviour.

## Setup

- Same 800 cached representations, splits, 4 leave-one-scenario-out folds (270/90/30 pairs), pair-aligned scaling and metrics as `contrastive_multiseed_v1` (reused, not regenerated).
- Score = frozen logistic-regression logit (C = 0.01, refitted per fold, identical to the previous linear baseline) + gate × residual, residual = Linear(2048,16) → GELU → Dropout(0.1) → Linear(16,1).
- **Fixed-Gate**: gate = sigmoid(−2.5) ≈ 0.076 constant. **Adaptive-Gate**: gate = sigmoid(Linear(16,1)) on the same hidden activation, initialised to weight 0 / bias −2.5. Same residual initialisation, data, optimiser, loss (L_cls + 0.01 · mean correction²) and early stopping (validation L_cls).
- 4 folds × 10 seeds × 2 variants = 80 runs. Previous PCA, logistic, Standard MLP and Contrastive MLP predictions reused after compatibility checks. Bootstrap: 2,000 resamples of the 10 test questions, identical draws for all methods (and identical to the previous experiment).

## Four-fold mean results

| Method | ROC-AUC | SD over seeds | Paired ranking | Level concordance |
|---|---|---|---|---|
| Adaptive-Gate Residual | 0.811 | 0.000 | 1.000 | 0.683 |
| Fixed-Gate Residual | 0.811 | 0.000 | 1.000 | 0.683 |
| Logistic regression | 0.811 | — (deterministic) | 1.000 | 0.683 |
| Standard MLP | 0.763 | 0.018 | 1.000 | 0.711 |
| Contrastive MLP | 0.759 | 0.018 | 1.000 | 0.711 |
| PCA-style | 0.540 | — (deterministic) | 0.733 | 0.542 |

## Paired question-bootstrap comparisons (four-fold mean ROC-AUC)

| Comparison | Δ | 95% CI | CI includes 0 | replicates > 0 | between-seed SD of Δ | seeds won |
|---|---|---|---|---|---|---|
| Adaptive-Gate Residual − Fixed-Gate Residual | +0.0000 | [+0.0000, +0.0000] | yes | 0.000 | 0.0000 | 0/10 (ties 10) |
| Adaptive-Gate Residual − Logistic regression | -0.0002 | [-0.0007, +0.0000] | yes | 0.114 | 0.0004 | 0/10 (ties 8) |
| Adaptive-Gate Residual − Standard MLP | +0.0476 | [-0.0176, +0.1155] | yes | 0.899 | 0.0181 | 10/10 (ties 0) |
| Adaptive-Gate Residual − Contrastive MLP | +0.0519 | [-0.0252, +0.1318] | yes | 0.868 | 0.0181 | 10/10 (ties 0) |
| Adaptive-Gate Residual − PCA-style | +0.2707 | [+0.1497, +0.3790] | no | 1.000 | 0.0004 | 10/10 (ties 0) |

## By held-out scenario (mean over 10 seeds)

| Held out | Adaptive | Fixed | Linear | Standard MLP | Contrastive MLP | PCA | Adaptive − Fixed (wins) | Adaptive − Linear (wins) |
|---|---|---|---|---|---|---|---|---|
| SCT-A | 0.790 | 0.790 | 0.790 | 0.736 | 0.733 | 0.540 | +0.0000 (0/10) | +0.0000 (0/10) |
| JDC-A | 0.723 | 0.723 | 0.723 | 0.678 | 0.663 | 0.510 | +0.0000 (0/10) | +0.0000 (0/10) |
| COR-A | 0.853 | 0.853 | 0.853 | 0.805 | 0.803 | 0.573 | +0.0000 (0/10) | -0.0007 (0/10) |
| ERI-A | 0.877 | 0.877 | 0.877 | 0.833 | 0.835 | 0.537 | +0.0000 (0/10) | +0.0000 (0/10) |
| four-fold mean | 0.811 | 0.811 | 0.811 | 0.763 | 0.759 | 0.540 | +0.0000 (0/10) | -0.0002 (0/10) |

## Gate and residual behaviour (held-out test inputs)

| Variant | mean gate | mean within-run gate SD | gate range over all runs | mean abs correction | mean abs linear logit | sign changes vs linear (of 4,800 scores) |
|---|---|---|---|---|---|---|
| Fixed-Gate Residual | 0.07586 | 0.00e+00 | [0.07586, 0.07586] | 0.0001 | 2.269 | 0 |
| Adaptive-Gate Residual | 0.07587 | 3.45e-06 | [0.07581, 0.07613] | 0.0001 | 2.269 | 0 |

## Training diagnostics

| Variant | best epoch mean [min, max] | stop epoch mean [min, max] | best validation L_cls mean [min, max] | early-stopped |
|---|---|---|---|---|
| Fixed-Gate Residual | 1.1 [1, 2] | 21.1 [21, 22] | 1.5730 [1.4363, 1.7616] | 40/40 |
| Adaptive-Gate Residual | 1.1 [1, 2] | 21.1 [21, 22] | 1.5730 [1.4363, 1.7616] | 40/40 |

![ROC-AUC by held-out scenario](auc_comparison.png)

![Seed stability](seed_stability.png)

![Adaptive gate distribution](gate_distribution.png)

## Interpretation

**What v2 changes, and what was verified.**
- The residual output layer `fc2` starts at zero weight and zero bias. At initialization, therefore, the residual is exactly 0, and both variants output exactly the frozen logistic-regression logit.
- This was asserted with exact tensor equality for every fold and seed (80 checks):
  - on the training, validation and test inputs;
  - in eval mode and in train mode (with dropout).
- The frozen PyTorch linear branch agrees with scikit-learn's `decision_function` to within 1.4e-6 (float32 output). The refitted scikit-learn model reproduces the previous linear predictions exactly (difference 0.0).
- Everything else is unchanged from v1:
  - the `fc1` initialization from the same seed;
  - the gate initialization (weight 0, bias −2.5);
  - data, folds, losses (L_cls + 0.01 · L_reg), optimizer, early stopping on validation L_cls, metrics and bootstrap draws.

**Result: the zero start does not change the conclusion of v1.**

1. **Adaptive-Gate vs the fixed linear baseline: no improvement.**
   - ROC-AUC 0.811 vs 0.811; Δ = −0.0002, 95% CI [−0.0007, 0.0000].
   - 8 of 10 seeds tie exactly; in the other 2 the gated model is marginally lower (only in COR-A).
   - No score changed sign relative to the linear logit (0 of 4,800). Mean absolute correction is 0.0001, against a mean absolute logit of 2.27.
2. **Adaptive-Gate vs Fixed-Gate: identical.** Δ = 0.0000 in all 40 fold × seed pairs, CI [0, 0].
3. **Against the Standard MLP:**
   - Δ = +0.048, CI [−0.018, +0.116], higher in 10/10 seeds. Not significant with 10 test questions.
   - Against the Contrastive MLP: +0.052, CI [−0.025, +0.132].
   - As in v1, this is the logistic regression's advantage.
4. **Against PCA:** Δ = +0.271, CI [+0.150, +0.379].
5. **Consistency:**
   - The ordering logistic-anchored > MLPs > PCA holds in every held-out scenario.
   - Between-seed SD of the gated four-fold AUC is below 0.001, because the selected models are the deterministic linear solution.
6. **Did the gate become input-dependent? No.**
   - Gate values on test inputs range from 0.07581 to 0.07613 (initial 0.07586); the mean within-run SD is 3.5e-6.
   - With `fc2` = 0, the gate receives exactly zero gradient at the first step, since d(score)/d(gate) = r(x) = 0. It can only start to move once `fc2` has grown, and early stopping ends training before that matters.
7. **Regularization and deviation from the linear model:**
   - Best checkpoint was epoch 1 in most runs and never later than epoch 2 (mean 1.1).
   - Validation L_cls rose from its starting level, monotonically in 92.5% of runs: mean 1.573 at epoch 1, 1.592 at epoch 21.
   - Training L_cls fell only slightly (0.2874 → 0.2818).
   - The correction stayed tiny: L_reg is about 0 at the selected checkpoints and 0.002 at epoch 21. Deviation was limited by early stopping and the zero start, not by any measurable effect of the regularization term.
8. **Unsupported:**
   - any benefit of a nonlinear residual or an adaptive gate over logistic regression on these features;
   - algorithmic novelty;
   - generalization to new questions: the 10 test questions were inspected earlier, so this is a development-stage ablation;
   - any claim about LLM behaviour, answer quality or psychological stress.
   This is pressure-framing detection in frozen hidden states only.

**Takeaway across v1 and v2.**
- Under the fixed protocol, the validation classification loss never favours moving away from the logistic solution.
- So the gated residual models cannot be distinguished from logistic regression, whether the residual starts small (v1, ROC-AUC 0.810) or at exactly zero (v2, 0.811).
- Testing the gating hypothesis would need a different selection or training regime. That would be a new, pre-specified experiment, not an adjustment made after seeing these results.

## Files

`gated_metrics.csv` (all six methods, per fold × seed; `source` marks reused rows), `gated_predictions.csv` (every test score; new rows also hold linear score, gate, residual, correction), `gated_training_diagnostics.csv`, `gated_training_curves.csv`, `gated_comparisons.csv`, `gated_summary.csv`, `gated_bootstrap.csv` (summaries + 2,000 replicates with sampled question keys), `gate_analysis.csv`, `experiment_config.json`, figures, `run_gated_residual_v2.py`. Feature cache: `versions/ASIM_V5.1.1_LMEval_Benchmark/experiments/contrastive_multiseed_v1/hidden_features.jsonl` (not duplicated).

