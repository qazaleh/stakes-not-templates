# ASIM contrastive scanner: multi-seed controlled ablation (SmolLM2-1.7B-Instruct, IFEval)

Development-data reproducibility and ablation study. The 50 IFEval questions, including the 10 test questions, were examined in earlier exploratory work, so this is **not** an untouched final test.

## Setup

- Features: final prompt token, `hidden_states[16]` of frozen SmolLM2-1.7B-Instruct (pinned revision, FP16), on the exact V5.1.1 benchmark inputs (rendered contexts verified against the benchmark's records, config `b9ee6d93ee8c…`). 800 vectors = 4 scenarios × (control + levels 3, 7, 10) × 50 questions.
- Four leave-one-scenario-out folds. Train: other three scenarios × 30 training questions (270 pairs). Validation: other three scenarios × 10 validation questions (90 pairs). Test: held-out scenario × 10 test questions (30 pairs).
- Standard Neural = ScoreNet + classification loss. Contrastive = the same network from the same initial weights + 0.5 × paired margin loss + 0.075 × adjacent-level ranking loss. Both select their checkpoint by the same validation classification loss. 10 seeds × 4 folds × 2 methods = 80 runs (CPU).
- PCA-style scanner (1 component, oriented on training data) and logistic regression (C = 0.01), fitted once per fold on training data. The PCA baseline is PCA-style, not an exact reproduction of the StressPrompt scanner.
- Question-clustered paired bootstrap: 2,000 resamples of the 10 test questions, the same draws for every method.

## Four-fold mean ROC-AUC (pressure vs matched control)

| Method | ROC-AUC mean | SD across seeds | Paired ranking | Level concordance |
|---|---|---|---|---|
| Contrastive | 0.759 | 0.018 | 1.000 | 0.711 |
| Standard Neural | 0.763 | 0.018 | 1.000 | 0.711 |
| PCA-style | 0.540 | — (deterministic) | 0.733 | 0.542 |
| Logistic regression | 0.811 | — (deterministic) | 1.000 | 0.683 |

## Bootstrap (question resampling; 10 test questions)

| Comparison | Δ ROC-AUC | 95% CI | CI includes 0 | share of replicates > 0 |
|---|---|---|---|---|
| Contrastive − Standard Neural | -0.004 | [-0.021, +0.012] | yes | 0.317 |
| Contrastive − PCA-style | +0.219 | [+0.156, +0.293] | no | 1.000 |
| Contrastive − Logistic regression | -0.052 | [-0.132, +0.025] | yes | 0.131 |

## By held-out scenario (10 seeds)

| Held-out | Contrastive AUC (SD) | Standard AUC (SD) | Δ mean [min, max] | Contrastive wins | Level conc. Δ | PCA AUC | Linear AUC |
|---|---|---|---|---|---|---|---|
| SCT-A | 0.733 (0.025) | 0.736 (0.023) | -0.002 [-0.020, +0.047] | 3/10 (ties 0) | +0.017 | 0.540 | 0.790 |
| JDC-A | 0.663 (0.014) | 0.678 (0.017) | -0.015 [-0.037, +0.000] | 0/10 (ties 1) | -0.007 | 0.510 | 0.723 |
| COR-A | 0.803 (0.026) | 0.805 (0.025) | -0.002 [-0.040, +0.063] | 3/10 (ties 1) | -0.017 | 0.573 | 0.853 |
| ERI-A | 0.835 (0.034) | 0.833 (0.035) | +0.002 [-0.030, +0.030] | 6/10 (ties 0) | +0.007 | 0.537 | 0.877 |
| four-fold mean | 0.759 (0.018) | 0.763 (0.018) | -0.004 [-0.023, +0.028] | 4/10 (ties 0) | -0.000 | 0.540 | 0.811 |

## Four-fold mean per seed

| Seed | Contrastive AUC | Standard AUC | Δ | Level conc. Δ |
|---|---|---|---|---|
| 11 | 0.768 | 0.773 | -0.006 | +0.000 |
| 23 | 0.738 | 0.728 | +0.011 | +0.000 |
| 37 | 0.767 | 0.762 | +0.004 | -0.017 |
| 41 | 0.732 | 0.756 | -0.023 | +0.017 |
| 53 | 0.792 | 0.765 | +0.028 | +0.025 |
| 67 | 0.769 | 0.792 | -0.023 | +0.008 |
| 79 | 0.761 | 0.744 | +0.017 | +0.000 |
| 83 | 0.742 | 0.764 | -0.022 | -0.008 |
| 97 | 0.750 | 0.764 | -0.014 | -0.033 |
| 109 | 0.768 | 0.782 | -0.013 | +0.008 |

## Training diagnostics

| Method | best epoch mean [min, max] | stop epoch mean [min, max] | best val. cls loss mean [min, max] | early-stopped runs |
|---|---|---|---|---|
| standard_neural | 3.9 [3, 5] | 23.9 [23, 25] | 1.2372 [1.1634, 1.3102] | 40/40 |
| contrastive | 3.5 [2, 5] | 23.5 [22, 25] | 1.2578 [1.1786, 1.3258] | 40/40 |

## Interpretation

1. **Did the Contrastive Scanner outperform the identical Standard Neural Scanner? No.**
   - Four-fold mean ROC-AUC: 0.759 (Contrastive) vs 0.763 (Standard).
   - Mean difference: −0.004; question-bootstrap 95% CI [−0.021, +0.012], which includes 0.
   - Only 31.7% of bootstrap replicates favour Contrastive.
   - Adding the paired-margin and level-ranking terms, with these fixed coefficients, gave no measurable ROC-AUC benefit. The two terms were tested together, so nothing can be attributed to either term alone.
2. **Was the result consistent across seeds? There was no consistent improvement.**
   - Contrastive won the four-fold mean in 4 of 10 seeds.
   - Per-seed differences ranged from −0.023 to +0.028 (SD 0.018).
   - Seed-to-seed variation is several times larger than the mean difference.
3. **Did it hold on all four unseen scenarios? No.**
   - Mean differences per held-out scenario:
     - SCT-A −0.002 (Contrastive wins 3/10 seeds);
     - JDC-A −0.015 (0/10 wins, 1 tie);
     - COR-A −0.002 (3/10 wins);
     - ERI-A +0.002 (6/10 wins).
   - JDC-A is the hardest scenario for every method, and there Contrastive is slightly but consistently worse.
4. **Was pressure-level ranking improved? No.**
   - Level concordance (3 v 7, 3 v 10, 7 v 10 within question) is 0.711 for both methods, a mean difference of −0.000.
   - Per scenario, the differences run from −0.017 to +0.017.
   - Both networks separate pressure from its own matched control perfectly: paired ranking rate 1.000.
   - Pooled ROC-AUC therefore stays near 0.76 because of differences between questions, not because pairs are mis-ordered.
5. **Did the Contrastive Scanner outperform PCA? Yes, clearly.**
   - Δ = +0.219, CI [+0.156, +0.293].
   - The 1-component PCA-style scanner reaches only 0.540 ROC-AUC on unseen scenarios, near chance.
   - Standard Neural shows the same advantage over PCA, so it comes from training a supervised scorer, not from the contrastive terms.
6. **Did it outperform the linear classifier? No.**
   - Logistic regression (C = 0.01) has the highest ROC-AUC: 0.811.
   - It is above Contrastive in every held-out scenario.
   - Δ = −0.052, CI [−0.132, +0.025]: the interval includes 0, so the linear model is not shown to be significantly better either.
   - On level concordance, logistic regression scores 0.683, below both neural networks (0.711).
7. **What is supported, and what remains unproven?**
   - **Supported:**
     - Frozen SmolLM2 layer-16 final-prompt-token states encode pressure framing well enough for supervised scorers to detect it in a scenario held out from training (ROC-AUC 0.76–0.81).
     - A 1-component PCA-style direction does not transfer across scenarios here.
   - **Not supported:** that paired contrastive plus ordinal supervision improves generalization over the same network trained with classification loss alone.
   - **Unproven or out of scope:**
     - psychological stress in the model;
     - any link between detected pressure framing and model behaviour or answer correctness;
     - superiority over classifiers in general;
     - generalization to new questions.
     The 10 test questions were inspected in earlier work, so a definitive claim would need an untouched question set.

**Training diagnostics and seed sensitivity.**
- Under the fixed early-stopping rule (validation classification loss, patience 20), every one of the 80 runs selected an early checkpoint:
  - best epoch 2–5;
  - stopped at epoch 22–25.
- Validation loss starts rising after a few full-batch epochs.
- The contrastive terms therefore act only during this short window. This is a property of the specified protocol, which was not altered.
- Contrastive also ends with a slightly higher best validation classification loss (mean 1.258 vs 1.237). This is the criterion both models were selected on.
- Uncertainty is reported two ways:
  - question resampling: bootstrap CI half-width about 0.017 for Contrastive − Standard;
  - between-seed variation: SD of the per-seed difference, 0.018.
- The ten seeds re-use the same ten test questions and are not independent test samples.

## Files

`multiseed_metrics.csv` (per fold × method × seed), `multiseed_predictions.csv` (every test score; repeated control scores identified by `control_vector_id`), `multiseed_comparisons.csv`, `multiseed_summary.csv`, `multiseed_bootstrap.csv` (summary rows + all 2,000 replicates with their sampled question keys), `training_diagnostics.csv`, `training_curves.csv` (per epoch), `experiment_config.json`, `hidden_features.jsonl`, `run_contrastive_multiseed.py`.

