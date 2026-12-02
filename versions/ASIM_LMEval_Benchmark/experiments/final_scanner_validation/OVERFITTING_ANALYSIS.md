# Overfitting and training-dynamics audit (Standard MLP)

Source: the saved per-epoch training curves (`training_curves.csv.gz`, 720 Standard MLP runs = 6 model/task × 12 held-out scenarios × 10 seeds) and diagnostics. No network was retrained. The saved training loss was computed in training mode (dropout 0.1 active) before each optimiser step, so it is an upper bound on the eval-mode training loss; MLP train/validation **AUC** cannot be reconstructed without retraining (no weights were saved) and is not reported. For comparison, the full logistic regression's train/validation losses and AUCs were recomputed from the lightweight refits (same rows, same loss function).

**Pre-specified categories:**

- *divergence run*: after the selected (best-validation) epoch the training loss falls by >= 10% while the validation loss rises by >= 5% (relative to the values at the selected epoch)
- *clear overfitting*: divergence in >= 50% of runs AND the MLP's train-validation loss gap at its selected checkpoint is larger than the full logistic regression's gap AND the MLP's held-out test AUC is below the full logistic regression's with a corrected 95% CI excluding 0
- *stable generalisation*: MLP gap not larger than the logistic regression's gap (ratio <= 1.0) AND the MLP is not significantly below logistic regression on held-out test AUC AND between-seed SD of the scenario-mean test AUC < 0.02
- *mixed*: anything else (mixed or insufficient evidence)

## Per model/task summary

| Model | Task | Best epoch median [min–max] | Divergence after best | Val/train loss ratio MLP vs LogReg | Seed SD (scenario-mean AUC) | MLP − LogReg [CI] | MLP − PCA(1) [CI] | ρ(test AUC, best epoch) | Category |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B | BBH-50 | 69 [32–120] | 23% | 11.51 vs 4.67 | 0.005 | +0.007 [-0.009, +0.023] | +0.414 [+0.326, +0.502] | -0.01 | mixed or insufficient evidence |
| Qwen2.5-3B | IFEval-50 | 14 [8–17] | 100% | 2.17 vs 15.12 | 0.011 | -0.081 [-0.160, -0.001] | +0.357 [+0.204, +0.509] | -0.06 | mixed or insufficient evidence |
| Qwen2.5-3B | MMLU-200 | 25 [21–119] | 95% | 3.04 vs 7.61 | 0.002 | -0.012 [-0.023, -0.001] | +0.458 [+0.440, +0.476] | -0.38 | mixed or insufficient evidence |
| SmolLM2-1.7B | BBH-50 | 19 [12–27] | 100% | 1.49 vs 23.80 | 0.018 | +0.047 [-0.060, +0.155] | +0.295 [+0.124, +0.467] | +0.19 | evidence of stable generalisation |
| SmolLM2-1.7B | IFEval-50 | 4 [3–5] | 100% | 1.13 vs 29.58 | 0.032 | -0.098 [-0.146, -0.049] | +0.285 [+0.201, +0.370] | +0.40 | mixed or insufficient evidence |
| SmolLM2-1.7B | MMLU-200 | 20 [17–23] | 100% | 1.40 vs 17.70 | 0.007 | -0.041 [-0.090, +0.007] | +0.270 [+0.212, +0.327] | -0.11 | evidence of stable generalisation |

Figures: `fig_training_validation_loss.png`, `fig_generalization_gap.png`, `fig_seed_stability.png`.

## Is overfitting a plausible explanation for the MLP's improvement over PCA?

Category counts over the six model/task cells: 4 × mixed or insufficient evidence, 2 × evidence of stable generalisation.

- **Training dynamics.** Past the selected epoch, the (dropout-mode) training loss keeps falling while the validation loss rises in 23%–100% of runs per cell: the classical overfitting signature appears in training. Early stopping on question-disjoint validation data selects the checkpoint before this divergence, and every saved prediction comes from that checkpoint.
- **Gap at the selected checkpoint.** The MLP's median validation/training loss ratio is 1.13–11.51; the full logistic regression's ratio on the same rows is 4.67–29.58. The logistic regression nearly separates the training rows (very small training loss) and is over-confident on validation rows, so its loss ratio is large even where its held-out AUC is better; loss gaps therefore do not rank the two models' held-out discrimination. (The MLP's training loss includes dropout, which inflates it.)
- **Seed stability.** Between-seed SD of the MLP's scenario-mean test AUC is 0.002–0.032 (largest for SmolLM2 · IFEval, whose best epochs are 3–5).
- **Relation to held-out AUC.** Across the 120 runs of a cell, Spearman ρ between test AUC and the best epoch is -0.38 to +0.40, and between test AUC and the selected validation loss -0.25 to +0.74; runs within a cell share data, so these are descriptive only.

**Answer.** Overfitting is not a plausible explanation for the MLP's improvement over PCA. Overfitting lowers performance on data that were not used for fitting, and the MLP − PCA(1) differences (+0.27 to +0.46) are measured on test questions of a held-out scenario that never entered training, scaling, early stopping or selection (integrity I2–I5, I13); only leakage could manufacture such an improvement, and none was found. The improvement is also present in every one of the 72 held-out scenario folds and for every seed. Overfitting may contribute to the MLP doing *worse than plain logistic regression* in three cells, but the training-dynamics evidence for that is mixed (category column above), so it is not asserted.
