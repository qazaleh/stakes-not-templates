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
