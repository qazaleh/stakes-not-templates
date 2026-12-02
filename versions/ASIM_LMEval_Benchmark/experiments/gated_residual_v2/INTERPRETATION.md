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
