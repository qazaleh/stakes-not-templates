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
