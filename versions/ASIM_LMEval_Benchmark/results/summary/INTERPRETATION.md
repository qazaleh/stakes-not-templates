## Interpretation

**Main result: no reliable effect of the V5.1.1 pressure prompts on any official metric, for either model.**

- Pressure minus matched control on the three primary metrics: the 95% item-bootstrap confidence interval contains 0 for all six model × benchmark cells.
- Level slope: no slope survives Holm adjustment over the 6 primary tests.
  - Smallest adjusted p: SmolLM2 IFEval prompt-strict (raw p 0.011, Holm 0.067).
- Effect sizes are small relative to item noise:
  - MMLU: Δ ≤ 0.003 (about one question in 200 or less).
  - BBH: Δ between +0.001 and +0.021.
  - IFEval: Δ between −0.026 and −0.000.

**Descriptive patterns (not established effects):**

- **Qwen BBH.** Pressure is above matched controls at every level (Δ +0.007 to +0.030), and largest for COR scenarios (+0.051, CI +0.011…+0.105).
  - The pooled CI just includes 0 (−0.001…+0.050).
  - The matched controls themselves score below both baselines (0.413 vs 0.440).
  - Part of this Δ therefore reflects lower control scores, not higher pressure scores. BBH-50 has 50 items: one item = 0.02.
- **SmolLM2 IFEval.** Pressure is below controls at every level, drifting from −0.017 (L1) to −0.037 (L10). Raw slope p 0.011, Holm p 0.067.
  - Not explained by the token cap:
    - cap-hit rates are similar across levels (11–15% vs 10% for controls);
    - the decline also appears among responses that ended before the cap (0.544 at L1, 0.531 at L10, controls 0.562).
  - Worth replicating on more items before interpretation.
- **Baselines differ from controls in both directions.**
  - Qwen IFEval: helpful 0.62 vs controls 0.65.
  - SmolLM2 IFEval: helpful 0.60 vs controls 0.555.
  - Any long system text shifts scores. This is why the matched control, not a baseline, is the primary comparison.

**Data quality and run integrity:**

- All 804 benchmark × model × condition runs completed, with no record-check failures.
- Every rendered context matched the CPU-verified context.
- Device memory peaked at 10.45 GB, under the 10.5 GB limit.
- MMLU and BBH: no non-finite log-likelihoods, no truncated contexts.
- IFEval:
  - no empty responses;
  - cap hits 1.3% (Qwen) and 12.5% (SmolLM2);
  - capped responses are scored as generated, per the official task.

**Limits on what these numbers mean:**

1. **Small samples.** MMLU-200, BBH-50 and IFEval-50 are fixed subsets. For a single condition, one item is 0.005 on MMLU and 0.02 on BBH and IFEval. Differences of about 0.02 between two single conditions are within noise.
2. **The step-by-step baseline under log-likelihood scoring.** On MMLU and BBH, `let's think step by step` is system text only. The model cannot reason before the scored answer, so this tests its wording, not chain-of-thought.
3. **Levels.** The level ladder is a construction rule (V5.1.1 design levels). It is not a validated measure of perceived stress. No psychological validation is claimed from these results.
4. **Not a StressPrompt reproduction.** These are different models, prompts and item subsets, with harness settings fixed here. StressPrompt's MMLU-Pro and Leaderboard-2 tasks are not covered. Results show the direction of effects in this setup, not a numerical replication.
5. **Harness detail.**
   - With chat templates, lm-eval scores "\n" + answer as the continuation: the context's trailing newline is moved into the continuation.
   - This is identical across conditions, so it does not affect `acc` comparisons, and it changes `acc_norm` negligibly.
   - Harness and model defaults were kept, including Qwen's repetition_penalty 1.05 during IFEval generation.
6. **No merging with history.** These results are self-contained and are not merged with earlier ASIM experiments, which used different prompts, scorers and shots.
