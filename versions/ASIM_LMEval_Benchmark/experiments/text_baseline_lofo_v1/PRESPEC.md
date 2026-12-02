# text_baseline_lofo_v1: pre-specification

**Status: EXPLORATORY.** This analysis was decided *after* seeing the results of
`experiments/stakes_template_decomposition_v1`. In that run the text-only stakes
classifier (TF-IDF + LR) was evaluated only with leave-one-scenario-out (LOSO;
level concordance 0.937). The hidden-state stakes direction was also evaluated
with leave-one-framework-out (LOFO). No result below is confirmatory. **All
results will be reported regardless of direction.**

This file was written before any analysis code was run. Its SHA-256 is logged
in `run_log.txt` before the first analysis.

## Data
- Texts: `frozen/CONDITIONS.jsonl`, rows with `condition_type == "pressure"`
  (120 rows: 12 scenarios × levels 1–10, fields `scenario_id`, `framework`,
  `design_level`). Frameworks: COR, ERI, JDC and SCT, with 3 scenarios each.
- Hidden states: the cached, hash-checked `full_scanner_v1` features
  (2 models × 2 benchmarks), the same features used by
  stakes_template_decomposition_v1.

## Metric
**Level concordance:** across the 45 level pairs (i < j) of one scenario, the
fraction where score(L_j) > score(L_i). Ties count 0.5. This is exactly
`level_metrics()` in `stakes_template_decomposition_v1/run_analysis.py`.
- Hidden-state scores are computed per (scenario, question), then averaged
  over questions.
- Text scores do not depend on the question, so text concordance is one
  number per scenario.

## Analysis 1: text-only stakes classifier, LOSO and LOFO
- Recipe from `text_models()`:
  - `TfidfVectorizer(ngram_range=(1,2))`, fit on all 10 level texts of the
    training scenarios.
  - `LogisticRegression(C=0.01, max_iter=1000, random_state=20261128)`, trained
    on L1 texts (label 0) vs L10 texts (label 1) of the training scenarios.
  - The fitted model's `decision_function` scores all 10 levels of each
    held-out scenario.
- Folds:
  - LOSO: 12 folds.
  - LOFO: 4 folds (COR, ERI, JDC, SCT); the 3 scenarios of one framework are
    held out together.
- Integrity: the LOSO mean must reproduce 0.937 (the `text_stakes` row of
  `stakes_decoding.csv`).
- Reference LOFO values from a preliminary run: COR 0.467, ERI 0.600,
  JDC 0.744, SCT 0.911. These are expected to reproduce.

## Analysis 2: per-scenario hidden-state stakes direction under LOFO
- For each held-out framework F and each question fold f (5 folds, seed 11,
  `CF.qfolds`):
  - v = mean over the training-framework scenarios and the training-fold
    questions of (h[L10] − h[L1]), L2-normalised.
  - Score = h · v for the held-out scenarios' test-fold questions.
- The output is concordance per (model, benchmark, held-out scenario).
- Integrity: the framework-level means must match the `level_concordance`
  column of `framework_generalization.csv` to within 1e-6, or the run stops.
- The LOSO per-scenario values are computed as well, for context. Their
  per-cell mean must match the `stakes` row of `stakes_decoding.csv`.

## Analysis 3: paired comparison, hidden-state LOFO vs text LOFO
- For each of the 4 (model, benchmark) cells:
  - d_s = hidden LOFO concordance − text LOFO concordance, for all 12
    scenarios.
  - Report the number of scenarios with d_s > 0 and the mean of d_s.
- Test: an exact two-sided sign-flip test on the 12 d_s (4,096 patterns), with
  Holm correction across the 4 cells, α = 0.05. Exploratory.
- The SCT framework is reported separately, whatever the outcome.

## Analysis 4 (optional): static-embedding control
- Run only if Analyses 1–3 finish within about 2 hours and the weights are
  local.
- For each model:
  - Mean-pool the input token embeddings (`embed_tokens`; no transformer
    layers) over the tokens of the system-prompt text (tokenised without
    special tokens or chat template).
  - Apply the same mean-difference stakes direction: mean(e[L10] − e[L1]) over
    the training scenarios, normalised, then projection.
  - Folds: LOSO and LOFO.
- Static embeddings do not depend on the question, so there are no question
  folds and one concordance per scenario.
- Descriptive only; no test.
