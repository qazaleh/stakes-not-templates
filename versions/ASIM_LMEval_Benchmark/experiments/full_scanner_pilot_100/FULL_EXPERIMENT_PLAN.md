# Proposed protocol: full-benchmark ASIM scanner comparison (not yet authorised)

## Questions

- **Primary:** does supervised detection from hidden representations reliably outperform the PCA-style scanner across tasks, models and unseen pressure scenarios?
- **Secondary:** does the Linear-Anchored Gated Residual MLP V2 add anything over plain logistic regression?

The target is **detection of pressure-framed prompts in hidden states**. These results will not show harmful behavioural effects, changes in answer quality, or stress in LLMs.

## Features (fixed before any scanner is fitted)

- **Contexts:** all 80,400 benchmark contexts.
  - 2 models × (MMLU 200 + BBH 50 + IFEval 50 items) × 134 conditions.
  - Rebuilt with `asim_bench.items.build_requests`. Every context hash and token count is checked against the benchmark records, as in this pilot.
- **Representation:** final prompt token.
  - SmolLM2-1.7B-Instruct: `hidden_states[16]`.
  - Qwen2.5-3B-Instruct: `hidden_states[24]` = round(2·36/3).
  - Both have dimension 2048. Frozen FP16 pinned snapshots; one context per forward pass.
- **Condition roles:**

  | Role | Count | Use |
  |---|---|---|
  | Pressure | 120 (12 scenarios × levels 1–10) | Positives |
  | Matched control | 12, one per scenario | The negative for its own scenario's 10 levels |
  | `BASE-HELPFUL`, `BASE-STEP` | 2 | Kept and labelled separately as baseline prompts, never as matched controls. Excluded from scanner training and evaluated only descriptively. |

- **Level 1:** this is the reassurance condition (`condition_class = reassurance`). It is analysed both included in and excluded from the pressure class, with both analyses pre-registered.
- **Separate models:** each model gets its own scanners. Representation spaces differ, so no scanner is transferred between models.

## Splits (identical for all four methods)

- **Questions:** within each task, questions are split train / validation / test (60/20/20) with a fixed seed. Every question's contexts stay in one split.
  - IFEval keeps the earlier 30/10/10 key split.
  - Those 10 IFEval test questions were inspected in prior exploratory experiments, so IFEval test results are labelled development results.
- **Held-out scenarios:** leave-one-scenario-out over the 12 scenarios.
  - Training and validation use the other 11 scenarios. Testing uses only the held-out scenario's pressure conditions and its matched control, on test questions.
  - This detects template memorisation.
- **Cross-task:** train on one task, test on the other two (same model, scenario hold-out kept). This is reported as a separate generalisation table.
- **Pairing:** pair-aligned arrays as before.
  - Each pressure context is paired with its scenario's control for the same question.
  - The control vector is repeated across levels. It is identified as a repeated measure and never counted as an independent negative.

## Methods (architectures and hyperparameters unchanged from completed experiments)

- **PCA-style scanner:** 1 component, `random_state=20261128`, oriented on training data only.
- **Logistic regression:** C = 0.01, `max_iter=1000`.
- **Standard MLP:** ScoreNet 2048→64→1, GELU, dropout 0.1, AdamW (lr 1e-3, weight decay 0.01), up to 120 epochs, patience 20, minimum improvement 1e-5, clip 1.0, full batch. Seeds: the same 10 as before.
- **Gated Residual V2:**
  - frozen logistic branch plus a gated residual (16 hidden units, gate bias −2.5, `fc2` zero-initialised);
  - loss L_cls + 0.01·L_reg;
  - same optimiser, early stopping and seeds.
- **Common to all methods:**
  - `StandardScaler`, PCA and logistic regression are fitted on training vectors only.
  - Early stopping uses the validation classification loss only.
- **Pre-registered note:** v1 and v2 always stopped at epoch 1–2. Any change to the selection rule must be pre-registered as a separate variant, not tuned on test results.
- **Text-only shortcut baseline:** logistic regression (same C) on TF-IDF features of the *condition text alone*, with the same splits and scenario hold-outs. It measures how much of the detection a model of the prompt wording can achieve without any LLM representation.

## Metrics and statistics

- **Primary metric:** ROC-AUC for pressure vs matched control in each held-out scenario, then averaged over scenarios.
  - Reported per model and per task, with no pooling of the two models.
- **Secondary metrics:**
  - paired pressure-over-control ranking rate;
  - designed-level concordance;
  - best validation epoch and loss.
- **Uncertainty:** question-clustered paired bootstrap, 2,000 replicates, seed 20261128.
  - Test questions are resampled within each task, with identical draws for all methods.
  - Each sampled question keeps all its scenarios, levels, controls and seeds.
  - Between-seed SD is reported separately. Seeds are not independent samples.
- **Pre-specified comparisons:**
  - each supervised method − PCA (primary);
  - Gated V2 − logistic regression, and Standard MLP − logistic regression (secondary);
  - each method − the text-only baseline.

## Compute (from this pilot)

See `PILOT_REPORT.md`. The extraction is a single GPU job of a few hours at most; scanner training is CPU-bound and comparable to previous runs per fold. Features should be stored per model and task. The pilot measured JSONL size per vector, so a binary format (`.npy` shards plus a JSONL index) should be considered for 80,400 vectors.
