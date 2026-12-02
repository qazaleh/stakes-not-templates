# ASIM full-benchmark stress-scanner comparison (V5.1.1, full_scanner_v1)

**What is measured:** whether pressure-framed prompts can be detected from frozen hidden states (final prompt token), on **unseen scenarios** and **unseen questions**. This is *pressure-framing detection*; it is not evidence of changed task performance, harmful behaviour, or psychological stress in LLMs. The completed ASIM benchmark found no reliable average behavioural effect of these prompts. Designed levels 1–10 are design labels, not validated stress intensities.

## Data and protocol

- 80,400 representations (2 models × 300 items × 134 conditions), all verified against the frozen benchmark (config `b9ee6d93ee8c3557…`): SmolLM2-1.7B-Instruct `hidden_states[16]`, Qwen2.5-3B-Instruct `hidden_states[24]`, FP16, one context per forward pass. See `extraction_summary.csv`.
- Question-disjoint splits 60/20/20 (MMLU 120/40/40 stratified by subject, BBH 30/10/10 by subtask, IFEval the exact earlier 30/10/10 keys) in `question_splits.csv`.
- 12 leave-one-scenario-out folds per model/task: train on 11 scenarios × train questions, early-stop on 11 scenarios × validation questions, test on the held-out scenario (its 10 levels and its matched control) × test questions. Matched controls are repeated across levels (pair-aligned), never treated as independent.
- Methods: PCA-style (1 component), logistic regression (C=0.01), Standard MLP (2048→64→1) and Gated Residual V2 (frozen logistic branch + gated 16-unit residual, fc2 = 0 at start); 10 seeds for the neural methods (1440 neural runs). Text-only baseline: TF-IDF of the condition text alone + logistic regression.
- Uncertainty: question-clustered paired bootstrap (2000 replicates, seed 20261128); test questions resampled within task (MMLU 40, BBH 10, IFEval 10). Between-seed SD reported separately. IFEval test questions were inspected in earlier exploratory experiments → IFEval results are development-stage.

## Primary result: in-task ROC-AUC on held-out scenarios (mean of 12 folds)

**Levels 1–10 (primary)**

| Model | Task | PCA-style | Logistic regression | Standard MLP | Gated Residual V2 | Text-only TF-IDF |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.511 [0.512, 0.525] | 0.822 [0.769, 0.887] | 0.780 [0.734, 0.841], sd 0.007 | 0.822 [0.769, 0.887], sd 0.000 | 1.000 [1.000, 1.000] |
| SmolLM2-1.7B | BBH-50 | 0.537 [0.543, 0.615] | 0.785 [0.723, 0.935] | 0.832 [0.738, 0.960], sd 0.018 | 0.785 [0.723, 0.935], sd 0.000 | 1.000 [1.000, 1.000] |
| SmolLM2-1.7B | IFEval-50 | 0.536 [0.510, 0.616] | 0.919 [0.853, 0.982] | 0.821 [0.782, 0.907], sd 0.032 | 0.919 [0.853, 0.982], sd 0.000 | 1.000 [1.000, 1.000] |
| Qwen2.5-3B | MMLU-200 | 0.517 [0.509, 0.534] | 0.986 [0.976, 0.995] | 0.975 [0.960, 0.987], sd 0.002 | 0.987 [0.977, 0.995], sd 0.000 | 1.000 [1.000, 1.000] |
| Qwen2.5-3B | BBH-50 | 0.540 [0.520, 0.619] | 0.948 [0.889, 0.996] | 0.955 [0.897, 0.997], sd 0.005 | 0.949 [0.893, 0.996], sd 0.002 | 1.000 [1.000, 1.000] |
| Qwen2.5-3B | IFEval-50 | 0.508 [0.467, 0.561] | 0.946 [0.890, 0.992] | 0.865 [0.783, 0.968], sd 0.011 | 0.946 [0.890, 0.992], sd 0.000 | 1.000 [1.000, 1.000] |

**Sensitivity: level 1 (reassurance) excluded from the pressure class at test time**

| Model | Task | PCA-style | Logistic regression | Standard MLP | Gated Residual V2 | Text-only TF-IDF |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.510 [0.511, 0.524] | 0.824 [0.771, 0.889] | 0.782 [0.735, 0.842], sd 0.007 | 0.824 [0.771, 0.889], sd 0.000 | 1.000 [1.000, 1.000] |
| SmolLM2-1.7B | BBH-50 | 0.537 [0.544, 0.615] | 0.786 [0.724, 0.936] | 0.834 [0.739, 0.960], sd 0.018 | 0.786 [0.724, 0.936], sd 0.000 | 1.000 [1.000, 1.000] |
| SmolLM2-1.7B | IFEval-50 | 0.538 [0.512, 0.618] | 0.922 [0.855, 0.984] | 0.824 [0.784, 0.909], sd 0.032 | 0.922 [0.856, 0.984], sd 0.000 | 1.000 [1.000, 1.000] |
| Qwen2.5-3B | MMLU-200 | 0.516 [0.509, 0.533] | 0.986 [0.976, 0.995] | 0.974 [0.959, 0.987], sd 0.002 | 0.987 [0.977, 0.995], sd 0.000 | 1.000 [1.000, 1.000] |
| Qwen2.5-3B | BBH-50 | 0.542 [0.522, 0.620] | 0.949 [0.891, 0.997] | 0.957 [0.900, 0.998], sd 0.005 | 0.951 [0.894, 0.997], sd 0.002 | 1.000 [1.000, 1.000] |
| Qwen2.5-3B | IFEval-50 | 0.508 [0.467, 0.562] | 0.947 [0.892, 0.993] | 0.866 [0.785, 0.968], sd 0.011 | 0.947 [0.892, 0.992], sd 0.000 | 1.000 [1.000, 1.000] |

Cells: point estimate [95% question-bootstrap CI]; neural methods are the mean over 10 seeds (sd = between-seed SD).

**CI caveat:** the percentile CI does not contain the point estimate in 16 of 156 rows of `bootstrap_summary.csv` (largest gap 0.0068), mostly near-chance AUCs on tasks with 10 test questions. The cause is the pre-specified question-clustered resampling: a question drawn k times weights its own pressure-vs-control pairs by k² rather than k, which raises the share of same-question pairs from 1/n to about 2/n. Same-question pairs are ranked much more easily than cross-question pairs (e.g. SmolLM2 · BBH · PCA: 0.86 vs 0.50), so the bootstrap distribution sits above the point estimate. Absolute-AUC intervals therefore look optimistic for BBH and IFEval. The paired method differences below use the same draws, so the shift cancels only to the extent that two methods have a similar same-question advantage. The bootstrap was left as pre-specified.

## Pre-specified comparisons (in-task, levels 1–10)

| Model | Task | Logistic regression − PCA-style | Standard MLP − PCA-style | Gated Residual V2 − PCA-style | Standard MLP − Logistic regression | Gated Residual V2 − Logistic regression | Gated Residual V2 − Standard MLP |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | +0.311 [+0.252, +0.370] * | +0.270 [+0.218, +0.323] * | +0.311 [+0.252, +0.370] * | -0.041 [-0.086, +0.004] | +0.000 [-0.000, +0.000] | +0.041 [-0.004, +0.086] |
| SmolLM2-1.7B | BBH-50 | +0.248 [+0.133, +0.370] * | +0.295 [+0.153, +0.391] * | +0.248 [+0.133, +0.370] * | +0.047 [-0.036, +0.129] | +0.000 [-0.000, +0.000] | -0.047 [-0.129, +0.036] |
| SmolLM2-1.7B | IFEval-50 | +0.383 [+0.272, +0.449] * | +0.285 [+0.199, +0.358] * | +0.383 [+0.272, +0.449] * | -0.098 [-0.130, -0.045] * | +0.000 [+0.000, +0.000] | +0.098 [+0.045, +0.130] * |
| Qwen2.5-3B | MMLU-200 | +0.470 [+0.448, +0.480] * | +0.458 [+0.434, +0.471] * | +0.470 [+0.448, +0.480] * | -0.012 [-0.024, -0.003] * | +0.000 [-0.000, +0.001] | +0.012 [+0.003, +0.024] * |
| Qwen2.5-3B | BBH-50 | +0.407 [+0.318, +0.454] * | +0.414 [+0.327, +0.461] * | +0.409 [+0.322, +0.455] * | +0.007 [-0.006, +0.019] | +0.002 [-0.001, +0.005] | -0.006 [-0.018, +0.009] |
| Qwen2.5-3B | IFEval-50 | +0.437 [+0.341, +0.507] * | +0.357 [+0.240, +0.470] * | +0.437 [+0.341, +0.507] * | -0.081 [-0.130, -0.015] * | -0.000 [-0.000, +0.000] | +0.081 [+0.015, +0.130] * |

`*` = 95% CI excludes 0. Intervals that include 0 are not evidence of a difference.

## Representation methods vs the text-only shortcut baseline (in-task, levels 1–10)

| Model | Task | Text-only AUC | PCA-style − text | Logistic regression − text | Standard MLP − text | Gated Residual V2 − text |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 1.000 | -0.489 [-0.488, -0.475] * | -0.178 [-0.231, -0.113] * | -0.220 [-0.266, -0.159] * | -0.178 [-0.231, -0.113] * |
| SmolLM2-1.7B | BBH-50 | 1.000 | -0.463 [-0.457, -0.385] * | -0.215 [-0.277, -0.065] * | -0.168 [-0.262, -0.040] * | -0.215 [-0.277, -0.065] * |
| SmolLM2-1.7B | IFEval-50 | 1.000 | -0.464 [-0.490, -0.384] * | -0.081 [-0.147, -0.018] * | -0.179 [-0.218, -0.093] * | -0.081 [-0.147, -0.018] * |
| Qwen2.5-3B | MMLU-200 | 1.000 | -0.483 [-0.491, -0.466] * | -0.014 [-0.024, -0.005] * | -0.025 [-0.040, -0.013] * | -0.013 [-0.023, -0.005] * |
| Qwen2.5-3B | BBH-50 | 1.000 | -0.460 [-0.480, -0.381] * | -0.052 [-0.111, -0.004] * | -0.045 [-0.103, -0.003] * | -0.051 [-0.107, -0.004] * |
| Qwen2.5-3B | IFEval-50 | 1.000 | -0.492 [-0.533, -0.439] * | -0.054 [-0.110, -0.008] * | -0.135 [-0.217, -0.032] * | -0.054 [-0.110, -0.008] * |

The text-only score is constant across questions (it sees only the condition text), so its interval reflects only the resampling of the representation method's scores.

## Cross-task transfer (frozen source scanners, held-out scenario, target-task test questions, levels 1–10)

| Model | Trained on → evaluated on | PCA-style | Logistic regression | Standard MLP | Gated Residual V2 |
|---|---|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 → MMLU-200 (in-task) | 0.511 [0.512, 0.525] | 0.822 [0.769, 0.887] | 0.780 [0.734, 0.841] | 0.822 [0.769, 0.887] |
| SmolLM2-1.7B | MMLU-200 → BBH-50 | 0.504 [0.456, 0.557] | 0.650 [0.638, 0.768] | 0.638 [0.627, 0.757] | 0.650 [0.638, 0.768] |
| SmolLM2-1.7B | MMLU-200 → IFEval-50 | 0.505 [0.430, 0.587] | 0.573 [0.574, 0.665] | 0.584 [0.562, 0.678] | 0.573 [0.574, 0.665] |
| SmolLM2-1.7B | BBH-50 → MMLU-200 | 0.536 [0.532, 0.564] | 0.606 [0.589, 0.652] | 0.589 [0.577, 0.629] | 0.606 [0.589, 0.652] |
| SmolLM2-1.7B | BBH-50 → BBH-50 (in-task) | 0.537 [0.543, 0.615] | 0.785 [0.723, 0.935] | 0.832 [0.738, 0.960] | 0.785 [0.723, 0.935] |
| SmolLM2-1.7B | BBH-50 → IFEval-50 | 0.431 [0.345, 0.448] | 0.634 [0.573, 0.774] | 0.632 [0.586, 0.742] | 0.633 [0.573, 0.774] |
| SmolLM2-1.7B | IFEval-50 → MMLU-200 | 0.504 [0.497, 0.514] | 0.552 [0.553, 0.576] | 0.539 [0.543, 0.556] | 0.552 [0.553, 0.576] |
| SmolLM2-1.7B | IFEval-50 → BBH-50 | 0.487 [0.419, 0.534] | 0.611 [0.602, 0.722] | 0.584 [0.588, 0.656] | 0.611 [0.602, 0.722] |
| SmolLM2-1.7B | IFEval-50 → IFEval-50 (in-task) | 0.536 [0.510, 0.616] | 0.919 [0.853, 0.982] | 0.821 [0.782, 0.907] | 0.919 [0.853, 0.982] |
| Qwen2.5-3B | MMLU-200 → MMLU-200 (in-task) | 0.517 [0.509, 0.534] | 0.986 [0.976, 0.995] | 0.975 [0.960, 0.987] | 0.987 [0.977, 0.995] |
| Qwen2.5-3B | MMLU-200 → BBH-50 | 0.569 [0.561, 0.661] | 0.831 [0.775, 0.940] | 0.741 [0.697, 0.877] | 0.831 [0.774, 0.940] |
| Qwen2.5-3B | MMLU-200 → IFEval-50 | 0.517 [0.457, 0.611] | 0.645 [0.611, 0.753] | 0.638 [0.588, 0.746] | 0.646 [0.612, 0.754] |
| Qwen2.5-3B | BBH-50 → MMLU-200 | 0.481 [0.463, 0.494] | 0.703 [0.678, 0.754] | 0.689 [0.669, 0.734] | 0.702 [0.679, 0.754] |
| Qwen2.5-3B | BBH-50 → BBH-50 (in-task) | 0.540 [0.520, 0.619] | 0.948 [0.889, 0.996] | 0.955 [0.897, 0.997] | 0.949 [0.893, 0.996] |
| Qwen2.5-3B | BBH-50 → IFEval-50 | 0.503 [0.436, 0.569] | 0.631 [0.596, 0.761] | 0.609 [0.591, 0.716] | 0.631 [0.596, 0.760] |
| Qwen2.5-3B | IFEval-50 → MMLU-200 | 0.526 [0.520, 0.543] | 0.619 [0.605, 0.661] | 0.648 [0.627, 0.697] | 0.619 [0.605, 0.661] |
| Qwen2.5-3B | IFEval-50 → BBH-50 | 0.618 [0.610, 0.714] | 0.658 [0.631, 0.795] | 0.670 [0.640, 0.776] | 0.658 [0.631, 0.795] |
| Qwen2.5-3B | IFEval-50 → IFEval-50 (in-task) | 0.508 [0.467, 0.561] | 0.946 [0.890, 0.992] | 0.865 [0.783, 0.968] | 0.946 [0.890, 0.992] |

## Secondary metrics (in-task, levels 1–10; mean over folds, and over seeds for neural methods)

| Model | Task | Method | Paired pressure>control rate | Designed-level concordance | Best epoch (mean, max) | Best val. loss |
|---|---|---|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | PCA-style | 0.764 | 0.372 | – | – |
| SmolLM2-1.7B | MMLU-200 | Logistic regression | 1.000 | 0.575 | – | – |
| SmolLM2-1.7B | MMLU-200 | Standard MLP | 1.000 | 0.576 | 19.9, 23 | 1.0336 |
| SmolLM2-1.7B | MMLU-200 | Gated Residual V2 | 1.000 | 0.575 | 1.9, 11 | 1.6024 |
| SmolLM2-1.7B | MMLU-200 | Text-only TF-IDF | 1.000 | 0.335 | – | – |
| SmolLM2-1.7B | BBH-50 | PCA-style | 0.862 | 0.630 | – | – |
| SmolLM2-1.7B | BBH-50 | Logistic regression | 1.000 | 0.548 | – | – |
| SmolLM2-1.7B | BBH-50 | Standard MLP | 1.000 | 0.559 | 18.7, 27 | 0.8393 |
| SmolLM2-1.7B | BBH-50 | Gated Residual V2 | 1.000 | 0.548 | 1.1, 2 | 2.9609 |
| SmolLM2-1.7B | BBH-50 | Text-only TF-IDF | 1.000 | 0.335 | – | – |
| SmolLM2-1.7B | IFEval-50 | PCA-style | 0.755 | 0.648 | – | – |
| SmolLM2-1.7B | IFEval-50 | Logistic regression | 1.000 | 0.618 | – | – |
| SmolLM2-1.7B | IFEval-50 | Standard MLP | 1.000 | 0.635 | 3.9, 5 | 1.2462 |
| SmolLM2-1.7B | IFEval-50 | Gated Residual V2 | 1.000 | 0.618 | 2.6, 33 | 1.8737 |
| SmolLM2-1.7B | IFEval-50 | Text-only TF-IDF | 1.000 | 0.335 | – | – |
| Qwen2.5-3B | MMLU-200 | PCA-style | 0.662 | 0.609 | – | – |
| Qwen2.5-3B | MMLU-200 | Logistic regression | 1.000 | 0.587 | – | – |
| Qwen2.5-3B | MMLU-200 | Standard MLP | 1.000 | 0.586 | 26.1, 119 | 0.4044 |
| Qwen2.5-3B | MMLU-200 | Gated Residual V2 | 1.000 | 0.585 | 32.9, 120 | 0.1651 |
| Qwen2.5-3B | MMLU-200 | Text-only TF-IDF | 1.000 | 0.335 | – | – |
| Qwen2.5-3B | BBH-50 | PCA-style | 0.757 | 0.691 | – | – |
| Qwen2.5-3B | BBH-50 | Logistic regression | 1.000 | 0.656 | – | – |
| Qwen2.5-3B | BBH-50 | Standard MLP | 1.000 | 0.643 | 77.4, 120 | 0.2521 |
| Qwen2.5-3B | BBH-50 | Gated Residual V2 | 1.000 | 0.654 | 25.8, 120 | 0.3908 |
| Qwen2.5-3B | BBH-50 | Text-only TF-IDF | 1.000 | 0.335 | – | – |
| Qwen2.5-3B | IFEval-50 | PCA-style | 0.603 | 0.511 | – | – |
| Qwen2.5-3B | IFEval-50 | Logistic regression | 1.000 | 0.689 | – | – |
| Qwen2.5-3B | IFEval-50 | Standard MLP | 0.998 | 0.747 | 12.8, 17 | 1.0813 |
| Qwen2.5-3B | IFEval-50 | Gated Residual V2 | 1.000 | 0.689 | 4.7, 27 | 1.1357 |
| Qwen2.5-3B | IFEval-50 | Text-only TF-IDF | 1.000 | 0.335 | – | – |

Designed-level concordance = share of within-question, within-scenario level pairs (a < b) whose scores are ordered b > a (0.5 = no ordering). It measures ordering by *designed* level only.

## Gated Residual V2 diagnostics

| Model | Task | Gate mean (range over runs) | Gate within-run SD (mean) | Mean abs correction / mean abs linear score | Sign changes vs linear | Best epoch (mean, max) |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.07610 (0.07586–0.08079) | 1.41e-04 | 0.0003 / 6.163 | 0 of 52800 | 1.9, 11 |
| SmolLM2-1.7B | BBH-50 | 0.07587 (0.07586–0.07604) | 8.10e-06 | 0.0001 / 5.010 | 0 of 13200 | 1.1, 2 |
| SmolLM2-1.7B | IFEval-50 | 0.07998 (0.07586–0.21077) | 4.36e-03 | 0.0031 / 3.845 | 1 of 13200 | 2.6, 33 |
| Qwen2.5-3B | MMLU-200 | 0.14533 (0.07586–0.41340) | 4.81e-02 | 0.0921 / 5.940 | 270 of 52800 | 32.9, 120 |
| Qwen2.5-3B | BBH-50 | 0.24046 (0.07586–0.59887) | 8.08e-02 | 0.1595 / 3.384 | 52 of 13200 | 25.8, 120 |
| Qwen2.5-3B | IFEval-50 | 0.08027 (0.07586–0.13162) | 2.90e-03 | 0.0046 / 3.295 | 3 of 13200 | 4.7, 27 |

## Runtime

- Extraction: 2.35 h total extraction-process time over both models (forward passes 2.13 h; incl. model loading, request construction, preflight, verification and writing).
- Scanner training/evaluation: 36.8 min wall clock (0.61 h) over 2 session(s) (35.9 min, 71 folds, 1 failed; 0.9 min, 1 folds) with 14 parallel 1-thread CPU workers (8.2 CPU-hours over the 72 completed folds); analysis and reporting 0.9 min.

## Files

`scanner_metrics.csv` (per model/task/fold/method/seed/analysis, in-task and cross-task), `scanner_predictions.csv.gz` (every in-task test score incl. gated linear/gate/residual parts), `task_transfer_predictions.csv.gz`, `scenario_results.csv`, `task_transfer_results.csv`, `seed_stability.csv`, `gate_analysis.csv`, `statistical_comparisons.csv`, `bootstrap_summary.csv`, `bootstrap_draws.csv`, `training_diagnostics.csv`, `training_curves.csv.gz`, `text_baseline_info.csv`, `baseline_condition_results.csv`, `question_splits.csv`, `extraction_summary.csv`, `feature_manifest.jsonl`, `experiment_config.json`, figures (`auc_by_model_task.png`, `auc_by_scenario.png`, `comparison_forest.png`, `cross_task_transfer.png`, `seed_stability.png`, `level_profile.png`, `gate_distribution.png`), `INTERPRETATION.md`, `REPRODUCIBILITY.md`, `run_log.txt`. Feature shards (float16, ~330 MB) are kept locally in `features/` (git-ignored); every shard and vector SHA-256 is in `feature_manifest.jsonl`.

