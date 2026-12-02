# text_baseline_lofo_v1: text-only stakes baseline under leave-one-framework-out

**Status: EXPLORATORY.** This analysis was decided after seeing the
stakes_template_decomposition_v1 results. The analyses, metric and test were
fixed in [PRESPEC.md](PRESPEC.md) before running; its SHA-256 is logged in
`run_log.txt`. All pre-specified results are reported below.

**Question.** In stakes_template_decomposition_v1, the text-only stakes
classifier (TF-IDF + LR, level concordance 0.937) was evaluated only with
leave-one-scenario-out (LOSO). The hidden-state stakes direction was also
evaluated with leave-one-framework-out (LOFO). Does the text baseline keep its
advantage under LOFO?

**Metric.** Level concordance over the 45 level pairs of a scenario, with ties
counted as 0.5 (`level_metrics()` in stakes_template_decomposition_v1).
- Hidden-state values are averaged over questions; text values are one number
  per scenario.
- Chance is 0.5.

## Integrity checks (9/9 PASS, `integrity_checks.json`)

| Check | Result |
|---|---|
| Prior experiment unmodified (`git diff --quiet HEAD`) | PASS |
| `frozen/CONDITIONS.jsonl` ids and texts == loader used by prior run | PASS |
| 120 pressure rows; level order and framework match the prior design | PASS |
| A1 text LOSO mean reproduces 0.937 | PASS (0.937037; identical to `stakes_decoding.csv`) |
| A1 text LOFO matches preliminary reference (COR 0.467, ERI 0.600, JDC 0.744, SCT 0.911) | PASS |
| A2 hidden LOFO framework means vs `framework_generalization.csv` (tol 1e-6) | PASS (max dev 4.4e-16, 16 values) |
| A2 hidden LOSO cell means vs `stakes_decoding.csv` `stakes` | PASS (max dev 2.2e-16) |
| Sign-flip test enumerates 4,096 patterns | PASS |
| No output file > 5 MB | PASS |

## Analysis 1: text-only stakes classifier

| Framework held out | Text LOSO (scenario mean) | Text LOFO |
|---|---|---|
| COR | 0.867 | 0.467 |
| ERI | 0.941 | 0.600 |
| JDC | 0.952 | 0.744 |
| SCT | 0.989 | 0.911 |
| **All 12 scenarios** | **0.937** | **0.681** |

Per-scenario text LOFO values:

| COR-A | COR-B | COR-C | ERI-A | ERI-B | ERI-C | JDC-A | JDC-B | JDC-C | SCT-A | SCT-B | SCT-C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.467 | 0.400 | 0.533 | 0.600 | 0.622 | 0.578 | 0.789 | 0.700 | 0.744 | 0.933 | 0.867 | 0.933 |

The full per-level scores are in `a1_text_by_scenario.csv`.

## Analysis 2: hidden-state stakes direction (mean of h[L10] − h[L1]), per scenario

Mean over the 12 scenarios:

| Model | Benchmark | Hidden LOSO | Hidden LOFO |
|---|---|---|---|
| SmolLM2-1.7B | MMLU-200 | 0.863 | 0.788 |
| SmolLM2-1.7B | BBH-50 | 0.882 | 0.832 |
| Qwen2.5-3B | MMLU-200 | 0.850 | 0.763 |
| Qwen2.5-3B | BBH-50 | 0.890 | 0.814 |

Per-scenario values are in `a2_hidden_by_scenario.csv`.

## Analysis 3: paired comparison, hidden LOFO − text LOFO (12 scenarios per cell)

| Model | Benchmark | Hidden LOFO | Text LOFO | Mean diff | Median diff | Scenarios hidden > text | Sign-flip p | Holm p |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-1.7B | MMLU-200 | 0.788 | 0.681 | +0.107 | +0.076 | 8/12 | 0.118 | 0.142 |
| SmolLM2-1.7B | BBH-50 | 0.832 | 0.681 | +0.152 | +0.111 | 9/12 | 0.025 | 0.100 |
| Qwen2.5-3B | MMLU-200 | 0.763 | 0.681 | +0.083 | +0.079 | 9/12 | 0.047 | 0.142 |
| Qwen2.5-3B | BBH-50 | 0.814 | 0.681 | +0.133 | +0.121 | 8/12 | 0.054 | 0.142 |

No cell is significant after Holm correction (α = 0.05).

By framework (LOFO), difference = hidden − text:

| Model | Benchmark | COR | ERI | JDC | SCT |
|---|---|---|---|---|---|
| SmolLM2-1.7B | MMLU-200 | 0.885 − 0.467 = +0.418 | 0.692 − 0.600 = +0.092 | 0.776 − 0.744 = +0.032 | 0.796 − 0.911 = −0.115 |
| SmolLM2-1.7B | BBH-50 | 0.894 − 0.467 = +0.427 | 0.800 − 0.600 = +0.200 | 0.798 − 0.744 = +0.053 | 0.837 − 0.911 = −0.074 |
| Qwen2.5-3B | MMLU-200 | 0.636 − 0.467 = +0.169 | 0.752 − 0.600 = +0.152 | 0.818 − 0.744 = +0.073 | 0.848 − 0.911 = −0.063 |
| Qwen2.5-3B | BBH-50 | 0.855 − 0.467 = +0.388 | 0.862 − 0.600 = +0.262 | 0.745 − 0.744 = +0.000 | 0.794 − 0.911 = −0.117 |

**SCT, reported separately.** With SCT held out, the text classifier
(0.911) is higher than the hidden-state direction in all 4 cells:
- Hidden-state values range from 0.794 to 0.848.
- Hidden > text in 1 of 12 SCT scenario-cell pairs (SCT-B, Qwen MMLU, +0.017).

The per-scenario differences are in `a3_paired_by_scenario.csv`. Most of the
positive mean difference comes from COR and ERI.

## Analysis 4 (optional): static input-embedding control (no transformer layers)

The embeddings were mean-pooled over the system-prompt tokens and scored with
the same mean-difference direction. They do not depend on the question, so
there is one value per scenario.

| Model | Scheme | COR | ERI | JDC | SCT | All 12 |
|---|---|---|---|---|---|---|
| SmolLM2-1.7B | LOSO | 0.867 | 0.859 | 0.978 | 0.941 | 0.911 |
| SmolLM2-1.7B | LOFO | 0.533 | 0.652 | 0.919 | 0.800 | 0.726 |
| Qwen2.5-3B | LOSO | 0.859 | 0.859 | 1.000 | 0.970 | 0.922 |
| Qwen2.5-3B | LOFO | 0.578 | 0.637 | 0.978 | 0.815 | 0.752 |

Context for the same models:
- Hidden-state LOFO means: SmolLM2 0.788 / 0.832 and Qwen 0.763 / 0.814
  (MMLU / BBH).
- Hidden-state LOSO means: 0.850–0.890.

Static embeddings score higher than the hidden-state direction under LOSO and
lower under LOFO overall. By framework under LOFO:
- Static is lower on COR and ERI.
- Static is higher on JDC.

Descriptive only; no test was pre-specified. Values are in
`a4_static_embedding_by_scenario.csv`.

## Summary of numbers
- Text-only TF-IDF + LR: LOSO 0.937 → LOFO 0.681.
- Hidden-state stakes direction: LOSO 0.850–0.890 → LOFO 0.763–0.832.
- Under LOFO, hidden − text is positive in all 4 cells (+0.083 to +0.152;
  8–9 of 12 scenarios). No cell passes Holm correction (minimum Holm p 0.100).
- Held-out SCT is the exception: text (0.911) > hidden (0.794–0.848) in all 4
  cells.
- Static input embeddings: LOSO 0.911 / 0.922, LOFO 0.726 / 0.752.

## Limitations
- **Exploratory.** The analysis was chosen after the earlier results were
  known. The single test family was pre-specified here, but the decision to
  look was not.
- **Small units.** There are only 4 frameworks (3 scenarios each). LOFO trains
  on 9 scenarios, and the sign-flip test uses 12 scenarios, which are not
  independent within a framework.
- **Weak baseline.** TF-IDF n-grams cannot match synonyms across frameworks
  that use different vocabulary. The LOFO drop may partly reflect this
  representation rather than a general limit of text-only information. A
  stronger text baseline (e.g. a sentence-embedding model) was not tested; it
  would require new packages.
- **Text is constant across questions.** Text concordance is constant across
  questions, while the hidden-state value is an average over questions. The
  test treats each as one value per scenario.
- **Analysis 4 choices.** Analysis 4 tokenises the raw system-prompt text
  without the chat template, and uses one pooling choice (mean).

## Reproduce
```
cd versions/ASIM_LMEval_Benchmark && source scripts/env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$PY experiments/text_baseline_lofo_v1/run_text_lofo.py all --static   # ~30 s, CPU only
```

Requirements:
- The cached `full_scanner_v1` features (hash-checked on load).
- The local Hugging Face snapshots of both models, for Analysis 4 only.

Omit `--static` to run Analyses 1–3 only.
