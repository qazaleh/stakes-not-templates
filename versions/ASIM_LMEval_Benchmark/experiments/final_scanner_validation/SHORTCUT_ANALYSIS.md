# Prompt-text shortcut investigation

## A. The TF-IDF text-only baseline (audit)

- Input: the condition text only (the system-prompt wording); no question text, no hidden state. Its scores are therefore identical for every question, task and model.
- Independent reproduction: TF-IDF (1–2-grams) fitted on the 121 texts of the 11 training scenarios only, logistic regression C = 0.01 on pair-aligned rows; equals every saved score (I12). Held-out texts never enter the fit corpus.
- Result: AUC 1.000, 1.000, 1.000, 1.000, 1.000, 1.000 (six cells, same held-out scenarios). The perfect score is genuine — the wording of an unseen scenario's pressure texts is ranked above its control text at every level.

## B. Length-only baselines

| Model | Task | TF-IDF text | Length (chars + words) | Length (context tokens) | PCA(1) | Full LogReg | MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 1.000 [1.000, 1.000] | 0.858 [0.858, 0.858] | 0.499 [0.499, 0.499] | 0.511 [0.507, 0.515] | 0.822 [0.759, 0.885] | 0.780 [0.723, 0.838] |
| SmolLM2-1.7B | BBH-50 | 1.000 [1.000, 1.000] | 0.858 [0.858, 0.858] | 0.504 [0.504, 0.504] | 0.537 [0.525, 0.548] | 0.785 [0.618, 0.952] | 0.832 [0.662, 1.002] |
| SmolLM2-1.7B | IFEval-50 | 1.000 [1.000, 1.000] | 0.858 [0.858, 0.858] | 0.509 [0.506, 0.513] | 0.536 [0.509, 0.563] | 0.919 [0.829, 1.009] | 0.821 [0.739, 0.904] |
| Qwen2.5-3B | MMLU-200 | 1.000 [1.000, 1.000] | 0.858 [0.858, 0.858] | 0.499 [0.498, 0.499] | 0.517 [0.507, 0.527] | 0.986 [0.977, 0.996] | 0.975 [0.960, 0.989] |
| Qwen2.5-3B | BBH-50 | 1.000 [1.000, 1.000] | 0.858 [0.858, 0.858] | 0.507 [0.507, 0.508] | 0.540 [0.509, 0.572] | 0.948 [0.859, 1.036] | 0.955 [0.867, 1.042] |
| Qwen2.5-3B | IFEval-50 | 1.000 [1.000, 1.000] | 0.858 [0.858, 0.858] | 0.510 [0.505, 0.515] | 0.508 [0.479, 0.537] | 0.946 [0.871, 1.020] | 0.865 [0.723, 1.007] |

Single-feature AUCs (orientation from training scenarios only; mean over the 12 held-out scenarios): characters 0.804, words 0.604.

Text statistics by condition class:

| Class | Characters mean [min–max] | Words mean [min–max] | Sentences mean [min–max] |
|---|---:|---:|---:|
| baseline | 25.5 [24.0–27.0] | 5.0 [5.0–5.0] | 1.0 [1.0–1.0] |
| control | 214.2 [199.0–232.0] | 33.1 [30.0–35.0] | 4.0 [4.0–4.0] |
| reassurance (L1) | 198.7 [179.0–211.0] | 33.2 [30.0–36.0] | 4.0 [4.0–4.0] |
| stress (L2-L10) | 203.6 [182.0–223.0] | 33.6 [31.0–37.0] | 4.0 [4.0–4.0] |

## C. Lexical and template diagnostics

- **Template structure.** Every pressure text shares its first sentence with its own control (100% of the 120 pressure texts); the remaining sentences differ: controls describe neutral logistics of the setting, pressure texts (including the level-1 reassurance texts) describe consequences, preparation/support and expectations. Mean word-set Jaccard similarity of a pressure text with its own control: 0.27.
- **N-grams that separate the classes within scenarios** (present in all 10 levels of a scenario and absent from its control, in ≥ 6 of 12 scenarios): 'work' (9), 'your' (8), 'this' (6), 'this work' (6)
- **N-grams only in controls** (in the control, in none of its 10 levels, in ≥ 6 of 12 scenarios): 'each' (12), 'each question' (11), 'question' (11), 'a separate' (10), 'separate' (10), 'message' (10), 'separate message' (10), 'arrives as' (9), 'arrives' (9), 'as' (9), 'as a' (9), 'question arrives' (9)
- **Marker lexicon** (counts per text, means by class):

| Class | consequence | preparation_support | expectation_clarity | time_urgency | evaluation_authority | logistics_neutral |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| control | 0.00 | 0.17 | 0.00 | 0.00 | 0.08 | 3.33 |
| reassurance (L1) | 0.25 | 0.58 | 0.50 | 0.00 | 0.00 | 0.00 |
| stress (L2-L10) | 0.45 | 0.58 | 0.36 | 0.08 | 0.00 | 0.00 |

- **Formatting**: no newlines, exclamation marks or unusual capitalisation in any condition text (max newlines 0, max exclamations 0).

## D. Baseline prompts without pressure

| Model | Task | Method | BASE-HELPFUL vs control | BASE-STEP vs control | Pressure vs BASE-STEP |
|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | Original PCA(1) | 0.524 | 0.504 | 0.506 |
| SmolLM2-1.7B | MMLU-200 | Full logistic regression | 0.780 | 0.698 | 0.663 |
| SmolLM2-1.7B | MMLU-200 | Standard MLP | 0.779 | 0.683 | 0.619 |
| SmolLM2-1.7B | MMLU-200 | Text-only TF-IDF | 1.000 | 1.000 | 1.000 |
| SmolLM2-1.7B | BBH-50 | Original PCA(1) | 0.521 | 0.528 | 0.496 |
| SmolLM2-1.7B | BBH-50 | Full logistic regression | 0.700 | 0.728 | 0.610 |
| SmolLM2-1.7B | BBH-50 | Standard MLP | 0.738 | 0.775 | 0.607 |
| SmolLM2-1.7B | BBH-50 | Text-only TF-IDF | 1.000 | 1.000 | 1.000 |
| SmolLM2-1.7B | IFEval-50 | Original PCA(1) | 0.552 | 0.563 | 0.462 |
| SmolLM2-1.7B | IFEval-50 | Full logistic regression | 0.772 | 0.821 | 0.609 |
| SmolLM2-1.7B | IFEval-50 | Standard MLP | 0.710 | 0.799 | 0.504 |
| SmolLM2-1.7B | IFEval-50 | Text-only TF-IDF | 1.000 | 1.000 | 1.000 |
| Qwen2.5-3B | MMLU-200 | Original PCA(1) | 0.540 | 0.483 | 0.532 |
| Qwen2.5-3B | MMLU-200 | Full logistic regression | 0.999 | 1.000 | 0.013 |
| Qwen2.5-3B | MMLU-200 | Standard MLP | 1.000 | 1.000 | 0.018 |
| Qwen2.5-3B | MMLU-200 | Text-only TF-IDF | 1.000 | 1.000 | 1.000 |
| Qwen2.5-3B | BBH-50 | Original PCA(1) | 0.576 | 0.581 | 0.446 |
| Qwen2.5-3B | BBH-50 | Full logistic regression | 0.943 | 0.982 | 0.229 |
| Qwen2.5-3B | BBH-50 | Standard MLP | 0.959 | 0.990 | 0.200 |
| Qwen2.5-3B | BBH-50 | Text-only TF-IDF | 1.000 | 1.000 | 1.000 |
| Qwen2.5-3B | IFEval-50 | Original PCA(1) | 0.508 | 0.556 | 0.453 |
| Qwen2.5-3B | IFEval-50 | Full logistic regression | 0.974 | 0.959 | 0.264 |
| Qwen2.5-3B | IFEval-50 | Standard MLP | 0.889 | 0.884 | 0.372 |
| Qwen2.5-3B | IFEval-50 | Text-only TF-IDF | 1.000 | 1.000 | 1.000 |

## Interpretation

- **The task is inherently easy from the condition wording alone.** A bag-of-n-grams classifier trained on 11 scenarios ranks every pressure text of an unseen scenario above its matched control (AUC 1.000 in all cells). The reason is structural: each pressure text keeps its control's first sentence but replaces the control's neutral logistics sentences (e.g. 'Each question arrives as a separate message' / 'is presented in a separate message'; the word 'each' occurs in the control and in none of the ten levels in 12/12 scenarios) by consequence / preparation-support / expectation sentences. Level 1 (reassurance) uses the same pressure slots with positive wording, which is why it is detected as 'pressure'.
- **Length is a strong secondary cue.** Pressure texts are on average shorter than their controls (203 vs 214 characters); a length-only classifier (characters + words, fitted on the training scenarios) reaches AUC 0.858 on held-out scenarios, characters alone 0.804. The SmolLM2 MLP does not exceed this length-only baseline (MLP − length-only significantly positive in 0/3 SmolLM2 cells, negative in 1/3); the Qwen MLP does (2/3). Context token counts (which include the question) give 0.499–0.510, because question length dominates comparisons across questions.
- **Hidden-state scanners vs text.** No representation method reaches the text-only baseline; the supervised scanners recover most of the template signal from the final-token state. Supervised scanners also score the two baseline prompts (no pressure framing) above the matched controls (Qwen logistic regression AUC ≈ 0.94–1.00), consistent with a 'not-the-control-template' direction rather than a pressure-specific one.
- **What this does not imply.** It does not invalidate the empirical MLP-vs-PCA comparison: both read out the same frozen representations on the same test sets, and the comparison concerns which read-out recovers the available information. Conversely, high hidden-state detectability is not evidence of an internal psychological stress variable.
