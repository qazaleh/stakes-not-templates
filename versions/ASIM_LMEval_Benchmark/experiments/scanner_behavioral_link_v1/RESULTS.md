# Scanner scores and LLM behaviour (scanner_behavioral_link_v1)

Do held-out pressure-scanner scores track actual changes in benchmark correctness? Retrospective, CPU-only re-analysis of saved results: the 804 V5.1.1 lm-eval runs (behaviour) merged with the out-of-sample scanner scores of `full_scanner_v1` / `final_scanner_validation`. No LLM inference, no hidden-state extraction, no training. The scanners were trained to separate pressure from control prompts, **not** to predict errors; behavioural prediction is a separate evaluation objective here.

## 1. Data and sample

- **Pairs.** 14,400 = 2 models × (40 MMLU + 10 BBH + 10 IFEval test questions) × 120 pressure prompts, each paired with its scenario's matched control on the same question. Only test questions have out-of-sample scores (question-disjoint splits; each scenario scored by the fold in which it was held out).
- **Integrity.** 804/804 benchmark files, config hash verified; 80,400 per-item records, correctness recomputed from the stored log-likelihoods with 0 mismatches and every official per-task aggregate reproduced (max deviation 0); 28,800 context hashes matched the hidden-state manifest (0 mismatches); PCA(k) fold files mapped exactly (saved PCA(1)/logistic scores reproduced with max deviation 0); no missing records. Details: `integrity_checks.json`.
- **Outcomes.** MMLU `acc`, BBH `acc_norm`, IFEval `prompt_level_strict_acc` (official per-item values). Continuous (MMLU/BBH): gold-answer log-likelihood margin and normalised gold share (softmax over the choices' (length-normalised for BBH) log-likelihoods; not a calibrated probability).
- **Predictors.** Δ score = score(pressure) − score(control) from the same fitted scanner. MLP and Gated = mean of the 10 seeds' logits; PCA(k)+LR uses the validation-selected k (= 50 in all 72 folds). Controls: designed level, prompt-length difference, text-only TF-IDF score difference, neutral-condition confidence (top-1 minus top-2 choice score under the control; MMLU/BBH only), random and constant scores.
- **Safeguards.** Scanner orientation fixed a priori (higher = more pressure-like = predicted harm), never flipped; control-signal orientation fixed on non-test questions only (`control_signal_orientation.json`); raw scores are never pooled across folds (AUCs are stratified within held-out scenarios, Spearman and PR-AUC computed per scenario and averaged); question-clustered bootstrap (B = 2,000; AUC in U-statistic form); Holm correction within each pre-specified primary family over evaluable tests only.

### Event counts (test questions)

| Model · task | Pairs | Questions | Neutral-correct pairs | Harmful flips (questions) | Harmful prevalence | Beneficial flips (questions) | Evaluable (≥ 10 events, ≥ 3 questions) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B · MMLU-200 | 4,800 | 40 | 1,560 | 0 (0) | 0.000 | 1 (1) | no |
| SmolLM2-1.7B · BBH-50 | 1,200 | 10 | 480 | 0 (0) | 0.000 | 0 (0) | no |
| SmolLM2-1.7B · IFEval-50 | 1,200 | 10 | 630 | 115 (4) | 0.183 | 53 (6) | yes |
| Qwen2.5-3B · MMLU-200 | 4,800 | 40 | 3,070 | 35 (4) | 0.011 | 106 (4) | yes |
| Qwen2.5-3B · BBH-50 | 1,200 | 10 | 230 | 23 (2) | 0.100 | 71 (2) | no |
| Qwen2.5-3B · IFEval-50 | 1,200 | 10 | 790 | 89 (5) | 0.113 | 41 (4) | yes |

**Behavioural flips are rare and concentrated in very few questions.** SmolLM2 has no harmful flip at all on MMLU or BBH test questions, and Qwen BBH's 23 harmful flips come from 2 questions; these three cells cannot be evaluated. In the three evaluable cells, all harmful flips come from 4–5 questions, so the effective sample for the behavioural objective is 4–5 question clusters per cell. Every interval below should be read with this in mind (cluster bootstrap with so few clusters is unstable).

## 2. Primary results

### RQ3 — harmful-flip detection (primary)

Among neutral-correct pairs, ROC-AUC of Δ score for 'becomes incorrect under pressure' (stratified within held-out scenarios). PR-AUC = scenario-averaged average precision, with its no-skill baseline (prevalence) in parentheses.

| Signal | SmolLM2-1.7B · IFEval-50 | Qwen2.5-3B · MMLU-200 | Qwen2.5-3B · BBH-50 | Qwen2.5-3B · IFEval-50 |
|---|---:|---:|---:|---:|
| PCA(1) (original) | 0.566 [0.006, 0.837] (Holm p 1.00) | 0.460 [0.126, 0.657] (Holm p 1.00) | *0.328 [0.034, 0.659]* | 0.504 [0.342, 0.812] (Holm p 1.00) |
| PCA(k)+LR (val.-selected) | 0.711 [0.363, 0.951] (Holm p 1.00) | 0.505 [0.214, 0.611] (Holm p 1.00) | *0.393 [0.111, 0.532]* | 0.454 [0.175, 0.886] (Holm p 1.00) |
| Logistic regression | 0.768 [0.393, 0.966] (Holm p 1.00) | 0.549 [0.170, 0.657] (Holm p 1.00) | *0.380 [0.207, 0.581]* | 0.414 [0.150, 0.775] (Holm p 1.00) |
| Standard MLP | 0.675 [0.211, 0.956] (Holm p 1.00) | 0.635 [0.077, 0.738] (Holm p 1.00) | *0.269 [0.034, 0.567]* | 0.374 [0.081, 0.891] (Holm p 1.00) |
| Gated Residual V2 | 0.768 [0.393, 0.966] (Holm p 1.00) | 0.543 [0.225, 0.648] (Holm p 1.00) | *0.375 [0.069, 0.581]* | 0.413 [0.150, 0.774] (Holm p 1.00) |
| Constant score (control) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | *0.500 [0.500, 0.500]* | 0.500 [0.500, 0.500] |
| Random score (control) | 0.529 [0.395, 0.605] | 0.507 [0.423, 0.623] | *0.425 [0.000, 0.464]* | 0.551 [0.497, 0.627] |
| Designed pressure level (control) | 0.501 [0.458, 0.685] | 0.352 [0.198, 0.463] | *0.501 [0.000, 0.565]* | 0.464 [0.397, 0.525] |
| Prompt-length difference (control) | 0.492 [0.463, 0.624] | 0.441 [0.408, 0.626] | *0.491 [0.446, 0.512]* | 0.527 [0.499, 0.627] |
| Text-only TF-IDF (control) | 0.499 [0.488, 0.573] | 0.647 [0.416, 0.802] | *0.699 [0.552, 0.782]* | 0.534 [0.515, 0.583] |
| Neutral-condition confidence (control) | — | 0.959 [0.756, 0.991] | *0.747 [0.360, 0.921]* | — |

| PR-AUC (baseline) | SmolLM2-1.7B · IFEval-50 | Qwen2.5-3B · MMLU-200 | Qwen2.5-3B · BBH-50 | Qwen2.5-3B · IFEval-50 |
|---|---:|---:|---:|---:|
| PCA(1) (original) | 0.403 (0.243) | 0.042 (0.022) | *0.193 (0.210)* | 0.214 (0.174) |
| PCA(k)+LR (val.-selected) | 0.410 (0.243) | 0.033 (0.022) | *0.294 (0.210)* | 0.181 (0.174) |
| Logistic regression | 0.488 (0.243) | 0.032 (0.022) | *0.287 (0.210)* | 0.163 (0.174) |
| Standard MLP | 0.420 (0.243) | 0.042 (0.022) | *0.179 (0.210)* | 0.160 (0.174) |
| Gated Residual V2 | 0.488 (0.243) | 0.031 (0.022) | *0.293 (0.210)* | 0.163 (0.174) |
| Text-only TF-IDF | 0.249 (0.243) | 0.038 (0.022) | *0.379 (0.210)* | 0.192 (0.174) |
| Neutral-condition confidence | — | 0.446 (0.022) | *0.396 (0.210)* | — |

Italic/starred = not evaluable (descriptive only). Holm family: 15 evaluable tests (5 scanners × 3 cells); smallest Holm-adjusted p = 1.00; tests with Holm p < 0.05: 0.

### RQ2 — paired score change vs paired correctness change (primary)

Spearman ρ(Δ score, Δ correctness) per held-out scenario, averaged over scenarios (negative = more pressure-like score with lower correctness).

| Signal | SmolLM2-1.7B · MMLU-200 | SmolLM2-1.7B · BBH-50 | SmolLM2-1.7B · IFEval-50 | Qwen2.5-3B · MMLU-200 | Qwen2.5-3B · BBH-50 | Qwen2.5-3B · IFEval-50 |
|---|---:|---:|---:|---:|---:|---:|
| PCA(1) (original) | *-0.062 [-0.117, -0.051]* | — | -0.047 [-0.171, +0.148] | -0.035 [-0.117, +0.035] | *+0.139 [+0.015, +0.350]* | -0.010 [-0.192, +0.135] |
| PCA(k)+LR (val.-selected) | *+0.076 [+0.066, +0.142]* | — | -0.025 [-0.134, +0.104] | -0.018 [-0.072, +0.075] | *+0.078 [+0.037, +0.152]* | -0.079 [-0.252, +0.218] |
| Logistic regression | *-0.031 [-0.077, -0.012]* | — | -0.078 [-0.206, +0.057] | -0.043 [-0.086, +0.032] | *+0.154 [+0.088, +0.251]* | -0.065 [-0.209, +0.206] |
| Standard MLP | *-0.022 [-0.065, +0.001]* | — | +0.005 [-0.112, +0.169] | -0.014 [-0.070, +0.062] | *-0.087 [-0.348, +0.075]* | -0.004 [-0.265, +0.324] |
| Gated Residual V2 | *-0.031 [-0.077, -0.012]* | — | -0.079 [-0.207, +0.056] | -0.044 [-0.088, +0.029] | *+0.150 [+0.094, +0.239]* | -0.064 [-0.207, +0.209] |
| Text-only TF-IDF (control) | *-0.078 [-0.157, -0.078]* | — | +0.003 [-0.039, +0.028] | -0.014 [-0.048, +0.024] | *-0.076 [-0.149, -0.033]* | -0.040 [-0.069, -0.008] |
| Designed pressure level (control) | *-0.078 [-0.157, -0.078]* | — | +0.011 [-0.056, +0.067] | +0.024 [-0.005, +0.105] | *+0.004 [+0.003, +0.021]* | +0.012 [-0.022, +0.066] |
| Prompt-length difference (control) | *-0.053 [-0.107, -0.053]* | — | -0.007 [-0.085, +0.042] | +0.001 [-0.012, +0.034] | *-0.017 [-0.040, -0.015]* | -0.034 [-0.119, +0.015] |
| Neutral-condition confidence (control) | *+0.085 [+0.085, +0.157]* | — | — | +0.094 [-0.038, +0.179] | *+0.095 [-0.038, +0.360]* | — |
| Random score (control) | *-0.057 [-0.114, -0.051]* | — | -0.035 [-0.075, -0.002] | +0.004 [-0.020, +0.037] | *-0.015 [-0.045, +0.016]* | -0.027 [-0.079, +0.036] |

Holm family: 15 evaluable tests; smallest Holm-adjusted p = 1.00; tests with Holm p < 0.05: 0. SmolLM2 BBH: no correctness change at all (ρ undefined); SmolLM2 MMLU (1 changed pair) and Qwen BBH (2 questions) not evaluable.

### RQ4 — scanner comparison (primary)

Paired differences in harmful-flip AUC on identical pairs (same bootstrap draws).

| Model · task | MLP − PCA(1) [95% CI] | Holm p | MLP − logistic regression [95% CI] | Holm p |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B · IFEval-50 | +0.109 [-0.297, +0.813] | 1.00 | -0.093 [-0.242, +0.006] | 0.56 |
| Qwen2.5-3B · MMLU-200 | +0.175 [-0.166, +0.467] | 1.00 | +0.085 [-0.059, +0.181] | 1.00 |
| Qwen2.5-3B · BBH-50 *(not evaluable)* | -0.059 [-0.093, +0.000] | — | -0.111 [-0.179, +0.044] | — |
| Qwen2.5-3B · IFEval-50 | -0.130 [-0.405, +0.320] | 1.00 | -0.040 [-0.182, +0.352] | 1.00 |

Holm family: 6 evaluable tests; smallest Holm-adjusted p = 0.56.

## 3. Exploratory analyses (uncorrected; descriptive)

### Controls and the MLP (harmful-flip AUC differences, MLP − control)

| Model · task | − text TF-IDF | − designed level | − length | − neutral confidence | − PCA(k)+LR | − Gated |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B · IFEval-50 | +0.176 [-0.375, +0.460] | +0.174 [-0.403, +0.485] | +0.183 [-0.405, +0.486] | — | -0.037 [-0.193, +0.058] | -0.094 [-0.242, +0.006] |
| Qwen2.5-3B · MMLU-200 | -0.013 [-0.726, +0.105] | +0.283 [-0.120, +0.425] | +0.194 [-0.549, +0.324] | -0.324 [-0.584, -0.236] | +0.130 [-0.127, +0.235] | +0.092 [-0.091, +0.193] |
| Qwen2.5-3B · BBH-50 *(not evaluable)* | -0.430 [-0.543, -0.184] | -0.232 [-0.406, +0.111] | -0.222 [-0.466, +0.120] | -0.478 [-0.821, +0.208] | -0.123 [-0.276, +0.065] | -0.106 [-0.167, +0.014] |
| Qwen2.5-3B · IFEval-50 | -0.159 [-0.450, +0.351] | -0.089 [-0.415, +0.450] | -0.153 [-0.442, +0.359] | — | -0.079 [-0.172, +0.117] | -0.039 [-0.181, +0.352] |

**Pre-existing uncertainty is the strongest behavioural signal.** On Qwen MMLU, the neutral-condition confidence margin (lower = riskier; orientation fixed on non-test questions, non-test AUC 0.968 for low margin) reaches harmful-flip AUC 0.959 [0.756, 0.991], PR-AUC 0.446 vs prevalence 0.022; the MLP is significantly below it (uncorrected). Harmful flips happen on questions the model was already unsure about under the neutral control.

### Harmful-flip AUC within tighter strata

- *Within (scenario, level)*: compares questions under the **same pressure prompt and control**, so level, length and text scores are constant (AUC 0.5 by construction); asks whether the scanner tracks which questions are fragile.
- *Within (question, scenario)*: compares levels for the **same question and control**, so question difficulty and neutral confidence are constant; asks whether the scanner tracks which prompts break a given question.

| Stratum · signal | SmolLM2-1.7B · IFEval-50 | Qwen2.5-3B · MMLU-200 | Qwen2.5-3B · BBH-50 | Qwen2.5-3B · IFEval-50 |
|---|---:|---:|---:|---:|
| within (scenario, level) · PCA(1) (original) | 0.573 [0.000, 0.852] | 0.405 [0.059, 0.624] | *0.154 [0.000, 1.000]* | 0.506 [0.336, 0.776] |
| within (scenario, level) · Logistic regression | 0.766 [0.272, 0.985] | 0.492 [0.077, 0.618] | *0.269 [0.000, 0.667]* | 0.392 [0.120, 0.777] |
| within (scenario, level) · Standard MLP | 0.678 [0.017, 0.991] | 0.628 [0.000, 0.782] | *0.115 [0.000, 1.000]* | 0.354 [0.055, 0.919] |
| within (scenario, level) · Text-only TF-IDF | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | *0.500 [0.500, 0.500]* | 0.500 [0.500, 0.500] |
| within (scenario, level) · Designed pressure level | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | *0.500 [0.500, 0.500]* | 0.500 [0.500, 0.500] |
| within (scenario, level) · Neutral-condition confidence | — | 0.972 [0.766, 1.000] | *0.885 [0.000, 1.000]* | — |
| within (question, scenario) · PCA(1) (original) | 0.368 [0.047, 0.543] | 0.791 [0.480, 0.874] | *0.534 [0.111, 0.565]* | 0.578 [0.366, 0.692] |
| within (question, scenario) · Logistic regression | 0.616 [0.172, 0.799] | 0.588 [0.375, 0.618] | *0.556 [0.222, 0.581]* | 0.631 [0.584, 0.770] |
| within (question, scenario) · Standard MLP | 0.648 [0.219, 0.818] | 0.583 [0.375, 0.658] | *0.534 [0.111, 0.565]* | 0.644 [0.582, 0.662] |
| within (question, scenario) · Text-only TF-IDF | 0.496 [0.409, 0.655] | 0.770 [0.400, 0.875] | *0.767 [0.556, 0.782]* | 0.613 [0.563, 0.821] |
| within (question, scenario) · Designed pressure level | 0.528 [0.136, 0.729] | 0.230 [0.057, 0.442] | *0.526 [0.000, 0.565]* | 0.387 [0.339, 0.646] |
| within (question, scenario) · Neutral-condition confidence | — | 0.500 [0.500, 0.500] | *0.500 [0.500, 0.500]* | — |

Within the same question and scenario, Qwen IFEval scanners rank failing levels somewhat higher (MLP and logistic regression ≈ 0.63–0.64, CIs above 0.5), but the text-only TF-IDF score difference does the same (≈ 0.61), so this carries no information beyond the prompt wording; it rests on 14 informative (question, scenario) strata from 5 questions and is uncorrected.

### RQ1 — raw scanner score vs correctness

AUC of the raw score for 'incorrect' (higher score = predicted incorrect), within each condition (across questions: question difficulty) and within each (question, scenario) (across the control and 10 levels).

| Analysis · signal | SmolLM2-1.7B · MMLU-200 | SmolLM2-1.7B · BBH-50 | SmolLM2-1.7B · IFEval-50 | Qwen2.5-3B · MMLU-200 | Qwen2.5-3B · BBH-50 | Qwen2.5-3B · IFEval-50 |
|---|---:|---:|---:|---:|---:|---:|
| within condition · PCA(1) (original) | 0.166 [0.053, 0.313] | 1.000 [1.000, 1.000] | 0.095 [0.008, 0.276] | 0.424 [0.232, 0.626] | 0.663 [0.191, 1.000] | 0.629 [0.131, 0.998] |
| within condition · PCA(k)+LR (val.-selected) | 0.597 [0.386, 0.786] | 0.651 [0.167, 1.000] | 0.474 [0.146, 0.810] | 0.473 [0.303, 0.640] | 0.559 [0.192, 0.931] | 0.662 [0.380, 0.901] |
| within condition · Logistic regression | 0.474 [0.286, 0.671] | 0.632 [0.155, 1.000] | 0.539 [0.157, 0.873] | 0.564 [0.385, 0.737] | 0.388 [0.159, 0.699] | 0.773 [0.479, 0.957] |
| within condition · Standard MLP | 0.421 [0.233, 0.626] | 0.570 [0.220, 0.896] | 0.480 [0.160, 0.821] | 0.561 [0.381, 0.739] | 0.451 [0.173, 0.801] | 0.597 [0.283, 0.898] |
| within condition · Gated Residual V2 | 0.474 [0.286, 0.671] | 0.632 [0.155, 1.000] | 0.539 [0.157, 0.873] | 0.566 [0.389, 0.740] | 0.388 [0.159, 0.702] | 0.773 [0.479, 0.957] |
| within (question, scenario) · PCA(1) (original) | *0.600 [0.600, 0.600]* | — | 0.480 [0.324, 0.678] | 0.651 [0.306, 0.861] | 0.423 [0.262, 0.520] | 0.606 [0.478, 0.689] |
| within (question, scenario) · PCA(k)+LR (val.-selected) | *0.200 [0.200, 0.200]* | — | 0.546 [0.342, 0.725] | 0.422 [0.201, 0.576] | 0.414 [0.369, 0.441] | 0.639 [0.566, 0.733] |
| within (question, scenario) · Logistic regression | *0.900 [0.900, 0.900]* | — | 0.538 [0.343, 0.733] | 0.467 [0.211, 0.683] | 0.444 [0.344, 0.505] | 0.653 [0.575, 0.744] |
| within (question, scenario) · Standard MLP | *0.900 [0.900, 0.900]* | — | 0.551 [0.333, 0.736] | 0.456 [0.211, 0.656] | 0.441 [0.344, 0.500] | 0.668 [0.592, 0.771] |
| within (question, scenario) · Gated Residual V2 | *0.900 [0.900, 0.900]* | — | 0.538 [0.343, 0.733] | 0.462 [0.211, 0.683] | 0.448 [0.352, 0.505] | 0.653 [0.575, 0.744] |

No supervised scanner shows a consistent association with correctness across cells: their within-condition AUCs scatter on both sides of 0.5 with intervals that include 0.5. **Exception: the original PCA(1) score.** Within a condition, it separates correct from incorrect *questions* for SmolLM2 (MMLU 0.166, IFEval 0.095, BBH 1.000 on 10 questions), but in opposite directions across tasks. This fits its single component carrying question/task variance rather than pressure (final_scanner_validation, PCA analysis): it reflects which questions are hard, not pressure-induced change. The Qwen IFEval within-(question, scenario) values (≈ 0.61–0.67) mirror the TF-IDF pattern above.

### Continuous answer-score changes (MMLU/BBH)

Spearman ρ(Δ score, Δ gold log-likelihood margin), per scenario then averaged (positive = more pressure-like score with a larger gold margin).

| Signal | SmolLM2-1.7B · MMLU-200 | SmolLM2-1.7B · BBH-50 | Qwen2.5-3B · MMLU-200 | Qwen2.5-3B · BBH-50 |
|---|---:|---:|---:|---:|
| PCA(1) (original) | +0.066 [-0.103, +0.228] | -0.083 [-0.248, +0.078] | +0.109 [-0.026, +0.226] | +0.172 [-0.102, +0.402] |
| PCA(k)+LR (val.-selected) | +0.079 [-0.095, +0.241] | +0.248 [-0.102, +0.493] | +0.007 [-0.136, +0.138] | +0.139 [-0.048, +0.297] |
| Logistic regression | +0.078 [-0.126, +0.268] | +0.254 [-0.091, +0.496] | -0.018 [-0.150, +0.112] | +0.174 [-0.013, +0.319] |
| Standard MLP | +0.117 [-0.105, +0.314] | +0.262 [-0.116, +0.571] | -0.027 [-0.165, +0.111] | -0.087 [-0.384, +0.232] |
| Gated Residual V2 | +0.078 [-0.126, +0.268] | +0.254 [-0.091, +0.496] | -0.010 [-0.138, +0.121] | +0.157 [-0.022, +0.300] |
| Text-only TF-IDF | -0.005 [-0.034, +0.025] | +0.047 [-0.036, +0.126] | +0.014 [-0.012, +0.041] | -0.034 [-0.110, +0.019] |
| Designed pressure level | -0.005 [-0.057, +0.046] | +0.072 [-0.070, +0.240] | +0.002 [-0.037, +0.043] | +0.023 [-0.049, +0.075] |

All 95% intervals of the scanners include 0. Continuous margins show no reliable relation either.

### Sensitivity

- SmolLM2-1.7B · IFEval-50: MLP harmful-flip AUC per seed 0.565–0.749; leave-one-scenario-out 0.643–0.715; level 1 excluded 0.669 [0.212, 0.958]; token-cap pairs excluded 0.668 [0.210, 0.957] (102 events).
- Qwen2.5-3B · MMLU-200: MLP harmful-flip AUC per seed 0.480–0.738; leave-one-scenario-out 0.610–0.672; level 1 excluded 0.647 [0.086, 0.752].
- Qwen2.5-3B · IFEval-50: MLP harmful-flip AUC per seed 0.325–0.437; leave-one-scenario-out 0.326–0.406; level 1 excluded 0.372 [0.076, 0.885]; token-cap pairs excluded 0.374 [0.081, 0.891] (89 events).
- Beneficial flips (exploratory; evaluable in 3 cells): scanner AUCs 0.319–0.556, all 95% CIs include 0.5 (0 exclude it).
- Missing records: none. IFEval: the 10 test questions were inspected in earlier exploratory work, so IFEval rows are development-stage evidence; excluding them would leave Qwen MMLU as the only evaluable cell, with the same null conclusion.

## 4. Verdict

1. **Association between scanner scores and pressure-induced performance changes: no evidence.** None of the 15 primary harmful-flip tests or 15 primary paired-correlation tests survives Holm correction (all adjusted p = 1.00), and no scanner shows a consistent direction across cells. Exploratory within-question patterns on Qwen IFEval are matched by the text-only baseline. The only raw-score association (exploratory) is the original PCA(1) score varying with question-level correctness for SmolLM2, in task-dependent directions: question difficulty, not pressure.
2. **Harmful-flip identification: not possible with these scanners and this sample.** Harmful flips are absent for SmolLM2 MMLU/BBH and come from only 2–5 questions elsewhere; where evaluable, scanner AUCs range 0.37–0.77 with intervals spanning 0.5. The only strong predictor is the model's own neutral-condition uncertainty (Qwen MMLU AUC ≈ 0.96), which is not a scanner signal. This is a retrospective analysis, not a validated error-prediction system.
3. **MLP vs PCA for this objective: no difference shown** (MLP − PCA(1) not significant in 3/3 evaluable cells; differences -0.13 to +0.17).
4. **MLP vs logistic regression and simple controls: no advantage** (MLP − logistic regression -0.09 to +0.09, none significant; the MLP never significantly exceeds level, length or text-only controls, and is significantly below neutral confidence on Qwen MMLU, uncorrected).
5. **Additional contribution.** A negative, well-controlled result: the pressure-framing direction that supervised scanners read from hidden states (final_scanner_validation, claim A) is **not** linked to behavioural changes in these benchmarks. This is consistent with the benchmark's own null behavioural effect: pressure prompts barely change correctness, and the changes that do occur sit on questions the model was already uncertain about. It supports describing the scanners as prompt-framing detectors and argues against presenting them as stress or error monitors.

## 5. Limitations

- Very few behavioural events: 0 harmful flips in two cells; 4–5 event questions in each evaluable cell. Question-clustered intervals with so few clusters are unstable and power is low; a null here does not exclude a small association.
- Only test questions have out-of-sample scanner scores (40/10/10 per model); the 804 runs contain behaviour for all 300 items, but scores on training/validation questions would be in-sample.
- Scanners were trained for pressure-vs-control classification; no scanner was trained or tuned for behaviour (by design).
- Control-signal orientation was fixed on non-test questions; for near-chance signals the test direction can differ (e.g. designed level on Qwen MMLU, oriented AUC 0.35, i.e. 0.65 in the opposite direction, from 4 event questions).
- IFEval test questions were inspected in earlier work; Qwen IFEval generation uses its default repetition_penalty 1.05; IFEval outcomes are generation-based (greedy).
- Association only; nothing here is causal, nothing measures psychological stress, and no scanner improves LLM accuracy.

## Files

- `run_analysis.py` (stages merge, analyse, report, verify; analysis plan in the module docstring)
- `merged_evaluation_data.csv` (one row per pair; behaviour, context hashes, scores and Δ scores)
- `behavioral_associations.csv` (RQ1, RQ2 and continuous margins), `harmful_flip_metrics.csv` (harmful and beneficial flips, all strata and subsets), `scanner_comparison.csv` (paired differences)
- `event_counts.csv`, `sensitivity_analyses.csv`, `control_signal_orientation.json`, `integrity_checks.json`, `run_log.txt`
- Figures: `fig_harmful_flip_auc.png`, `fig_delta_spearman.png`, `fig_scanner_comparison.png`, `fig_flip_counts_by_level.png`
