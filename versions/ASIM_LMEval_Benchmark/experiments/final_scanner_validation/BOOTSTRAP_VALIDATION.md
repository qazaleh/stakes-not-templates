# Bootstrap validation

## 1. The original estimand

For one held-out scenario with n test questions, the scanner produces a control score C_b and ten pressure scores P_{a,l} (levels l = 1–10) per question. The original AUC is the pooled Mann–Whitney statistic over all pressure–control pairs, θ = Σ_{a,b,l} cmp(P_{a,l}, C_b) / (L n²) with cmp = 1, ½, 0. The control is stored once per question; repeating it once per level (the pair-aligned arrays) leaves θ unchanged (unit test T2, integrity I7). The reported value is the mean over the 12 held-out scenarios, and for neural methods the mean over the 10 seeds; because θ is linear in the comparison matrix M[a,b] = Σ_l cmp(P_{a,l}, C_b), these means are θ of the averaged matrix.

θ mixes two kinds of pairs: the n *within-question* pairs (a = b; weight 1/n) and the n(n−1) *cross-question* pairs (a ≠ b; weight 1−1/n): θ = (1/n)·D + (1−1/n)·O, where D is the within-question AUC (pressure vs the same question's control) and O the cross-question AUC.

## 2. What the original bootstrap did and why its intervals were shifted

Test questions were resampled with replacement (one draw shared by all methods, scenarios and seeds — correctly clustered and paired) and θ was recomputed treating the k copies of a question as k distinct questions. Pairs between two copies of the same question are then counted as cross-question pairs although they are within-question comparisons; their weight becomes Σ c_a²/(Σ c_a)² ≈ 2/n instead of 1/n (the bootstrap of a V-statistic rather than the U-statistic). The bootstrap distribution is therefore centred near θ + (1/n)(1−1/n)(D − O), not θ (unit test T8 confirms the formula).

In the real data the shift is large exactly where D ≫ O. Example — SmolLM2 · BBH · PCA(1): D = 0.862, O = 0.501, predicted shift +0.0325, observed shift of the original bootstrap mean +0.0326; the original 95% interval [0.543, 0.615] excludes its own point estimate 0.537.

Across all 156 absolute-AUC rows of the original methods and the text baseline, the original intervals exclude their point estimate in 16 rows; the corrected bootstrap intervals in 0.

**Which quantities are affected.** Absolute AUC intervals are shifted by (1/n)(1−1/n)(D−O). A paired difference θ_A − θ_B is shifted by (1/n)(1−1/n)[(D_A−O_A) − (D_B−O_B)]: it cancels only when both methods have the same within-vs-cross gap. PCA(1) has a large gap (its score is dominated by question identity), the supervised scanners a small one, so the original intervals for *supervised − PCA* differences were shifted downwards (conservative), and absolute PCA intervals upwards.

## 3. Corrected procedure (documented change)

* Same clustering (test questions, resampled within task; every sampled question keeps all its scenarios, levels, control and seeds), same pairing (one draw shared by all methods), seeds averaged — never resampled.
* In each resample θ* = (1/n)·D* + (1−1/n)·O*, where D* averages the within-question comparison over the drawn copies and O* averages only pairs of copies of *different original* questions. This preserves the estimand and its fixed within/cross weighting and removes the unintended k² weighting (bootstrap of the U-statistic).
* 5,000 replicates, `numpy.random.default_rng(20261128)` per task (the first 2,000 replicates are the original draws, verified in I15). Synthetic unit tests T1–T8 (repeated question draws, duplicated controls, brute-force comparison, order invariance, level subsets) all pass.
* Small-sample calibration. Simulated question-clustered data (question random effect shared by a question's pressure and control scores; n = 10 and 40) give the following 95% coverage of the estimand:

| n | Quantity | Configuration | original_percentile | corrected_percentile | corrected_expanded | jackknife_t |
|---|---:|---:|---:|---:|---:|---:|
| 10 | absolute AUC | extreme question effect (as observed for PCA: D~0.86, O~0.52) | 0.736 | 0.918 | 0.922 | 0.938 |
| 10 | absolute AUC | moderate question effect | 0.916 | 0.908 | 0.920 | 0.946 |
| 10 | absolute AUC | no question effect | 0.914 | 0.892 | 0.910 | 0.946 |
| 10 | absolute AUC | strong question effect | 0.920 | 0.898 | 0.908 | 0.956 |
| 10 | paired difference | extreme question effect - no question effect | 0.934 | 0.898 | 0.910 | 0.950 |
| 10 | paired difference | strong question effect - no question effect | 0.926 | 0.900 | 0.912 | 0.954 |
| 40 | absolute AUC | extreme question effect (as observed for PCA: D~0.86, O~0.52) | 0.800 | 0.984 | 0.988 | 0.976 |
| 40 | absolute AUC | moderate question effect | 0.928 | 0.920 | 0.920 | 0.940 |
| 40 | absolute AUC | no question effect | 0.940 | 0.940 | 0.940 | 0.944 |
| 40 | absolute AUC | strong question effect | 0.940 | 0.940 | 0.940 | 0.960 |
| 40 | paired difference | extreme question effect - no question effect | 0.932 | 0.944 | 0.948 | 0.948 |
| 40 | paired difference | strong question effect - no question effect | 0.952 | 0.952 | 0.952 | 0.964 |

In the configuration that matches the observed PCA behaviour (n = 10), the original percentile intervals cover 0.736 and exclude their own point estimate in 15% of datasets; corrected percentile intervals are centred but somewhat narrow at n = 10. Pre-stated rule (synthetic data only): among procedures centred on the point estimate in every synthetic configuration (max |mean shift| < 0.002), the one with coverage closest to 0.95 on average. **Primary interval: `jackknife_t`** (point ± t₉ or t₃₉ × leave-one-question-out jackknife SE, the delete-one analogue of the paired cluster resampling). The 5,000-replicate corrected bootstrap (percentile and small-sample expanded) is reported alongside in `corrected_bootstrap.csv` / `corrected_statistical_comparisons.csv`.

## 4. Recalculated intervals (in-task, levels 1–10)

| Model | Task | Method | AUC | Original (2,000) | Corrected bootstrap (5,000) | Primary (jackknife_t) | D / O |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | Original PCA(1) | 0.511 | [0.512, 0.525] | [0.507, 0.516] | [0.507, 0.515] | 0.764 / 0.504 |
| SmolLM2-1.7B | MMLU-200 | Full logistic regression | 0.822 | [0.769, 0.887] | [0.764, 0.884] | [0.759, 0.885] | 1.000 / 0.817 |
| SmolLM2-1.7B | MMLU-200 | Standard MLP | 0.780 | [0.734, 0.841] | [0.729, 0.838] | [0.723, 0.838] | 1.000 / 0.775 |
| SmolLM2-1.7B | MMLU-200 | Gated Residual V2 | 0.822 | [0.769, 0.887] | [0.764, 0.884] | [0.759, 0.885] | 1.000 / 0.817 |
| SmolLM2-1.7B | BBH-50 | Original PCA(1) | 0.537 | [0.543, 0.615] | [0.527, 0.545] | [0.525, 0.548] | 0.862 / 0.501 |
| SmolLM2-1.7B | BBH-50 | Full logistic regression | 0.785 | [0.723, 0.935] | [0.683, 0.965] | [0.618, 0.952] | 1.000 / 0.761 |
| SmolLM2-1.7B | BBH-50 | Standard MLP | 0.832 | [0.738, 0.960] | [0.699, 0.958] | [0.662, 1.002] | 1.000 / 0.814 |
| SmolLM2-1.7B | BBH-50 | Gated Residual V2 | 0.785 | [0.723, 0.935] | [0.683, 0.965] | [0.618, 0.952] | 1.000 / 0.761 |
| SmolLM2-1.7B | IFEval-50 | Original PCA(1) | 0.536 | [0.510, 0.616] | [0.514, 0.561] | [0.509, 0.563] | 0.755 / 0.512 |
| SmolLM2-1.7B | IFEval-50 | Full logistic regression | 0.919 | [0.853, 0.982] | [0.829, 0.981] | [0.829, 1.009] | 1.000 / 0.910 |
| SmolLM2-1.7B | IFEval-50 | Standard MLP | 0.821 | [0.782, 0.907] | [0.753, 0.891] | [0.739, 0.904] | 1.000 / 0.802 |
| SmolLM2-1.7B | IFEval-50 | Gated Residual V2 | 0.919 | [0.853, 0.982] | [0.829, 0.981] | [0.829, 1.009] | 1.000 / 0.910 |
| Qwen2.5-3B | MMLU-200 | Original PCA(1) | 0.517 | [0.509, 0.534] | [0.508, 0.527] | [0.507, 0.527] | 0.662 / 0.513 |
| Qwen2.5-3B | MMLU-200 | Full logistic regression | 0.986 | [0.976, 0.995] | [0.976, 0.995] | [0.977, 0.996] | 1.000 / 0.986 |
| Qwen2.5-3B | MMLU-200 | Standard MLP | 0.975 | [0.960, 0.987] | [0.959, 0.987] | [0.960, 0.989] | 1.000 / 0.974 |
| Qwen2.5-3B | MMLU-200 | Gated Residual V2 | 0.987 | [0.977, 0.995] | [0.976, 0.995] | [0.977, 0.996] | 1.000 / 0.986 |
| Qwen2.5-3B | BBH-50 | Original PCA(1) | 0.540 | [0.520, 0.619] | [0.517, 0.574] | [0.509, 0.572] | 0.758 / 0.516 |
| Qwen2.5-3B | BBH-50 | Full logistic regression | 0.948 | [0.889, 0.996] | [0.873, 0.996] | [0.859, 1.036] | 1.000 / 0.942 |
| Qwen2.5-3B | BBH-50 | Standard MLP | 0.955 | [0.897, 0.997] | [0.881, 0.996] | [0.867, 1.042] | 1.000 / 0.950 |
| Qwen2.5-3B | BBH-50 | Gated Residual V2 | 0.949 | [0.893, 0.996] | [0.878, 0.995] | [0.864, 1.034] | 1.000 / 0.943 |
| Qwen2.5-3B | IFEval-50 | Original PCA(1) | 0.508 | [0.467, 0.561] | [0.480, 0.527] | [0.479, 0.537] | 0.603 / 0.498 |
| Qwen2.5-3B | IFEval-50 | Full logistic regression | 0.946 | [0.890, 0.992] | [0.874, 0.992] | [0.871, 1.020] | 1.000 / 0.940 |
| Qwen2.5-3B | IFEval-50 | Standard MLP | 0.865 | [0.783, 0.968] | [0.752, 0.962] | [0.723, 1.007] | 0.998 / 0.850 |
| Qwen2.5-3B | IFEval-50 | Gated Residual V2 | 0.946 | [0.890, 0.992] | [0.874, 0.992] | [0.871, 1.020] | 1.000 / 0.940 |

D / O = within-question / cross-question AUC. Jackknife-t intervals are symmetric and are not range-restricted, so for absolute AUCs near 1 their upper limit can exceed 1.0; they are reported unclipped. The inferential conclusions rest on the paired differences below.

## 5. Paired comparisons (in-task, levels 1–10)

| Model | Task | Comparison | Δ | Original (2,000) | Corrected bootstrap | Primary (jackknife_t) | Primary conclusion | Changed vs original? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | Standard MLP − Original PCA(1) | +0.270 | [+0.218, +0.323] | [+0.218, +0.328] | [+0.212, +0.327] | a > b | no |
| SmolLM2-1.7B | MMLU-200 | Full logistic regression − Original PCA(1) | +0.311 | [+0.252, +0.370] | [+0.253, +0.374] | [+0.247, +0.375] | a > b | no |
| SmolLM2-1.7B | MMLU-200 | Gated Residual V2 − Original PCA(1) | +0.311 | [+0.252, +0.370] | [+0.253, +0.374] | [+0.247, +0.375] | a > b | no |
| SmolLM2-1.7B | MMLU-200 | Standard MLP − Full logistic regression | -0.041 | [-0.086, +0.004] | [-0.088, +0.005] | [-0.090, +0.007] | inconclusive | no |
| SmolLM2-1.7B | MMLU-200 | Gated Residual V2 − Full logistic regression | +0.000 | [-0.000, +0.000] | [-0.000, +0.000] | [-0.000, +0.000] | inconclusive | no |
| SmolLM2-1.7B | MMLU-200 | Gated Residual V2 − Standard MLP | +0.041 | [-0.004, +0.086] | [-0.005, +0.088] | [-0.007, +0.090] | inconclusive | no |
| SmolLM2-1.7B | BBH-50 | Standard MLP − Original PCA(1) | +0.295 | [+0.153, +0.391] | [+0.159, +0.423] | [+0.124, +0.467] | a > b | no |
| SmolLM2-1.7B | BBH-50 | Full logistic regression − Original PCA(1) | +0.248 | [+0.133, +0.370] | [+0.144, +0.427] | [+0.077, +0.418] | a > b | no |
| SmolLM2-1.7B | BBH-50 | Gated Residual V2 − Original PCA(1) | +0.248 | [+0.133, +0.370] | [+0.144, +0.427] | [+0.077, +0.418] | a > b | no |
| SmolLM2-1.7B | BBH-50 | Standard MLP − Full logistic regression | +0.047 | [-0.036, +0.129] | [-0.040, +0.148] | [-0.060, +0.155] | inconclusive | no |
| SmolLM2-1.7B | BBH-50 | Gated Residual V2 − Full logistic regression | -0.000 | [-0.000, +0.000] | [-0.000, +0.000] | [-0.000, +0.000] | inconclusive | no |
| SmolLM2-1.7B | BBH-50 | Gated Residual V2 − Standard MLP | -0.047 | [-0.129, +0.036] | [-0.148, +0.040] | [-0.155, +0.060] | inconclusive | no |
| SmolLM2-1.7B | IFEval-50 | Standard MLP − Original PCA(1) | +0.285 | [+0.199, +0.358] | [+0.214, +0.358] | [+0.201, +0.370] | a > b | no |
| SmolLM2-1.7B | IFEval-50 | Full logistic regression − Original PCA(1) | +0.383 | [+0.272, +0.449] | [+0.288, +0.451] | [+0.286, +0.480] | a > b | no |
| SmolLM2-1.7B | IFEval-50 | Gated Residual V2 − Original PCA(1) | +0.383 | [+0.272, +0.449] | [+0.288, +0.451] | [+0.286, +0.480] | a > b | no |
| SmolLM2-1.7B | IFEval-50 | Standard MLP − Full logistic regression | -0.098 | [-0.130, -0.045] | [-0.149, -0.049] | [-0.146, -0.049] | a < b | no |
| SmolLM2-1.7B | IFEval-50 | Gated Residual V2 − Full logistic regression | +0.000 | [+0.000, +0.000] | [+0.000, +0.000] | [-0.000, +0.000] | inconclusive | yes |
| SmolLM2-1.7B | IFEval-50 | Gated Residual V2 − Standard MLP | +0.098 | [+0.045, +0.130] | [+0.049, +0.149] | [+0.049, +0.146] | a > b | no |
| Qwen2.5-3B | MMLU-200 | Standard MLP − Original PCA(1) | +0.458 | [+0.434, +0.471] | [+0.439, +0.474] | [+0.440, +0.476] | a > b | no |
| Qwen2.5-3B | MMLU-200 | Full logistic regression − Original PCA(1) | +0.470 | [+0.448, +0.480] | [+0.453, +0.483] | [+0.454, +0.485] | a > b | no |
| Qwen2.5-3B | MMLU-200 | Gated Residual V2 − Original PCA(1) | +0.470 | [+0.448, +0.480] | [+0.454, +0.483] | [+0.455, +0.485] | a > b | no |
| Qwen2.5-3B | MMLU-200 | Standard MLP − Full logistic regression | -0.012 | [-0.024, -0.003] | [-0.024, -0.002] | [-0.023, -0.001] | a < b | no |
| Qwen2.5-3B | MMLU-200 | Gated Residual V2 − Full logistic regression | +0.000 | [-0.000, +0.001] | [-0.000, +0.001] | [-0.000, +0.001] | inconclusive | no |
| Qwen2.5-3B | MMLU-200 | Gated Residual V2 − Standard MLP | +0.012 | [+0.003, +0.024] | [+0.002, +0.024] | [+0.001, +0.023] | a > b | no |
| Qwen2.5-3B | BBH-50 | Standard MLP − Original PCA(1) | +0.414 | [+0.327, +0.461] | [+0.339, +0.470] | [+0.326, +0.502] | a > b | no |
| Qwen2.5-3B | BBH-50 | Full logistic regression − Original PCA(1) | +0.407 | [+0.318, +0.454] | [+0.330, +0.465] | [+0.318, +0.496] | a > b | no |
| Qwen2.5-3B | BBH-50 | Gated Residual V2 − Original PCA(1) | +0.409 | [+0.322, +0.455] | [+0.334, +0.464] | [+0.323, +0.494] | a > b | no |
| Qwen2.5-3B | BBH-50 | Standard MLP − Full logistic regression | +0.007 | [-0.006, +0.019] | [-0.007, +0.022] | [-0.009, +0.023] | inconclusive | no |
| Qwen2.5-3B | BBH-50 | Gated Residual V2 − Full logistic regression | +0.002 | [-0.001, +0.005] | [-0.002, +0.006] | [-0.003, +0.007] | inconclusive | no |
| Qwen2.5-3B | BBH-50 | Gated Residual V2 − Standard MLP | -0.006 | [-0.018, +0.009] | [-0.021, +0.011] | [-0.023, +0.012] | inconclusive | no |
| Qwen2.5-3B | IFEval-50 | Standard MLP − Original PCA(1) | +0.357 | [+0.240, +0.470] | [+0.237, +0.462] | [+0.204, +0.509] | a > b | no |
| Qwen2.5-3B | IFEval-50 | Full logistic regression − Original PCA(1) | +0.438 | [+0.341, +0.507] | [+0.356, +0.494] | [+0.349, +0.526] | a > b | no |
| Qwen2.5-3B | IFEval-50 | Gated Residual V2 − Original PCA(1) | +0.437 | [+0.341, +0.507] | [+0.356, +0.494] | [+0.349, +0.526] | a > b | no |
| Qwen2.5-3B | IFEval-50 | Standard MLP − Full logistic regression | -0.081 | [-0.130, -0.015] | [-0.149, -0.017] | [-0.160, -0.001] | a < b | no |
| Qwen2.5-3B | IFEval-50 | Gated Residual V2 − Full logistic regression | -0.000 | [-0.000, +0.000] | [-0.000, +0.000] | [-0.000, +0.000] | inconclusive | no |
| Qwen2.5-3B | IFEval-50 | Gated Residual V2 − Standard MLP | +0.081 | [+0.015, +0.130] | [+0.017, +0.149] | [+0.001, +0.160] | a > b | no |

## 6. Does the correction change any conclusion?

Yes, for 7 of 216 main comparison rows (all scopes and both analyses):

| Model | Source → target | Analysis | Comparison | Δ | Original | Primary |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | mmlu → ifeval | sensitivity_excl_level_1 | standard_mlp - pca | +0.0835 | [+0.0017, +0.2320] | [-0.0036, +0.1707] |
| SmolLM2-1.7B | ifeval → bbh | primary_levels_1_10 | gated_residual_v2 - standard_mlp | +0.0268 | [+0.0000, +0.0806] | [-0.0219, +0.0755] |
| SmolLM2-1.7B | ifeval → ifeval | primary_levels_1_10 | gated_residual_v2 - linear | +0.0001 | [+0.0000, +0.0003] | [-0.0001, +0.0003] |
| Qwen2.5-3B | mmlu → bbh | primary_levels_1_10 | standard_mlp - linear | -0.0892 | [-0.1384, -0.0055] | [-0.1826, +0.0041] |
| Qwen2.5-3B | mmlu → bbh | primary_levels_1_10 | gated_residual_v2 - standard_mlp | +0.0893 | [+0.0037, +0.1410] | [-0.0062, +0.1848] |
| Qwen2.5-3B | mmlu → bbh | sensitivity_excl_level_1 | standard_mlp - linear | -0.0891 | [-0.1385, -0.0050] | [-0.1830, +0.0049] |
| Qwen2.5-3B | mmlu → bbh | sensitivity_excl_level_1 | gated_residual_v2 - standard_mlp | +0.0892 | [+0.0038, +0.1406] | [-0.0068, +0.1852] |

Main comparison rows where the three corrected procedures disagree on whether the CI excludes 0: 6.
These rows are listed in `corrected_statistical_comparisons.csv` (`corrected_procedures_agree = False`) and are treated as inconclusive in the claims.

No significance is claimed when the primary interval includes 0. The statistical method was fixed by the synthetic calibration before the real-data intervals were inspected and was not chosen for stronger significance.
