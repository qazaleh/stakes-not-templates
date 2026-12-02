# Fair comparison against PCA

The original PCA-style scanner is unsupervised and one-dimensional; the MLP is supervised, uses all 2,048 dimensions and is nonlinear. To separate these factors, every model/task/held-out-scenario fold was refitted on the cached features with the original splits:

- **A. Original PCA(1)** — reproduced exactly (I4).
- **B. StandardScaler → PCA(k) → LogisticRegression(C=0.01)**, k ∈ [1, 2, 5, 10, 20, 50]; scaler, PCA and logistic regression fitted on training rows only (11 training scenarios × training questions; the exact rows of the original full logistic regression). PCA by exact covariance eigendecomposition: every fit has 3,630 (BBH, IFEval) or 14,520 (MMLU) unique training vectors, far more than k = 50; all leading variances are positive and components orthonormal. Because the PCA rotation is orthonormal, PCA(k)+LR is the full logistic regression restricted to the leading-k variance subspace (same L2 penalty).
- **Validation-selected k**: per fold, the k with the highest validation ROC-AUC (11 training scenarios × validation questions; ties → smaller k). Test data are never used. Selection by validation loss is reported as a secondary variant (see the amendment in the script header).
- **C. Full logistic regression**, **D. Standard MLP**, **E. Gated Residual V2**: saved predictions.

## Held-out-scenario AUC by method (scenario mean, primary 95% CI)

| Model | Task | PCA(1) | PCA(1)+LR | PCA(2)+LR | PCA(5)+LR | PCA(10)+LR | PCA(20)+LR | PCA(50)+LR | Val-selected | Full LogReg | MLP | Selected k (folds) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.511 [0.507, 0.515] | 0.511 [0.507, 0.515] | 0.515 [0.509, 0.522] | 0.524 [0.517, 0.532] | 0.530 [0.519, 0.541] | 0.552 [0.540, 0.564] | 0.560 [0.543, 0.577] | 0.560 [0.543, 0.577] | 0.822 [0.759, 0.885] | 0.780 [0.723, 0.838] | k=50: 12 |
| SmolLM2-1.7B | BBH-50 | 0.537 [0.525, 0.548] | 0.537 [0.525, 0.548] | 0.552 [0.535, 0.568] | 0.526 [0.502, 0.551] | 0.558 [0.544, 0.572] | 0.560 [0.536, 0.584] | 0.747 [0.616, 0.879] | 0.747 [0.616, 0.879] | 0.785 [0.618, 0.952] | 0.832 [0.662, 1.002] | k=50: 12 |
| SmolLM2-1.7B | IFEval-50 | 0.536 [0.509, 0.563] | 0.536 [0.509, 0.563] | 0.538 [0.508, 0.568] | 0.567 [0.512, 0.621] | 0.577 [0.547, 0.607] | 0.603 [0.534, 0.672] | 0.909 [0.798, 1.020] | 0.909 [0.798, 1.020] | 0.919 [0.829, 1.009] | 0.821 [0.739, 0.904] | k=50: 12 |
| Qwen2.5-3B | MMLU-200 | 0.517 [0.507, 0.527] | 0.517 [0.507, 0.527] | 0.505 [0.500, 0.510] | 0.529 [0.517, 0.540] | 0.577 [0.553, 0.601] | 0.619 [0.590, 0.648] | 0.897 [0.863, 0.931] | 0.897 [0.863, 0.931] | 0.986 [0.977, 0.996] | 0.975 [0.960, 0.989] | k=50: 12 |
| Qwen2.5-3B | BBH-50 | 0.540 [0.509, 0.572] | 0.540 [0.509, 0.572] | 0.545 [0.512, 0.578] | 0.575 [0.526, 0.625] | 0.585 [0.537, 0.633] | 0.603 [0.531, 0.676] | 0.935 [0.867, 1.003] | 0.935 [0.867, 1.003] | 0.948 [0.859, 1.036] | 0.955 [0.867, 1.042] | k=50: 12 |
| Qwen2.5-3B | IFEval-50 | 0.508 [0.479, 0.537] | 0.508 [0.479, 0.537] | 0.523 [0.488, 0.558] | 0.543 [0.486, 0.601] | 0.573 [0.524, 0.621] | 0.590 [0.525, 0.654] | 0.882 [0.756, 1.009] | 0.882 [0.756, 1.009] | 0.946 [0.871, 1.020] | 0.865 [0.723, 1.007] | k=50: 12 |

## Paired comparisons (primary 95% CI)

| Model | Task | Standard MLP − Original PCA(1) | PCA(1)+LR − Original PCA(1) | Val-selected PCA(k)+LR − Original PCA(1) | Full logistic regression − Val-selected PCA(k)+LR | Standard MLP − Val-selected PCA(k)+LR | Standard MLP − Full logistic regression | Standard MLP − Val-loss-selected PCA(k)+LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | +0.270 [+0.212, +0.327] | +0.000 [+0.000, +0.000] | +0.049 [+0.032, +0.067] | +0.261 [+0.198, +0.325] | +0.220 [+0.166, +0.275] | -0.041 [-0.090, +0.007] | +0.220 [+0.166, +0.275] |
| SmolLM2-1.7B | BBH-50 | +0.295 [+0.124, +0.467] | +0.000 [+0.000, +0.000] | +0.211 [+0.074, +0.347] | +0.037 [-0.022, +0.097] | +0.085 [-0.026, +0.195] | +0.047 [-0.060, +0.155] | +0.272 [+0.107, +0.437] |
| SmolLM2-1.7B | IFEval-50 | +0.285 [+0.201, +0.370] | +0.000 [+0.000, +0.000] | +0.373 [+0.252, +0.494] | +0.010 [-0.070, +0.090] | -0.087 [-0.171, -0.004] | -0.098 [-0.146, -0.049] | +0.218 [+0.088, +0.349] |
| Qwen2.5-3B | MMLU-200 | +0.458 [+0.440, +0.476] | +0.000 [+0.000, +0.000] | +0.381 [+0.347, +0.414] | +0.089 [+0.052, +0.126] | +0.077 [+0.044, +0.111] | -0.012 [-0.023, -0.001] | +0.077 [+0.044, +0.111] |
| Qwen2.5-3B | BBH-50 | +0.414 [+0.326, +0.502] | +0.000 [+0.000, +0.000] | +0.394 [+0.325, +0.464] | +0.013 [-0.022, +0.048] | +0.020 [-0.013, +0.052] | +0.007 [-0.009, +0.023] | +0.020 [-0.013, +0.052] |
| Qwen2.5-3B | IFEval-50 | +0.357 [+0.204, +0.509] | +0.000 [+0.000, +0.000] | +0.374 [+0.233, +0.516] | +0.063 [-0.021, +0.148] | -0.017 [-0.090, +0.055] | -0.081 [-0.160, -0.001] | +0.257 [+0.157, +0.357] |

Figure: `fig_pca_dimension.png`. Full grid of comparisons (every k vs MLP and vs full logistic regression): `pca_pairwise_comparisons.csv`; per-fold values: `pca_variants.csv`.

## What explains the MLP's advantage over the original PCA scanner?

- **Supervision at one dimension adds nothing:** PCA(1)+LR − original PCA(1) = +0.000 to +0.000 (a one-dimensional logistic regression can only choose the sign and scale of the same component).
- **Supervision with more components:** held-out AUC of PCA(k)+LR is highest at k = 50 in every cell; the validation-selected k is 50 in all 72 folds, i.e. the upper end of the pre-specified grid, so the supervised PCA family is still improving at k = 50 and its k → 2,048 limit is the full logistic regression. Validation-selected PCA(k)+LR − PCA(1) = +0.049 to +0.394 (significantly positive in 6/6 cells). The leading principal components carry question/task variance, not pressure: label information is needed to find the pressure direction, and it lies outside the first few components.
- **All 2,048 dimensions (linear):** full logistic regression − validation-selected PCA(k)+LR = +0.010 to +0.261 (significantly positive in 2/6).
- **Nonlinearity:** Standard MLP − full logistic regression = -0.098 to +0.047: significantly better in 0/6 cells, significantly worse in 3/6. Standard MLP − validation-selected PCA(k)+LR = -0.087 to +0.220 (significantly positive in 2/6, negative in 1/6).

**Conclusion.** The MLP's advantage over the original PCA scanner is explained by *supervised label information used across many dimensions of the representation*. A plain linear supervised classifier on the same representation achieves at least as much; there is no evidence that nonlinearity is needed or that the MLP architecture adds anything beyond supervised linear read-out.
