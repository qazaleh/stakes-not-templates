# Generalisation robustness

## Held-out scenarios (in-task; levels 1–10)

| Model | Task | MLP wins | Ties (±0.01) | PCA wins | MLP − PCA range | Mean seed SD per scenario | Fold×seed runs MLP > PCA | Scenarios MLP > / < LogReg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 12 | 0 | 0 | +0.180 to +0.327 | 0.008 | 100% | 0/12 |
| SmolLM2-1.7B | BBH-50 | 12 | 0 | 0 | +0.260 to +0.361 | 0.022 | 100% | 12/0 |
| SmolLM2-1.7B | IFEval-50 | 12 | 0 | 0 | +0.223 to +0.358 | 0.036 | 100% | 0/12 |
| Qwen2.5-3B | MMLU-200 | 12 | 0 | 0 | +0.413 to +0.493 | 0.003 | 100% | 0/5 |
| Qwen2.5-3B | BBH-50 | 12 | 0 | 0 | +0.369 to +0.448 | 0.006 | 100% | 3/0 |
| Qwen2.5-3B | IFEval-50 | 12 | 0 | 0 | +0.192 to +0.449 | 0.014 | 100% | 0/12 |

Per-scenario values (PCA, logistic regression, MLP mean/SD/min/max, Gated, validation-selected PCA(k)+LR): `scenario_generalization.csv`; figure `fig_scenario_generalization.png`.

## Cross-task transfer (frozen source scanners; levels 1–10)

| Model | Source → target | PCA(1) | LogReg | MLP | Gated | MLP in-task (target) | MLP degradation | MLP − PCA [CI] | MLP − LogReg [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 → BBH-50 | 0.504 | 0.650 | 0.638 | 0.650 | 0.832 | -0.194 | +0.133 [+0.040, +0.227] | -0.013 [-0.067, +0.041] |
| SmolLM2-1.7B | MMLU-200 → IFEval-50 | 0.505 | 0.573 | 0.584 | 0.573 | 0.821 | -0.237 | +0.079 [-0.006, +0.164] | +0.011 [-0.024, +0.047] |
| SmolLM2-1.7B | BBH-50 → MMLU-200 | 0.536 | 0.606 | 0.589 | 0.606 | 0.780 | -0.191 | +0.053 [+0.023, +0.083] | -0.016 [-0.034, +0.001] |
| SmolLM2-1.7B | BBH-50 → IFEval-50 | 0.431 | 0.633 | 0.632 | 0.633 | 0.821 | -0.190 | +0.200 [+0.115, +0.286] | -0.002 [-0.085, +0.082] |
| SmolLM2-1.7B | IFEval-50 → MMLU-200 | 0.504 | 0.552 | 0.539 | 0.552 | 0.780 | -0.241 | +0.035 [+0.029, +0.041] | -0.013 [-0.024, -0.003] |
| SmolLM2-1.7B | IFEval-50 → BBH-50 | 0.487 | 0.611 | 0.584 | 0.611 | 0.832 | -0.248 | +0.097 [+0.065, +0.130] | -0.027 [-0.075, +0.022] |
| Qwen2.5-3B | MMLU-200 → BBH-50 | 0.569 | 0.831 | 0.741 | 0.831 | 0.955 | -0.213 | +0.172 [+0.029, +0.316] | -0.089 [-0.183, +0.004] |
| Qwen2.5-3B | MMLU-200 → IFEval-50 | 0.517 | 0.645 | 0.638 | 0.646 | 0.865 | -0.227 | +0.121 [+0.017, +0.226] | -0.007 [-0.078, +0.064] |
| Qwen2.5-3B | BBH-50 → MMLU-200 | 0.481 | 0.703 | 0.689 | 0.702 | 0.975 | -0.286 | +0.208 [+0.170, +0.246] | -0.014 [-0.032, +0.004] |
| Qwen2.5-3B | BBH-50 → IFEval-50 | 0.503 | 0.631 | 0.609 | 0.631 | 0.865 | -0.256 | +0.106 [+0.030, +0.182] | -0.022 [-0.057, +0.012] |
| Qwen2.5-3B | IFEval-50 → MMLU-200 | 0.526 | 0.619 | 0.648 | 0.619 | 0.975 | -0.327 | +0.122 [+0.084, +0.160] | +0.029 [+0.006, +0.051] |
| Qwen2.5-3B | IFEval-50 → BBH-50 | 0.618 | 0.658 | 0.670 | 0.658 | 0.955 | -0.285 | +0.052 [-0.088, +0.192] | +0.012 [-0.092, +0.116] |

Degradation = cross-task AUC − AUC of the scanner trained on the target task (same held-out scenario and target test questions). Figure: `fig_cross_task.png`.

## Seed robustness (Standard MLP, in-task)

| Model | Task | Mean | SD | Min | Max | PCA(1) | LogReg | Seeds > PCA | Seeds > LogReg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | 0.780 | 0.007 | 0.768 | 0.793 | 0.511 | 0.822 | 100% | 0% |
| SmolLM2-1.7B | BBH-50 | 0.832 | 0.018 | 0.803 | 0.857 | 0.537 | 0.785 | 100% | 100% |
| SmolLM2-1.7B | IFEval-50 | 0.821 | 0.032 | 0.758 | 0.860 | 0.536 | 0.919 | 100% | 0% |
| Qwen2.5-3B | MMLU-200 | 0.975 | 0.002 | 0.971 | 0.978 | 0.517 | 0.986 | 100% | 0% |
| Qwen2.5-3B | BBH-50 | 0.955 | 0.005 | 0.948 | 0.961 | 0.540 | 0.948 | 100% | 100% |
| Qwen2.5-3B | IFEval-50 | 0.865 | 0.011 | 0.846 | 0.883 | 0.508 | 0.946 | 100% | 0% |

Seeds are repeated optimisation trials on the same data, not independent test populations; they are averaged before any interval is computed.

## Level sensitivity (reassurance level 1 excluded at test time)

| Model | Task | MLP − PCA, levels 1–10 | MLP − PCA, levels 2–10 | MLP − LogReg, 1–10 | MLP − LogReg, 2–10 |
|---|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | MMLU-200 | +0.270 [+0.212, +0.327] | +0.271 [+0.214, +0.329] | -0.041 [-0.090, +0.007] | -0.042 [-0.090, +0.007] |
| SmolLM2-1.7B | BBH-50 | +0.295 [+0.124, +0.467] | +0.296 [+0.125, +0.467] | +0.047 [-0.060, +0.155] | +0.048 [-0.061, +0.156] |
| SmolLM2-1.7B | IFEval-50 | +0.285 [+0.201, +0.370] | +0.287 [+0.203, +0.371] | -0.098 [-0.146, -0.049] | -0.097 [-0.146, -0.048] |
| Qwen2.5-3B | MMLU-200 | +0.458 [+0.440, +0.476] | +0.458 [+0.440, +0.476] | -0.012 [-0.023, -0.001] | -0.012 [-0.024, -0.001] |
| Qwen2.5-3B | BBH-50 | +0.414 [+0.326, +0.502] | +0.415 [+0.328, +0.502] | +0.007 [-0.009, +0.023] | +0.008 [-0.008, +0.024] |
| Qwen2.5-3B | IFEval-50 | +0.357 [+0.204, +0.509] | +0.359 [+0.208, +0.509] | -0.081 [-0.160, -0.001] | -0.081 [-0.160, -0.001] |

## Summary

- **Held-out scenarios (in-task):** the MLP beats PCA(1) in all 12 held-out scenarios of every cell (fold × seed runs with MLP > PCA: 100%); the per-scenario advantage ranges from +0.180 to +0.493.
- **Cross-task transfer:** MLP − PCA on the target task is significantly positive in 10/12 source→target pairs and negative in 0/12, but transfer AUCs (0.539–0.741) are far below in-task AUCs (degradation vs a target-trained MLP -0.327 to -0.190); in transfer the MLP is significantly better than logistic regression in 1/12 pairs and worse in 1/12. In-task generalisation (new questions, new scenario, same benchmark) is strong; transfer to a different benchmark is weak.
- **Seeds:** in every cell at least 100% of the ten MLP seeds have a scenario-mean AUC above PCA(1).
- **Level sensitivity:** excluding level 1 leaves MLP − PCA significantly positive in 6/6 cells with essentially unchanged size; the conclusion does not depend on the reassurance level.
