# Stakes, Not Templates: A Matched-Contrast Scanner for Psychological Pressure in LLM Representations

Qazaleh Afrough · M.Sc. Computer Engineering, Bahçeşehir University · ARI5004 Deep Learning, Fall 2026

## Overview

This project studies how psychological pressure in prompts is represented in the hidden states of
large language models (LLMs). An existing approach (StressPrompt, AAAI 2025) detects this pressure
using principal component analysis (PCA). We test this approach with a controlled prompt dataset,
two instruction-tuned LLMs and three benchmarks. The PCA-based scanner performs close to chance on
held-out data, because most variation in the hidden states comes from the questions, not from the
prompts. Supervised scanners perform much better, but they largely reflect differences in prompt
wording rather than the level of pressure. We propose a stakes scanner that compares low-pressure
and high-pressure versions of the same prompt, so that only the stakes change. It ranks pressure
levels correctly in 85-89% of cases and significantly outperforms both PCA and MLP scanners. Larger
pressure differences cause larger changes in the model's output distribution, but they do not
reliably change benchmark accuracy.

## Main results

- Accuracy: pressure minus matched-neutral accuracy is between -1.9 and +2.1 points in all 6 model-benchmark settings; every 95% confidence interval includes zero.
- Binary detection (pressure vs. matched neutral, ROC-AUC on held-out scenarios): PCA scanner 0.51-0.54; logistic regression 0.79-0.99; MLP 0.78-0.98. The MLP is never significantly better than logistic regression and is significantly worse in 3 of 6 settings.
- Lexical confound: a text-only TF-IDF classifier reaches ROC-AUC 1.000 in every setting; prompt length alone reaches 0.858.
- Stakes scanner: level concordance 0.850-0.890 (PCA 0.38-0.58, MLP 0.55-0.60, prompt length 0.73; Holm-adjusted p = 0.006 against each); level 10 ranked above level 1 in 99.5-100% of held-out pairs. A text-only stakes classifier reaches 0.937.
- Stakes vs. template direction: cosine similarity -0.04, -0.02, +0.02 and +0.32 (SmolLM2 MMLU, SmolLM2 BBH, Qwen MMLU, Qwen BBH).
- Leave-one-framework-out (exploratory): stakes scanner 0.76-0.83 on average; text-only stakes classifier 0.68; differences not significant after Holm correction (adjusted p = 0.10-0.14).
- Output change: the level-1-to-10 output divergence is 25-55% of the divergence between two neutral prompts; level distance correlates with output divergence (Spearman 0.32-0.39, Holm-adjusted p = 0.002); no consistent direction in accuracy or gold-answer margin.
- Activation intervention: removing the template direction does not restore neutral outputs (not significant); exploratory: for Qwen on BBH the learned edit moves the output about twice as much as a random edit (Holm-adjusted p = 0.013).

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
└── versions/
    ├── ASIM_LMEval_Benchmark/
    ├── V5.1_StressPrompt_Paired_Dataset/
    ├── LM_Harness_Baseline_Validation/        (not included)
    ├── BBH_IFEval_Preflight/
    ├── MMLU200_Generative_Eval_V5.1.1/
    ├── StressPrompt_MMLU_Pilot_V5.1/
    └── StressPrompt_Performance_200Q/
```

Root files:

- `README.md`: this file.
- `requirements.txt`: exact package versions of the main environment.
- `.gitignore`: files kept out of the repository (environments, caches, hidden-state features).

`versions/ASIM_LMEval_Benchmark/` is the main project:

- `asim_bench/`: the benchmark code (configuration, items, harness, checkpoints, runner).
- `scripts/`: environment setup, freezing, verification, smoke test, benchmark runs, analysis and result writing.
- `frozen/`: frozen benchmark items, prompt conditions, few-shot examples and lm-eval task definitions.
- `results/`: per-run benchmark outputs for MMLU, BBH and IFEval, summary tables and figures.
- `experiments/`: one folder per scanner experiment (listed below).
- `logs/`: benchmark run logs.
- `work/`: verification and smoke-test outputs (dataset cache hashes, rendered examples, expected context hashes).
- `tests/`: checkpoint tests.
- `.hf_home/`: local Hugging Face dataset cache used offline.
- `EVALUATION_CONFIG.json`: frozen evaluation configuration and its hash.
- `RESULTS.md`: benchmark results.
- `REPRODUCIBILITY.md`: pinned identities, item provenance and reproduction commands.
- `verification_results.json`: output of `scripts/verify.py`.

Experiment folders in `versions/ASIM_LMEval_Benchmark/experiments/`:

- `full_scanner_pilot_100`: pilot of hidden-state extraction on 100 inputs per model (50 matched pressure/neutral pairs: MMLU 20, BBH 15, IFEval 15); later experiments reuse its code.
- `full_scanner_v1`: extraction of the 80,400 hidden states and the binary scanners over 72 held-out folds.
- `contrastive_multiseed_v1`: contrastive MLP ablation.
- `gated_residual_v1`, `gated_residual_v2`: gated residual scanner ablations.
- `final_scanner_validation`: corrected statistics, supervised PCA, shortcut baselines and integrity audit.
- `scanner_behavioral_link_v1`: scanner scores versus answer correctness and harmful flips.
- `dual_objective_scanner_v1`: multi-task MLP for pressure and answer correctness.
- `counterfactual_pressure_scanner_v1`: activation intervention.
- `stakes_template_decomposition_v1`: stakes scanner, output decomposition and dose-response.
- `text_baseline_lofo_v1`: text-only and word-embedding baselines under leave-one-framework-out (exploratory).

`full_scanner_v1/run_full_scanner.py` imports code (not results) from `contrastive_multiseed_v1` and `gated_residual_v2`.

Other folders:

- `versions/V5.1_StressPrompt_Paired_Dataset/`: generation and validation of the prompt dataset (4 frameworks x 3 scenarios x 10 levels, plus one matched neutral prompt per scenario).
- `versions/LM_Harness_Baseline_Validation/`: location of the Python environment (`.venv`, not included in the repository).
- Source files read by `scripts/build_frozen.py` and `scripts/verify.py`. These folder names are fixed because the frozen code refers to them by path.
  - `versions/BBH_IFEval_Preflight/`: `BBH_SUBSET_50.csv`, `IFEVAL_SUBSET_50.csv`, `outputs/bbh_baseline_qwen2.5-3b-instruct.jsonl`, `outputs/ifeval_baseline_qwen2.5-3b-instruct.jsonl`.
  - `versions/MMLU200_Generative_Eval_V5.1.1/`: `frozen/CONDITIONS.jsonl`, `frozen/MMLU_200_MANIFEST.jsonl`.
  - `versions/StressPrompt_MMLU_Pilot_V5.1/`: `question_map.csv`.
  - `versions/StressPrompt_Performance_200Q/`: `QUESTION_MANIFEST.csv`.

## Environment

- Hardware: one NVIDIA GeForce RTX 2080 Ti (11 GB); models run in FP16 with frozen weights.
- Main environment: `versions/LM_Harness_Baseline_Validation/.venv` (not included). Python 3.12.3, torch 2.9.1 (CUDA 12.8), transformers 4.57.6, datasets 5.0.1, accelerate 1.16.0, tokenizers 0.22.2, lm-eval 0.4.13 (tag v0.4.13, commit ddd67220430a2470529f25fd5c05a576ca1057a0, installed non-editable with the [hf,math] extras). Exact package versions: `requirements.txt`.
- IFEval dependencies (langdetect, immutabledict, NLTK punkt_tab) live in `versions/ASIM_LMEval_Benchmark/deps/` (not included).
- Prompt-dataset scripts (`versions/V5.1_StressPrompt_Paired_Dataset/generation/build.py` and `validation/validate.py`) use the same main environment. Run them without sourcing `env.sh` and with `HF_HUB_OFFLINE=1`, so that the tokenizers are read from the local Hugging Face cache.
- Models (pinned revisions): Qwen/Qwen2.5-3B-Instruct `aa8e72537993ba99e69dfaafa59ed015b17504d1`; HuggingFaceTB/SmolLM2-1.7B-Instruct `31b70e2e869a7173562077fd711b654946d38674`.
- Datasets (pinned revisions): cais/mmlu `c30699e8356da336a370243923dbaf21066bb9fe`; SaylorTwift/bbh `b5306be6f827cfafbb545ff5a51f96916029b0fd`; google/IFEval `966cd89545d6b6acfd7638bc708b98261ca58e84`.
- All runs are offline: `HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Data

- Prompt conditions: 134 (120 pressure prompts, 12 matched neutral prompts, 2 general baselines: "you are a helpful assistant" and "let's think step by step"), in `versions/ASIM_LMEval_Benchmark/frozen/CONDITIONS.jsonl`. A condition ID names the framework, the scenario and, for pressure prompts, the level. For example, `V5.1-SCT-A-L01-P` is the level-1 pressure prompt of scenario A in the SCT framework, and `V5.1-SCT-A-C` is the matched neutral prompt of the same scenario. The two baselines are `BASE-HELPFUL` and `BASE-STEP`.
- Benchmark items: MMLU 200 questions from 52 subjects (5-shot), BBH 50 questions from 24 subtasks (3-shot), IFEval 50 prompts (0-shot), in `frozen/MMLU_200.jsonl`, `frozen/BBH_50.jsonl`, `frozen/IFEVAL_50.jsonl`.
- Hidden states: the last input token, at `hidden_states[16]` for SmolLM2 (24 layers) and `hidden_states[24]` for Qwen (36 layers), 2,048 dimensions, 80,400 vectors. They are not included (about 330 MB); `experiments/full_scanner_v1/feature_manifest.jsonl` stores the SHA-256 of every shard and vector, and `experiments/full_scanner_v1/run_full_extraction.py` regenerates them (GPU).

## Reproduce

Step 1 starts at the repository root. Steps 2 and 3 run inside `versions/ASIM_LMEval_Benchmark/`.

1. Environment:

   ```bash
   cd versions/ASIM_LMEval_Benchmark
   source scripts/env.sh
   export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
   ```

2. Benchmark, as in `REPRODUCIBILITY.md`:

   ```bash
   $PY scripts/build_frozen.py                    # items, conditions, task-definition snapshot, config hash
   $PY scripts/verify.py                          # 12 CPU checks; about 10 minutes
   $PY scripts/smoke.py run qwen2.5-3b-instruct   # GPU smoke test
   $PY scripts/smoke.py run smollm2-1.7b-instruct
   $PY scripts/smoke.py report
   scripts/run_all.sh                             # full benchmark; resumable; then analyze.py + write_results.py
   ```

   `scripts/run_all.sh` runs `scripts/run.py` for the 6 benchmark-model jobs, then `scripts/analyze.py` and `scripts/write_results.py`. The full benchmark runs about 22.5 hours in total.

3. Experiments, in this order:

   1. `full_scanner_pilot_100`:

      ```bash
      $PY experiments/full_scanner_pilot_100/run_pilot.py sample      # manifest only (CPU)
      $PY experiments/full_scanner_pilot_100/run_pilot.py run         # sample + verify + extract both models + analyse
      $PY experiments/full_scanner_pilot_100/run_pilot.py package     # ZIP + read-back
      ```

   2. `full_scanner_v1`, first the hidden-state extraction (GPU; about 2.35 hours), then the scanners (CPU):

      ```bash
      $PY experiments/full_scanner_v1/run_full_extraction.py smoke
      $PY experiments/full_scanner_v1/run_full_extraction.py run       # both models (resumable) + verify
      $PY experiments/full_scanner_v1/run_full_extraction.py verify
      $PY experiments/full_scanner_v1/run_full_scanner.py smoke
      $PY experiments/full_scanner_v1/run_full_scanner.py run         # all folds (resumable) + analyse
      $PY experiments/full_scanner_v1/run_full_scanner.py analyse
      $PY experiments/full_scanner_v1/run_full_scanner.py package
      ```

   3. `contrastive_multiseed_v1`:

      ```bash
      $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py check     # structural assertions (CPU)
      $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py extract   # 800 hidden states (GPU, resumable)
      $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py smoke
      $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py run
      $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py package
      ```

   4. `gated_residual_v1`:

      ```bash
      $PY experiments/gated_residual_v1/run_gated_residual.py check
      $PY experiments/gated_residual_v1/run_gated_residual.py smoke
      $PY experiments/gated_residual_v1/run_gated_residual.py run
      $PY experiments/gated_residual_v1/run_gated_residual.py package
      ```

   5. `gated_residual_v2`:

      ```bash
      $PY experiments/gated_residual_v2/run_gated_residual_v2.py check
      $PY experiments/gated_residual_v2/run_gated_residual_v2.py smoke
      $PY experiments/gated_residual_v2/run_gated_residual_v2.py run
      $PY experiments/gated_residual_v2/run_gated_residual_v2.py package
      ```

   6. `final_scanner_validation` (stages `tests`, `folds`, `analyse`, `verify`; `all` runs them in order):

      ```bash
      $PY experiments/final_scanner_validation/run_final_validation.py all
      ```

   7. `scanner_behavioral_link_v1` (CPU only):

      ```bash
      $PY experiments/scanner_behavioral_link_v1/run_analysis.py all        # merge -> analyse -> report -> verify
      ```

   8. `dual_objective_scanner_v1`:

      ```bash
      $PY experiments/dual_objective_scanner_v1/run_experiment.py prepare
      $PY experiments/dual_objective_scanner_v1/run_experiment.py smoke
      $PY experiments/dual_objective_scanner_v1/run_experiment.py run       # 72 folds (resumable)
      $PY experiments/dual_objective_scanner_v1/run_experiment.py analyse
      $PY experiments/dual_objective_scanner_v1/run_experiment.py report
      $PY experiments/dual_objective_scanner_v1/run_experiment.py verify
      ```

   9. `counterfactual_pressure_scanner_v1` (activation intervention; about 93 minutes):

      ```bash
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py baseline     # CPU: stored output shifts
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py directions   # CPU: folds + 240 directions
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py preflight <model>
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py run <model>  # resumable
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py analyse
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py report
      $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py verify
      ```

   10. `stakes_template_decomposition_v1` (CPU only):

       ```bash
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py prespec   # writes the pre-specified tests first
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py outputs
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py lexical   # exploratory edit-distance control
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py decode
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py behaviour
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py intervention
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py report
       $PY experiments/stakes_template_decomposition_v1/run_analysis.py verify
       ```

   11. `text_baseline_lofo_v1` (CPU only; about 26 seconds):

       ```bash
       export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
       $PY experiments/text_baseline_lofo_v1/run_text_lofo.py all
       $PY experiments/text_baseline_lofo_v1/run_text_lofo.py all --static
       ```

Several experiments check `git status` and fail if the repository has uncommitted changes. Commit or stash changes before re-running them.

## Results files

Paths are relative to `versions/ASIM_LMEval_Benchmark/`.

| Report item | File |
|---|---|
| Accuracy table | `results/summary/OVERALL.csv` |
| Binary detection table | `experiments/final_scanner_validation/shortcut_baselines.csv` |
| Stakes-level ordering table and figure | `experiments/stakes_template_decomposition_v1/stakes_decoding.csv` |
| Stakes vs. template cosine | `experiments/stakes_template_decomposition_v1/direction_summary.csv` |
| Leave-one-framework-out figure | `experiments/stakes_template_decomposition_v1/framework_generalization.csv` and `experiments/text_baseline_lofo_v1/` |
| Output divergence figure | `experiments/stakes_template_decomposition_v1/output_decomposition.csv` |
| Dose-response tests | `experiments/stakes_template_decomposition_v1/output_stakes_tests.csv` |
| Activation intervention | `experiments/stakes_template_decomposition_v1/intervention_sensitivity.csv` and `experiments/counterfactual_pressure_scanner_v1/` |

Each experiment folder has a results file with full details (RESULTS.md; PILOT_REPORT.md for full_scanner_pilot_100; FINAL_RESULTS.md for final_scanner_validation).

## Verification and integrity

- `scripts/verify.py` runs 12 checks:
  - `0_frozen_config_current`
  - `1_items_200_50_50`
  - `2_conditions_134`
  - `3_installed_task_configs`
  - `4_fewshot_examples`
  - `5_native_chat_rendering`
  - `6_condition_text_only_difference`
  - `7_ifeval_multiturn_flag_irrelevant`
  - `8_task_definitions_frozen`
  - `9_dataset_unchanged`
  - `10_checkpoint_resume_tests`
  - `11_dataset_cache_hashed`
- `EVALUATION_CONFIG.json` stores the frozen configuration and its hash; every stored run file records the configuration hash and the code hash.
- Six experiments (final_scanner_validation and every experiment after it in the order above) also write integrity_checks.json.
- Stored run records (configuration files and logs) contain the folder paths that were used when the experiments ran. These records are kept unchanged.

## Limitations

- Two small instruction-tuned models; one layer per model; the last input token only.
- 300 benchmark questions, reused under many prompts.
- Pressure levels were designed, not rated by human participants; they measure designed stakes, not psychological stress.
- Within the same framework, a text classifier orders the levels better than the hidden states; the cross-framework result is exploratory.
- IFEval test questions were inspected during development.
- One intervention strength at one layer, in FP16.

## Reference

G. Shen, D. Zhao, A. Bao, X. He, Y. Dong and Y. Zeng. StressPrompt: Does Stress Impact
Large Language Models and Human Performance Similarly? Proceedings of the AAAI Conference on
Artificial Intelligence, 39(1):711-719, 2025.
