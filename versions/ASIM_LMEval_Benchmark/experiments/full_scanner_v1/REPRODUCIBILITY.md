# Reproducing `full_scanner_v1`

## Inputs (read-only)

- **Frozen benchmark:** ASIM × lm-eval 0.4.13.
  - Config hash: `b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf`.
  - Sources: `EVALUATION_CONFIG.json`, `frozen/` (items, conditions), `results/` (per-condition records with `ctx_sha256` and `n_ctx_tokens`).
- **Models:** pinned local snapshots, loaded in FP16 through the benchmark's HFLM loader `asim_bench.harness.load_lm`.

  | Model | Revision | Representation |
  |---|---|---|
  | SmolLM2-1.7B-Instruct | `31b70e2e869a7173562077fd711b654946d38674` | `hidden_states[16]` |
  | Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `hidden_states[24]` |

- **Reused code**, imported from the completed experiments and not modified:
  - `full_scanner_pilot_100/run_pilot.py`: layer rule, record loading, item identities, integrity snapshot.
  - `contrastive_multiseed_v1/run_contrastive_multiseed.py`:
    - `ScoreNet`;
    - `train_one('standard_neural')`;
    - `auc_np`, `set_seeds`, `state_sha`;
    - IFEval question keys.
  - `gated_residual_v2/run_gated_residual_v2.py`: `FrozenLinear`, `GatedResidual`, `train_one`, `residual_state_sha`, `buf_sha`.
- **Reused vectors:** 891 SmolLM2 IFEval vectors and 100 Qwen vectors, from the contrastive cache and the pilot cache.
  - Each was accepted only after checking model revision, layer, dimension, vector SHA-256, context hash against the benchmark record, and that its float32 values are exactly representable in float16.
  - The first 3 reused vectors per source were recomputed and are bit-identical.

## Environment

- **Software:**
  - Python venv: `versions/LM_Harness_Baseline_Validation/.venv`, activated via `source scripts/env.sh`, which sets `$PY`.
  - Versions: torch 2.9.1+cu128, transformers 4.57.6, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1. Exact versions are in `experiment_config.json`.
- **Hardware:** NVIDIA GeForce RTX 2080 Ti (11 GB), with the benchmark's 10.5 GB per-process limit (`GpuGuard`). The CPU has 20 logical cores.
- **Network:** everything runs offline with `HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Commands

```bash
cd versions/ASIM_LMEval_Benchmark && source scripts/env.sh
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# stage 1: 80,400 representations (resumable; one OS process per model; longest-context preflight)
$PY experiments/full_scanner_v1/run_full_extraction.py smoke    # optional: 2 shards, resume + corruption test
$PY experiments/full_scanner_v1/run_full_extraction.py run      # or: experiments/full_scanner_v1/launch_extraction.sh
$PY experiments/full_scanner_v1/run_full_extraction.py verify   # -> feature_manifest.jsonl, extraction_summary.csv

# stage 2: scanners (resumable per fold; deterministic CPU, 1 thread per worker)
$PY experiments/full_scanner_v1/run_full_scanner.py smoke       # optional: one fold, 1 seed, repeat bit-identical
$PY experiments/full_scanner_v1/run_full_scanner.py run --workers 14   # or: launch_scanner.sh; runs analyse at the end
$PY experiments/full_scanner_v1/run_full_scanner.py analyse     # tables, bootstrap, figures, RESULTS.md
$PY experiments/full_scanner_v1/run_full_scanner.py package     # ASIM_FULL_SCANNER_RESULTS.zip
```

Both launch scripts wrap the run in `systemd-inhibit --what=sleep:idle:handle-lid-switch` and are started with `setsid nohup`, so they survive remote-session disconnects. tmux and screen are not installed on this machine.

## Feature shards (not in git)

- **Layout:** `features/<model>/<benchmark>/<condition>.npy`.
  - Each file is a float16 array of shape (n_items, 2048), with rows in frozen item order.
  - Each has a `.json` sidecar holding per-record metadata, per-record feature SHA-256 and the npy SHA-256.
- **Size and storage:** about 330 MB in total. They are kept only on the university machine: there is no git-lfs, and `.git` is already about 0.5 GB.
- **Hash records:** `feature_manifest.jsonl`, which is in git, has one line per vector (80,400 lines). Each line holds:
  - the key, model, revision, task, item identity, condition, role, scenario and level;
  - the layer, context hash and token count;
  - the feature SHA-256, the shard path and row, and the shard SHA-256.
- **Rebuilding:** re-running stage 1 regenerates the shards. Contexts are rebuilt from the frozen benchmark and checked against every record. The extraction is deterministic: reused vectors were bit-identical to fresh forward passes.

## Determinism and resumption

- **Extraction:**
  - Each shard is written to a temp file, fsync'd and atomically renamed; the JSON sidecar goes last and marks completion.
  - On restart, every shard is re-verified: hash, shape, finiteness, metadata, and context hashes against the benchmark records. Only missing or invalid shards are re-extracted. Invalid shards are moved to `features/_invalid/`, never deleted.
- **Scanner:**
  - Each of the 72 model/task/fold jobs is written atomically to `_work/folds/*.pkl`, together with a fingerprint.
  - The fingerprint covers the protocol constants, the hashes of the reused scripts, the split table and the feature manifest. A fold is reused only if its fingerprint matches.
  - `torch.use_deterministic_algorithms(True)` and 1 torch/BLAS thread per worker. A repeated fold is bit-identical, as the smoke test checks.
- **Float32 branch sanity check (amended during the run):**
  - Before training the Gated model, each fold checks that the float32 torch copy of the logistic regression (`FrozenLinear`) reproduces sklearn's float64 `decision_function` on the test vectors.
  - The original check used only the absolute tolerance `GV.BRANCH_TOL = 1e-5`. One fold (SmolLM2 / BBH / COR-B) failed with a deviation of 1.049e-5.
  - Across the other 71 folds the deviation was at most 8.6e-6 (median 3.8e-6). Their scores reached magnitudes of 7.6–27.6, so the largest relative deviation was 3.7e-7, about 3 float32 epsilons: the failure was float32 rounding.
  - The check now passes if the deviation is either below the absolute 1e-5 or below `1e-6 × max|score|` (`BRANCH_REL_TOL`).
  - Only that one fold was rerun. The traceback is kept in `diagnostics/fold_failure_smollm2-1.7b-instruct__bbh__COR-B.txt`.
  - No model, split, seed, hyperparameter or selection rule changed. `run_full_scanner.py` is not part of the fold fingerprint, so the 71 completed folds stayed valid.
  - The separate check that the Gated model's score at initialisation exactly equals the frozen logistic score is unchanged, and it passed in all 720 Gated runs.
- **Scanner start delay (operational, no effect on results):**
  - Extraction ended at 01:41 on 2026-11-29, but the scanner only started at 12:07.
  - `launch_scanner.sh` waits for extraction to end with `pgrep -f run_full_extraction.py`. That name also matched an operator monitoring shell whose command line contained the same string, so the launcher kept waiting.
  - Features, splits and protocol were unaffected. The scanner resume run was started directly and monitored by PID and recorded exit code (`_work/scanner_exit_code`), not by process-name matching.
- **Bootstrap:** draws use `numpy.random.default_rng(20261128)`, created once per task, so all methods and both models use identical draws. The draws are saved in `bootstrap_draws.csv`.
