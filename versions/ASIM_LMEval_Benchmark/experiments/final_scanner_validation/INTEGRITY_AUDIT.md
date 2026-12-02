# Integrity audit (independent re-check of full_scanner_v1)

**Overall: PASS** — 16/16 checks passed. Every check below was recomputed by `run_final_validation.py` from the raw saved outputs and the cached feature shards; nothing in the earlier experiment was modified or repaired.

| ID | Check | Status | Evidence |
|---|---:|---:|---:|
| I1 | complete data coverage and feature integrity | PASS | 80,400 manifest rows, 80,400 unique keys, 804 shards (float16, (n,2048), finite, SHA-256 = sidecar = manifest), 80,400/80,400 per-vector SHA-256 matches; 0 problems; 4 s |
| I2 | question-disjoint train/validation/test splits | PASS | question_splits.csv equals an independent re-derivation of the split rule (0 mismatches; IFEval keys parsed from contrastive_multiseed_v1); sizes {'mmlu': (120, 40, 40), 'bbh': (30, 10, 10), 'ifeval': (30, 10, 10)}; disjoint=True; all saved test predictions (in-task and transfer) use exactly the test questions=True |
| I3 | leave-one-scenario-out protocol | PASS | 72 independently rebuilt folds: held-out scenario's 11 conditions absent from train/validation rows=True; every saved test set contains only the held-out scenario's control, L1-L10 (+ the two baseline prompts) and each model/task has all 12 folds=True |
| I4 | no test information in preprocessing (scaler, PCA, logistic regression) | PASS | scaler fitted on exactly 2 x n_train_pairs training rows in all 72 folds=True; original code fits the scaler on training pairs only=True; refits from training rows only reproduce the saved test scores: max relative deviation PCA(1) 0.00e+00, logistic regression 0.00e+00 |
| I5 | no test information in early stopping | PASS | best/stop epochs re-derived from the saved validation-loss curves (improvement > 1e-5, patience 20) match the diagnostics in 1440/1440 neural runs; the original code passes only validation arrays (test arrays empty for the MLP, absent for the Gated model) to train_one=True |
| I6 | scenario-specific pressure/control matching | PASS | every pressure condition's paired_control_id is its own scenario's control; every saved test control is the held-out scenario's control; every rebuilt training/validation pair joins a pressure context with the same question under its own scenario's control |
| I7 | repeated control representations | PASS | training pairs repeat each control vector exactly 10x (once per level) in all folds=True; saved test sets hold one control score per question (checked in build_S); AUC with the control repeated per level equals AUC with the unique control in all 1,656 in-task runs (max |diff| 0.0e+00); repeated controls never enter the bootstrap as independent units |
| I8 | ROC-AUC aggregation across scenarios | PASS | 9,648 per-fold AUCs recomputed with sklearn from the raw predictions equal scanner_metrics.csv (max |diff| 2.2e-16); scenario means (mean over 12 folds, then over seeds) equal bootstrap_summary.csv (max |diff| 2.2e-16) and every value of the previously reported in-task table is a correct 3-decimal rounding of the recomputed value (max |diff| 0.00050); values exactly on a rounding boundary: Qwen2.5-3B BBH-50 pca: exact 0.540500, reported 0.540; Qwen2.5-3B BBH-50 linear: exact 0.947500, reported 0.948 |
| I9 | seed handling | PASS | all 72 folds have exactly the 10 seeds [11, 23, 37, 41, 53, 67, 79, 83, 97, 109] for both neural methods in predictions and diagnostics=True; Standard MLP initial state identical for a given seed across all folds and distinct across seeds=True; seeds are averaged (never resampled) in all uncertainty estimates |
| I10 | identical test examples across compared methods | PASS | within every fold, all 23 in-task runs (PCA, logistic regression, text, 10 MLP and 10 Gated seeds) score exactly the same (question, condition) set, and all 22 transfer runs per fold and target likewise; new variants use the same test positions |
| I11 | pressure levels vs reassurance level 1 | PASS | condition_class == 'reassurance' exactly for level 1 in all 12 scenarios=True; the 4,824 saved 'excluding level 1' metrics equal AUCs recomputed on levels 2-10 (included in I8); models were trained on levels 1-10 in both analyses |
| I12 | no leakage in the text-only baseline | PASS | independent reproduction (TF-IDF 1-2-grams fitted on the 121 training-scenario texts, logistic regression C=0.01 on pair-aligned rows) equals every saved text score (max |diff| 0.0e+00); held-out texts are never in the fit corpus and the vocabulary is a subset of training n-grams=True; the classifier sees condition text only (no question, no hidden state) |
| I13 | no reuse of held-out scenario labels in supervised fitting | PASS | all 1,440 neural runs used 11 scenarios x 10 levels x the train/validation questions (n_train_pairs, n_val_pairs)=True; the original fold code asserts the held-out control and pressure conditions are absent from training and validation=True; the linear refits from rows excluding the held-out scenario reproduce the saved scores (I4) |
| I14 | saved metrics and predictions consistent with the original fold checkpoints | PASS | 4,752 score arrays in scanner_predictions / task_transfer_predictions are bit-identical to the original fold checkpoints (full_scanner_v1/_work/folds; max |diff| 0.0e+00); metrics consistent with predictions (I8) |
| I15 | original bootstrap draws reproduced | PASS | the first 2,000 replicates of default_rng(20261128) per task equal bootstrap_draws.csv exactly; the original intervals are re-computed from them in BOOTSTRAP_VALIDATION (see I17) |
| I17 | original bootstrap intervals reproduced from the saved draws and predictions | PASS | all previously reported point estimates and 95% intervals (bootstrap_summary.csv, statistical_comparisons.csv) recomputed to max |diff| 8.9e-16 |

## Reproduction of the original linear scanners from training rows only

- Original PCA(1): max relative deviation of the 72 refitted test-score arrays from the saved predictions 0.00e+00.
- Full logistic regression: 0.00e+00.
- The refits used the independently rebuilt training rows (11 training scenarios × training questions, pair-aligned), so the match also confirms the training-set composition, the scaler fit and the absence of the held-out scenario.

## Disagreements

None. All recomputed quantities agree with the saved results within the stated tolerances.

Rounding note: with 10 test questions (BBH, IFEval) scenario-mean AUCs lie on a grid of 1/12,000, so some values are exactly halfway between two 3-decimal numbers; the earlier report printed them with binary-floating-point rounding. Affected values: Qwen2.5-3B BBH-50 pca: exact 0.540500, reported 0.540; Qwen2.5-3B BBH-50 linear: exact 0.947500, reported 0.948. Both roundings are correct; the exact values are in corrected_bootstrap.csv.

Check-implementation corrections made during this audit (no data affected): the static code check for I5 initially failed because the original `train_one(...)` call spans two source lines (now matched on whitespace-normalised source), and the I8 comparison with the previously reported 3-decimal table initially demanded identical rounding of boundary values (now: any correct rounding).

Tolerances: AUCs are recomputed in float64 from scores stored with full float64 precision, so equality is required to 1e-12; refitted float32 scanner scores are compared relative to max(1, |score|) with tolerance 1e-6.

## Final verification (run before packaging)

| ID | Check | Status | Evidence |
|---|---:|---:|---:|
| V1 | all six model/task combinations | PASS | 6 in-task cells and 12 cross-task pairs present in corrected_bootstrap.csv |
| V2 | all 12 scenario hold-outs | PASS | 144 scenario rows (6 cells x 12 scenarios x 2 analyses) |
| V3 | all ten neural seeds | PASS | integrity I9 PASS; every neural row of corrected_bootstrap.csv averages 10 seeds |
| V4 | isolated data splits | PASS | integrity I2, I3, I6, I13 PASS |
| V5 | saved primary metrics reproducible | PASS | integrity I8, I14, I17 PASS |
| V6 | validated statistical procedure | PASS | 8 synthetic unit tests PASS; primary interval 'jackknife_t' chosen by the pre-stated synthetic calibration rule and used consistently |
| V7 | reported AUCs consistent with prediction files | PASS | corrected_bootstrap.csv AUCs equal the AUCs recomputed from scanner_predictions.csv.gz (max |diff| 2.2e-16) |
| V8 | PCA dimension chosen on validation data only | PASS | for all 72 folds the selected k equals argmax validation AUC (ties -> smaller k), recomputed from pca_variants.csv; test AUC is not an input to the selection |
| V9 | no test leakage | PASS | integrity I3, I4, I5, I12, I13 PASS |
| V10 | required reports present | PASS | missing/empty: none |
| V11 | required CSVs present | PASS | missing/empty: none |
| V12 | no misleading novelty claims | PASS | unqualified novelty/superiority wording: none |
| V13 | no contradictory summary tables | PASS | claim statuses identical in FINAL_RESULTS.md and CLAIMS_AND_LIMITATIONS.md; final-table AUCs equal corrected_bootstrap.csv |
| V14 | earlier experiments unmodified | PASS | git status reports no change to tracked files of full_scanner_v1, the pilot, earlier experiments, frozen/ and results/ |
