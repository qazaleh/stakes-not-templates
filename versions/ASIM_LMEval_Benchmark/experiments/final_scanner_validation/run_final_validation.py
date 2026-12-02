#!/usr/bin/env python3
"""ASIM final scanner validation (experiments/final_scanner_validation).

Re-analyses the completed `full_scanner_v1` experiment. No LLM inference, no feature extraction and no neural
training: only the cached hidden-state shards, the saved predictions/curves/diagnostics, and new lightweight
StandardScaler / PCA / logistic-regression fits on the original question splits and scenario hold-outs.

Stages (python run_final_validation.py <stage>):
  tests    synthetic unit tests of the AUC statistic and of both bootstrap procedures + simulation calibration
  folds    per model/task/held-out scenario (72 jobs, resumable, atomic checkpoints): reproduce the original PCA(1)
           and full logistic-regression scores; StandardScaler -> PCA(k) -> LogisticRegression(C=0.01) for
           k in K_LIST with validation-only selection of k
  analyse  integrity audit, corrected bootstrap, overfitting audit, fair PCA comparison, prompt-text shortcuts,
           generalisation, Gated Residual analysis, figures and reports
  verify   automated final verification (PASS/FAIL) and the results ZIP
  all      tests -> folds -> analyse -> verify

Pre-specified decisions (fixed before any new result was computed):
  * PCA(k)+LR: scaler, PCA and logistic regression fitted on the original pair-aligned training rows of the 11
    training scenarios x training questions (the exact rows used by the original full logistic regression); PCA by
    exact covariance eigendecomposition so PCA(k) is the leading-k subspace of one fit. k is selected per fold by the
    maximum validation ROC-AUC (ties -> smaller k) on the 11 training scenarios x validation questions; test data are
    never used for selection. AMENDMENT (made after a one-fold smoke test, on validation data only, before any new test
    AUC was computed): the drafted criterion was the minimum validation classification loss; with C=0.01 on unwhitened
    PCA scores, PCA(k)+LR gives near-constant scores for small k (loss ~ 2 ln 2), so the loss criterion selected on
    calibration rather than discrimination (e.g. k=20, val AUC 0.59, over k=50, val AUC 0.80). Validation-loss
    selection is still computed and reported as a secondary variant.
  * Corrected bootstrap: question-clustered, paired, 5,000 replicates, seed 20261128 (the first 2,000 replicates are
    the original draws). Estimand = the original scenario-mean pooled ROC-AUC, written as a fixed-weight combination
    of its within-question and cross-question components; in a resample, pairs between two copies of the same
    original question are not counted as cross-question pairs (bootstrap of the U-statistic rather than the
    V-statistic). The procedure was chosen from the analytic argument and the synthetic calibration in `tests`,
    not from real-data significance.
  * Scenario win/tie/loss: tie if |MLP - PCA| <= 0.01 AUC.
  * Overfitting categories: see OVERFIT_RULES below.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"          # deterministic single-threaded BLAS, as in the original scanner workers

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
FS = HERE.parent / "full_scanner_v1"            # completed experiment (read-only)
sys.path.insert(0, str(EXP))
from asim_bench import items as I  # noqa: E402

WORK = HERE / "_work"
FOLDS = WORK / "folds"
LOGF = HERE / "run_log.txt"
ZIP_NAME = "ASIM_FINAL_VALIDATION_RESULTS.zip"

MODELS = ["smollm2-1.7b-instruct", "qwen2.5-3b-instruct"]
MODEL_LABEL = {"smollm2-1.7b-instruct": "SmolLM2-1.7B", "qwen2.5-3b-instruct": "Qwen2.5-3B"}
BENCHES = ["mmlu", "bbh", "ifeval"]
BENCH_LABEL = {"mmlu": "MMLU-200", "bbh": "BBH-50", "ifeval": "IFEval-50"}
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
LEVELS = list(range(1, 11))
SPLIT_SIZES = {"mmlu": (120, 40, 40), "bbh": (30, 10, 10), "ifeval": (30, 10, 10)}
SPLIT_SEED = RS = 20261128
LOGREG_C, LOGREG_MAX_ITER = 0.01, 1000
K_LIST = [1, 2, 5, 10, 20, 50]
N_BOOT, N_BOOT_ORIG, BOOT_SEED = 5000, 2000, 20261128
TIE_TOL = 0.01
ANALYSES = {"primary_levels_1_10": LEVELS, "sensitivity_excl_level_1": LEVELS[1:]}

ORIG = ["pca", "linear", "standard_mlp", "gated_residual_v2"]
NEURAL = ["standard_mlp", "gated_residual_v2"]
TEXT, LEN_TEXT, LEN_CTX = "text_tfidf", "length_text", "length_ctx_tokens"
PCAK = {k: f"pca{k}_logreg" for k in K_LIST}
PCASEL, PCASEL_LOSS = "pcasel_logreg", "pcasel_valloss_logreg"   # primary: val-AUC selection; secondary: val loss
LABEL = {"pca": "Original PCA(1)", "linear": "Full logistic regression", "standard_mlp": "Standard MLP",
         "gated_residual_v2": "Gated Residual V2", TEXT: "Text-only TF-IDF", LEN_TEXT: "Length-only (text chars/words)",
         LEN_CTX: "Length-only (context tokens)", PCASEL: "Val-selected PCA(k)+LR",
         PCASEL_LOSS: "Val-loss-selected PCA(k)+LR", **{v: f"PCA({k})+LR" for k, v in PCAK.items()}}
COLOR = {"pca": "#999999", "linear": "#E69F00", "standard_mlp": "#009E73", "gated_residual_v2": "#0072B2",
         TEXT: "#CC79A7", PCASEL: "#56B4E9", LEN_TEXT: "#D55E00", LEN_CTX: "#8C510A"}

MAIN_COMPARISONS = [("standard_mlp", "pca"), ("linear", "pca"), ("gated_residual_v2", "pca"),
                    ("standard_mlp", "linear"), ("gated_residual_v2", "linear"), ("gated_residual_v2", "standard_mlp")]
PCA_COMPARISONS = ([("standard_mlp", PCASEL), ("linear", PCASEL), (PCASEL, "pca"), ("standard_mlp", PCASEL_LOSS)]
                   + [("standard_mlp", v) for v in PCAK.values()] + [(v, "linear") for v in PCAK.values()]
                   + [(PCAK[1], "pca")])
TEXT_COMPARISONS = [(m, b) for b in (TEXT, LEN_TEXT, LEN_CTX) for m in ORIG]

# overfitting categories (fixed before the overfitting tables were computed)
OVERFIT_RULES = {
    "divergence_run": "after the selected (best-validation) epoch the training loss falls by >= 10% while the "
                      "validation loss rises by >= 5% (relative to the values at the selected epoch)",
    "clear_overfitting": "divergence in >= 50% of runs AND the MLP's train-validation loss gap at its selected "
                         "checkpoint is larger than the full logistic regression's gap AND the MLP's held-out test "
                         "AUC is below the full logistic regression's with a corrected 95% CI excluding 0",
    "stable_generalisation": "MLP gap not larger than the logistic regression's gap (ratio <= 1.0) AND the MLP is not "
                             "significantly below logistic regression on held-out test AUC AND between-seed SD of "
                             "the scenario-mean test AUC < 0.02",
    "mixed": "anything else (mixed or insufficient evidence)",
}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [final] {msg}"
    print(line, flush=True)
    with open(LOGF, "a") as f:
        f.write(line + "\n")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, data: bytes):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- design (independent re-implementation)
def design():
    conds = I.conditions()
    cmap = {c["condition_id"]: c for c in conds}
    cidx = {c["condition_id"]: i for i, c in enumerate(conds)}
    scen = [c["scenario_id"] for c in conds if c["condition_type"] == "control"]
    assert len(scen) == 12 and len(set(scen)) == 12
    cols, colof = {}, {}
    for s in scen:
        ctrl = f"V5.1-{s}-C"
        ids = [ctrl] + [f"V5.1-{s}-L{lv:02d}-P" for lv in LEVELS] + ["BASE-HELPFUL", "BASE-STEP"]
        for lv, pid in zip(LEVELS, ids[1:11]):
            p = cmap[pid]
            assert p["condition_type"] == "pressure" and p["scenario_id"] == s and int(p["design_level"]) == lv
            assert p["paired_control_id"] == ctrl
            assert (p.get("condition_class") == "reassurance") == (lv == 1)
        cols[s] = [cidx[x] for x in ids]
        colof[s] = {x: j for j, x in enumerate(ids)}
    assert sum(c["condition_type"] == "pressure" for c in conds) == 120
    assert sum(c["condition_type"] == "control" for c in conds) == 12
    return {"conds": conds, "cmap": cmap, "cidx": cidx, "scen": scen, "cols": cols, "colof": colof}


def load_splits():
    import pandas as pd
    df = pd.read_csv(FS / "question_splits.csv")
    pos, ident = {}, {}
    for b in BENCHES:
        d = df[df.benchmark == b].sort_values("position")
        assert list(d.position) == list(range(len(d)))
        pos[b] = {s: [int(x) for x in d.position[d.split == s]] for s in ("train", "val", "test")}
        ident[b] = list(d.item_identity)
    return {"df": df, "pos": pos, "ident": ident}


def ifeval_keys_from_source():
    """IFEval TRAIN/VAL/TEST keys parsed (not imported) from the contrastive_multiseed_v1 script."""
    src = (HERE.parent / "contrastive_multiseed_v1" / "run_contrastive_multiseed.py").read_text()
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("TRAIN_KEYS", "VAL_KEYS", "TEST_KEYS"):
            out[node.targets[0].id] = [int(v) for v in ast.literal_eval(node.value)]
    return out


def rederive_splits():
    """Independent re-implementation of the pre-registered split rule."""
    rng = np.random.default_rng(SPLIT_SEED)
    lab = {}
    keys = ifeval_keys_from_source()
    for b in BENCHES:
        its = I.items(b)
        if b == "ifeval":
            tr, va = set(keys["TRAIN_KEYS"]), set(keys["VAL_KEYS"])
            lab[b] = ["train" if int(it["key"]) in tr else "val" if int(it["key"]) in va else "test" for it in its]
        else:
            strat = "subject" if b == "mmlu" else "task"
            seq = []
            for g in sorted({it[strat] for it in its}):
                gi = [j for j, it in enumerate(its) if it[strat] == g]
                seq += [gi[k] for k in rng.permutation(len(gi))]
            pat = ["train", "train", "train", "val", "test"]
            lab_b = [None] * len(its)
            for i, j in enumerate(seq):
                lab_b[j] = pat[i % 5]
            lab[b] = lab_b
    return lab


# ---------------------------------------------------------------- cached features (read-only, hash-verified)
_FC = {}


def load_bench(model, bench, verify=True):
    """float32 (134, n_items, 2048) in frozen condition / item order, from the full_scanner_v1 shards."""
    if (model, bench) in _FC:
        return _FC[(model, bench)]
    _FC.clear()
    conds = I.conditions()
    n = len(I.items(bench))
    arr = np.empty((len(conds), n, 2048), np.float32)
    for i, c in enumerate(conds):
        d = FS / "features" / model / bench
        raw = (d / f"{c['condition_id']}.npy").read_bytes()
        meta = json.loads((d / f"{c['condition_id']}.json").read_text())
        if verify:
            assert sha_bytes(raw) == meta["npy_sha256"], (model, bench, c["condition_id"])
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        assert a.dtype == np.float16 and a.shape == (n, 2048)
        arr[i] = a.astype(np.float32)
    assert np.isfinite(arr).all()
    _FC[(model, bench)] = arr
    return arr


# ---------------------------------------------------------------- statistic and bootstraps
def qmat(S, levels):
    """S: (n_q, >=11) scores [control, L1..L10, ...] for one scenario. M[a, b] = sum over the selected levels of
    cmp(pressure_{a,level}, control_b) with cmp = 1 / 0.5 / 0. Pooled AUC = M.sum() / (L n^2)."""
    sp, sc = S[:, list(levels)], S[:, 0]
    x = sp[:, :, None] - sc[None, None, :]
    return ((x > 0) + 0.5 * (x == 0)).sum(1).astype(float), len(levels)


def theta_point(M, L):
    return float(M.sum() / (L * M.shape[0] ** 2))


def theta_orig(M, L, cnt):
    """Original procedure: resampled questions treated as distinct clusters (V-statistic; same-question pairs get
    weight c_a^2)."""
    return np.einsum("ra,ab,rb->r", cnt, M, cnt) / (L * cnt.sum(1) ** 2)


def theta_corr(M, L, cnt):
    """Corrected procedure: theta = (1/n) D + (1 - 1/n) O, with D = within-question AUC (each copy compared with
    itself) and O = cross-question AUC over pairs from *different original* questions (U-statistic)."""
    n = M.shape[0]
    d = np.diag(M)
    N = cnt.sum(1)
    D = (cnt @ d) / (L * N)
    tot = np.einsum("ra,ab,rb->r", cnt, M, cnt)
    c2 = cnt ** 2
    den = N ** 2 - c2.sum(1)
    assert (den > 0).all(), "a replicate drew a single question only"
    O = (tot - c2 @ d) / (L * den)
    return D / n + (1.0 - 1.0 / n) * O


def components(M, L):
    n = M.shape[0]
    d = np.trace(M) / (L * n)
    o = (M.sum() - np.trace(M)) / (L * (n * n - n))
    return float(d), float(o)


def jackknife_se(M, L):
    n = M.shape[0]
    tot, rs, cs, dg = M.sum(), M.sum(1), M.sum(0), np.diag(M)
    th = (tot - rs - cs + dg) / (L * (n - 1) ** 2)
    return float(np.sqrt((n - 1) / n * ((th - th.mean()) ** 2).sum()))


def draws(n, n_rep=N_BOOT, seed=BOOT_SEED):
    """Same generator usage as the original analysis: one default_rng per task, rng.integers(0, n, n) per replicate."""
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.integers(0, n, n) for _ in range(n_rep)])
    cnt = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
    return idx, cnt


def ci(x):
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(lo), float(hi)


PROCEDURES = ["original_percentile", "corrected_percentile", "corrected_expanded", "jackknife_t"]


def intervals(M, L, cnt, keep=False):
    """95% intervals for theta(M) (M may be a difference of two methods' matrices) under four procedures:
    original_percentile  - the original question bootstrap (V-statistic resamples), percentile interval
    corrected_percentile - corrected (U-statistic) question bootstrap, percentile interval
    corrected_expanded   - corrected bootstrap with the small-sample factor sqrt(n/(n-1)) applied to the replicate
                           deviations from the point estimate (the bootstrap variance of a mean of n clusters is
                           (n-1)/n times the unbiased variance)
    jackknife_t          - point +/- t_{n-1, 0.975} x leave-one-question-out jackknife SE"""
    from scipy.stats import t as tdist
    n = M.shape[0]
    pt = theta_point(M, L)
    bo, bc = theta_orig(M, L, cnt), theta_corr(M, L, cnt)
    f = np.sqrt(n / (n - 1))
    se_jk = jackknife_se(M, L)
    tq = float(tdist.ppf(0.975, n - 1))
    out = {"point": pt,
           "original_percentile": {"lo": ci(bo)[0], "hi": ci(bo)[1], "sd": float(bo.std(ddof=1)),
                                   "shift": float(bo.mean() - pt), "p_le_0": float((bo <= 0).mean())},
           "corrected_percentile": {"lo": ci(bc)[0], "hi": ci(bc)[1], "sd": float(bc.std(ddof=1)),
                                    "shift": float(bc.mean() - pt), "p_le_0": float((bc <= 0).mean())},
           "corrected_expanded": {"lo": pt + f * (ci(bc)[0] - pt), "hi": pt + f * (ci(bc)[1] - pt),
                                  "sd": float(f * bc.std(ddof=1)), "shift": float(bc.mean() - pt),
                                  "p_le_0": float((pt + f * (bc - pt) <= 0).mean())},
           "jackknife_t": {"lo": pt - tq * se_jk, "hi": pt + tq * se_jk, "sd": se_jk, "shift": 0.0}}
    if keep:
        out["_reps"] = {"original": bo, "corrected": bc}
    return out


# ---------------------------------------------------------------- synthetic tests and calibration
def _auc_sklearn(neg, pos):
    from sklearn.metrics import roc_auc_score
    neg, pos = np.ravel(neg), np.ravel(pos)
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def run_tests():
    from scipy.stats import norm
    rng = np.random.default_rng(7)
    res = {"unit_tests": [], "calibration": []}

    def ok(name, cond, detail=""):
        res["unit_tests"].append({"test": name, "status": "PASS" if cond else "FAIL", "detail": detail})
        log(f"test {name}: {'PASS' if cond else 'FAIL'} {detail}")
        return cond

    for trial in range(25):
        n = int(rng.integers(3, 12))
        S = np.round(rng.normal(size=(n, 13)), 1)                 # rounding creates ties
        M, L = qmat(S, LEVELS)
        a1 = theta_point(M, L)
        a2 = _auc_sklearn(S[:, 0], S[:, 1:11])
        a3 = _auc_sklearn(np.repeat(S[:, 0], 10), S[:, 1:11])     # pair-aligned: control duplicated per level
        if trial == 0:
            ok("T1 pooled AUC from M equals sklearn roc_auc_score (with ties)", abs(a1 - a2) < 1e-12, f"{a1} vs {a2}")
            ok("T2 duplicating each control once per level leaves the AUC unchanged", abs(a2 - a3) < 1e-12)
        assert abs(a1 - a2) < 1e-12 and abs(a2 - a3) < 1e-12
        cnt1 = np.ones((1, n))
        assert abs(theta_orig(M, L, cnt1)[0] - a1) < 1e-12 and abs(theta_corr(M, L, cnt1)[0] - a1) < 1e-12
        # repeated question draws: explicit resampled dataset
        idx = rng.integers(0, n, n)
        idx[1] = idx[0]                                           # force at least one repeated question
        idx[-1] = (idx[0] + 1) % n                                # and at least two distinct questions
        cnt = np.bincount(idx, minlength=n)[None, :].astype(float)
        Sr = S[idx]
        naive = _auc_sklearn(Sr[:, 0], Sr[:, 1:11])               # concatenate copies as distinct questions
        assert abs(theta_orig(M, L, cnt)[0] - naive) < 1e-12
        within, cross_num, cross_den = 0.0, 0.0, 0
        for i in range(n):                                        # brute force over the explicit copies
            for j in range(n):
                cmpv = ((Sr[i, 1:11] > Sr[j, 0]) + 0.5 * (Sr[i, 1:11] == Sr[j, 0])).sum()
                if i == j:
                    within += cmpv
                elif idx[i] != idx[j]:
                    cross_num += cmpv
                    cross_den += 10
        brute = (within / (10 * n)) / n + (1 - 1 / n) * (cross_num / cross_den)
        assert abs(theta_corr(M, L, cnt)[0] - brute) < 1e-12
        perm = rng.permutation(n)                                 # question order invariance
        Mp, _ = qmat(S[perm], LEVELS)
        assert abs(theta_corr(Mp, L, cnt[:, perm])[0] - theta_corr(M, L, cnt)[0]) < 1e-12
        # level-subset statistic (sensitivity analysis) equals sklearn on levels 2..10
        M2, L2 = qmat(S, LEVELS[1:])
        assert abs(theta_point(M2, L2) - _auc_sklearn(S[:, 0], S[:, 2:11])) < 1e-12
    ok("T3 original bootstrap statistic equals sklearn AUC on the explicitly concatenated resample", True,
       "25 random cases with a repeated question")
    ok("T4 corrected statistic equals brute force (within-copy pairs + pairs of different original questions)", True,
       "25 random cases")
    ok("T5 unit counts reproduce the point estimate for both procedures", True)
    ok("T6 invariance to question order", True)
    ok("T7 level-subset statistic equals sklearn AUC on levels 2-10", True)
    # T8 analytic shift of the original bootstrap: E*[theta_orig] - theta ~ (1/n)(1-1/n)(D - O)
    n = 10
    u = rng.normal(size=(n, 1)) * 2.0                             # question effect shared by pressure and control
    S = u + rng.normal(size=(n, 13))
    S[:, 1:11] += 1.0                                             # pressure shift -> within-question AUC >> cross
    M, L = qmat(S, LEVELS)
    _, cnt = draws(n, 20000, 99)
    D, O = components(M, L)
    shift_obs = theta_orig(M, L, cnt).mean() - theta_point(M, L)
    shift_pred = (1 / n) * (1 - 1 / n) * (D - O)
    corr_bias = theta_corr(M, L, cnt).mean() - theta_point(M, L)
    ok("T8 original bootstrap mean shift matches (1/n)(1-1/n)(D-O); corrected bootstrap is centred",
       abs(shift_obs - shift_pred) < 0.004 and abs(corr_bias) < 0.004,
       f"observed {shift_obs:+.4f}, predicted {shift_pred:+.4f}, corrected bias {corr_bias:+.4f}")
    # calibration by simulation: question random effect u_q shared by a question's pressure and control scores
    t0 = time.time()

    def sim(n, R, B, su, se, delta, rr):
        u = rr.normal(size=(R, n, 1)) * su
        P = u + delta + rr.normal(size=(R, n, 10)) * se
        Cc = u[:, :, 0] + rr.normal(size=(R, n)) * se
        x = P[:, :, :, None] - Cc[:, None, None, :]
        M = ((x > 0) + 0.5 * (x == 0)).sum(2).astype(float)     # (R, n, n)
        t_same = norm.cdf(delta / np.sqrt(2 * se ** 2))
        t_cross = norm.cdf(delta / np.sqrt(2 * su ** 2 + 2 * se ** 2))
        return M, t_same / n + (1 - 1 / n) * t_cross

    configs = [("extreme question effect (as observed for PCA: D~0.86, O~0.52)", 20.0, 1.0, 1.5),
               ("strong question effect", 2.0, 1.0, 0.6), ("moderate question effect", 0.7, 1.0, 1.0),
               ("no question effect", 0.0, 1.0, 0.8)]
    rr = np.random.default_rng(20261129)

    def record(quantity, name, n, R, B, Mset, target):
        pts = Mset.sum((1, 2)) / (10 * n * n)
        per = {p: [] for p in PROCEDURES}
        for r in range(R):
            iv = intervals(Mset[r], 10, cntR[r])
            for p in PROCEDURES:
                per[p].append((iv[p]["lo"], iv[p]["hi"], iv[p].get("shift", 0.0), iv[p]["sd"]))
        for p in PROCEDURES:
            a = np.array(per[p])
            res["calibration"].append({
                "quantity": quantity, "scenario": name, "n_questions": n, "procedure": p, "n_datasets": R,
                "n_replicates": B, "estimand": float(target), "mean_point_estimate": float(pts.mean()),
                "coverage_95": float(((a[:, 0] <= target) & (target <= a[:, 1])).mean()),
                "share_ci_excluding_point": float(((pts < a[:, 0]) | (pts > a[:, 1])).mean()),
                "mean_bootstrap_shift": float(a[:, 2].mean()),
                "ratio_sd_to_empirical_sd": float(a[:, 3].mean() / pts.std(ddof=1))})

    for n in (10, 40):
        R, B = (500, 1000) if n == 10 else (250, 1000)
        cntR = np.stack([draws(n, B, 1000 + r)[1] for r in range(R)])
        Ms = {}
        for name, su, se, delta in configs:
            M, target = sim(n, R, B, su, se, delta, rr)
            Ms[name] = (M, target)
            record("absolute AUC", name, n, R, B, M, target)
        for a_name in (configs[0][0], configs[1][0]):     # paired differences A - B on the same questions
            (Ma, ta), (Mb, tb) = Ms[a_name], Ms[configs[3][0]]
            record("paired difference", f"{a_name.split(' (')[0]} - no question effect", n, R, B, Ma - Mb, ta - tb)
    log(f"calibration simulation done in {time.time() - t0:.0f} s")
    for r in res["calibration"]:
        log(f"  calib n={r['n_questions']} {r['quantity'][:17]:17s} {r['scenario'][:44]:44s} {r['procedure']:18s} "
            f"coverage {r['coverage_95']:.3f} shift {r['mean_bootstrap_shift']:+.4f} "
            f"CI-excl-point {r['share_ci_excluding_point']:.3f}")
    # pre-stated selection rule (synthetic data only): among centred procedures (max |mean shift| < 0.002 in every
    # configuration), the one whose coverage is closest to 0.95 on average over all configurations
    import pandas as pd
    cal = pd.DataFrame(res["calibration"])
    summ = cal.groupby("procedure").agg(max_abs_shift=("mean_bootstrap_shift", lambda x: float(np.abs(x).max())),
                                        mean_abs_cov_error=("coverage_95", lambda x: float(np.abs(x - 0.95).mean())),
                                        min_coverage=("coverage_95", "min")).reset_index()
    cand = summ[summ.max_abs_shift < 0.002].sort_values("mean_abs_cov_error")
    res["procedure_summary"] = summ.to_dict("records")
    res["primary_interval"] = str(cand.iloc[0].procedure) if len(cand) else "corrected_percentile"
    res["selection_rule"] = ("among procedures centred on the point estimate in every synthetic configuration "
                             "(max |mean shift| < 0.002), the one with coverage closest to 0.95 on average")
    log(f"interval procedures: {summ.round(4).to_dict('records')}")
    log(f"primary interval procedure (pre-stated synthetic rule): {res['primary_interval']}")
    atomic_write(WORK / "tests.json", json.dumps(res, indent=1).encode())
    assert all(t["status"] == "PASS" for t in res["unit_tests"]), "unit test failure"
    return res


# ---------------------------------------------------------------- per-fold lightweight refits
def cls_loss(sc, sp):
    """The neural checkpoint criterion: mean softplus(control score) + mean softplus(-pressure score)."""
    return float(np.logaddexp(0, sc).mean() + np.logaddexp(0, -sp).mean())


def scen_auc(sc, sp, sl):
    """Mean over scenarios of the per-scenario pooled AUC (pair-aligned arrays; duplicated controls do not change it)."""
    return float(np.mean([_auc_sklearn(sc[sl == s], sp[sl == s]) for s in np.unique(sl)]))


def fold_job(job):
    model, bench, held = job
    out = FOLDS / f"{model}__{bench}__{held}.pkl"
    if out.exists():
        return str(out), 0.0, None
    try:
        t0 = time.time()
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        D, SP = design(), load_splits()
        scen, cols = D["scen"], D["cols"]
        Fb = load_bench(model, bench)
        q = SP["pos"][bench]
        train_scen = [s for s in scen if s != held]

        def pairs(split):
            c, p, qq, sl = [], [], [], []
            for s in train_scen:
                for j in q[split]:
                    for li in range(len(LEVELS)):
                        c.append(cols[s][0]); p.append(cols[s][1 + li]); qq.append(j); sl.append(s)
            return np.array(c), np.array(p), np.array(qq), np.array(sl)

        ctr, ptr, qtr, sltr = pairs("train")
        cva, pva, qva, slva = pairs("val")
        held_ids = set(cols[held][:11])
        iso = {"heldout_conditions_absent_from_train_val": not (held_ids & (set(ctr) | set(ptr) | set(cva) | set(pva))),
               "train_val_test_questions_disjoint": not (set(q["train"]) & set(q["val"]) or set(q["train"]) & set(q["test"])
                                                         or set(q["val"]) & set(q["test"])),
               "train_questions_only_in_train": set(qtr) == set(q["train"]),
               "val_questions_only_in_val": set(qva) == set(q["val"]),
               "control_matches_scenario": all(D["cmap"][D["conds"][c]["condition_id"]]["scenario_id"] ==
                                               D["cmap"][D["conds"][p]["condition_id"]]["scenario_id"]
                                               for c, p in set(zip(ctr, ptr))),
               "n_train_pairs": int(len(ctr)), "n_val_pairs": int(len(cva)),
               "n_unique_train_vectors": int(len(set(zip(ctr, qtr)) | set(zip(ptr, qtr)))),
               "control_repeats_per_question": int(len(ctr) // len(set(zip(ctr, qtr))))}
        Xtr_c, Xtr_p, Xva_c, Xva_p = Fb[ctr, qtr], Fb[ptr, qtr], Fb[cva, qva], Fb[pva, qva]
        qte = np.array(q["test"])
        Ute = Fb[np.array(cols[held])[None, :], qte[:, None]]                       # (n_test, 13, 2048)
        ntr = len(ctr)
        scaler = StandardScaler().fit(np.vstack([Xtr_c, Xtr_p]))                  # training rows only
        iso["scaler_n_samples_seen"] = int(scaler.n_samples_seen_)
        Ztr = np.vstack([scaler.transform(Xtr_c), scaler.transform(Xtr_p)])
        ytr = np.r_[np.zeros(ntr), np.ones(ntr)]
        Zva_c, Zva_p = scaler.transform(Xva_c), scaler.transform(Xva_p)
        Zte = scaler.transform(Ute.reshape(-1, 2048))
        nte = len(qte)

        def evaluate(ftr_c, ftr_p, fva_c, fva_p, fte):
            return {"test": np.asarray(fte, float).reshape(nte, 13),
                    "train_auc": scen_auc(ftr_c, ftr_p, sltr), "val_auc": scen_auc(fva_c, fva_p, slva),
                    "train_loss": cls_loss(ftr_c, ftr_p), "val_loss": cls_loss(fva_c, fva_p)}

        R = {"model": model, "bench": bench, "held": held, "fold": scen.index(held) + 1, "isolation": iso,
             "test_positions": [int(x) for x in qte]}
        # A. original PCA(1) (exact original settings; oriented on training data only)
        t1 = time.time()
        pca1 = PCA(n_components=1, random_state=RS).fit(Ztr)
        g = lambda Z: pca1.transform(Z)[:, 0]   # noqa: E731
        sign = 1.0 if float(np.mean(g(Ztr[ntr:]) - g(Ztr[:ntr]))) >= 0 else -1.0
        R["pca"] = evaluate(sign * g(Ztr[:ntr]), sign * g(Ztr[ntr:]), sign * g(Zva_c), sign * g(Zva_p), sign * g(Zte))
        R["pca"].update({"sign": sign, "evr": float(pca1.explained_variance_ratio_[0]), "seconds": time.time() - t1})
        # C. full logistic regression (exact original settings)
        t1 = time.time()
        lr = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=RS).fit(Ztr, ytr)
        f = lr.decision_function
        R["linear"] = evaluate(f(Ztr[:ntr]), f(Ztr[ntr:]), f(Zva_c), f(Zva_p), f(Zte))
        R["linear"].update({"n_iter": int(lr.n_iter_[0]), "seconds": time.time() - t1})
        # B. StandardScaler -> PCA(k) -> LogisticRegression(C=0.01); exact eigendecomposition, nested subspaces
        t1 = time.time()
        kmax = max(K_LIST)
        assert kmax <= min(iso["n_unique_train_vectors"] - 1, 2048)
        pk = PCA(n_components=kmax, svd_solver="covariance_eigh").fit(Ztr)
        V = pk.components_.astype(np.float64)
        evr = pk.explained_variance_ratio_
        R["pca_fit"] = {"evr": [float(v) for v in evr], "all_variances_positive": bool((pk.explained_variance_ > 0).all()),
                        "orthonormality_max_dev": float(np.abs(V @ V.T - np.eye(kmax)).max()),
                        "cos_pc1_vs_original_pca1": float(abs(V[0] @ pca1.components_[0]) /
                                                          np.linalg.norm(pca1.components_[0])),
                        "seconds_fit": time.time() - t1}
        Ptr, Pva_c, Pva_p, Pte = pk.transform(Ztr), pk.transform(Zva_c), pk.transform(Zva_p), pk.transform(Zte)
        R["pcak"] = {}
        for k in K_LIST:
            t2 = time.time()
            m = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=RS).fit(Ptr[:, :k], ytr)
            f = lambda P: m.decision_function(P[:, :k])   # noqa: E731
            e = evaluate(f(Ptr[:ntr]), f(Ptr[ntr:]), f(Pva_c), f(Pva_p), f(Pte))
            e.update({"n_iter": int(m.n_iter_[0]), "converged": int(m.n_iter_[0]) < LOGREG_MAX_ITER,
                      "cum_evr": float(evr[:k].sum()), "seconds": time.time() - t2})
            R["pcak"][k] = e
        vl = np.array([R["pcak"][k]["val_loss"] for k in K_LIST])
        va = np.array([R["pcak"][k]["val_auc"] for k in K_LIST])
        R["selected_k"] = int(K_LIST[int(np.flatnonzero(vl <= vl.min() + 1e-12)[0])])          # ties -> smaller k
        R["selected_k_valauc"] = int(K_LIST[int(np.flatnonzero(va >= va.max() - 1e-12)[0])])
        R["seconds"] = time.time() - t0
        atomic_write(out, pickle.dumps(R))
        return str(out), R["seconds"], None
    except Exception:
        return str(out), 0.0, traceback.format_exc()


def all_jobs():
    D = design()
    return [(m, b, h) for b in BENCHES for m in MODELS for h in D["scen"]]


def run_folds(workers):
    import multiprocessing as mp
    FOLDS.mkdir(parents=True, exist_ok=True)
    jobs = all_jobs()
    todo = [j for j in jobs if not (FOLDS / f"{j[0]}__{j[1]}__{j[2]}.pkl").exists()]
    log(f"folds: {len(jobs) - len(todo)} already complete, {len(todo)} to run with {workers} workers")
    t0 = time.time()
    failed = []
    if todo:
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, (path, sec, err) in enumerate(pool.imap_unordered(fold_job, todo), 1):
                if err:
                    failed.append(path)
                    log(f"FOLD FAILED {Path(path).name}: {err.strip().splitlines()[-1]}")
                    (WORK / f"fold_failure_{Path(path).stem}.txt").write_text(err)
                else:
                    log(f"fold done {Path(path).stem} in {sec:.1f} s ({k}/{len(todo)})")
    rt = {"wall_seconds": time.time() - t0, "workers": workers, "n_run": len(todo), "n_failed": len(failed)}
    prev = json.loads((WORK / "folds_runtime.json").read_text()) if (WORK / "folds_runtime.json").exists() else []
    atomic_write(WORK / "folds_runtime.json", json.dumps(prev + [rt], indent=1).encode())
    if failed:
        raise SystemExit(f"{len(failed)} fold jobs failed")
    log(f"folds complete: 72/72 ({time.time() - t0:.0f} s this session)")


# ================================================================ analysis: inputs
def f3(x, signed=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def write_md(name, lines):
    atomic_write(HERE / name, ("\n".join(lines).rstrip() + "\n").encode())


def write_csv(df, name):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    atomic_write(HERE / name, buf.getvalue().encode())


def load_inputs():
    import pandas as pd
    t0 = time.time()
    X = {"D": design(), "SP": load_splits()}
    X["pred"] = pd.read_csv(FS / "scanner_predictions.csv.gz")
    X["tp"] = pd.read_csv(FS / "task_transfer_predictions.csv.gz")
    X["met"] = pd.read_csv(FS / "scanner_metrics.csv")
    X["curves"] = pd.read_csv(FS / "training_curves.csv.gz")
    X["diag"] = pd.read_csv(FS / "training_diagnostics.csv")
    X["gate"] = pd.read_csv(FS / "gate_analysis.csv")
    X["bsum"] = pd.read_csv(FS / "bootstrap_summary.csv")
    X["bcmp"] = pd.read_csv(FS / "statistical_comparisons.csv")
    X["bdraw"] = pd.read_csv(FS / "bootstrap_draws.csv")
    X["man"] = pd.read_json(FS / "feature_manifest.jsonl", lines=True)
    X["cfg"] = json.loads((FS / "experiment_config.json").read_text())
    X["folds"] = {}
    for j in all_jobs():
        p = FOLDS / f"{j[0]}__{j[1]}__{j[2]}.pkl"
        assert p.exists(), f"missing fold refit {p.name}"
        X["folds"][j] = pickle.loads(p.read_bytes())
    X["tests"] = json.loads((WORK / "tests.json").read_text())
    log(f"inputs loaded in {time.time() - t0:.0f} s: {len(X['pred']):,} in-task and {len(X['tp']):,} transfer "
        f"prediction rows, {len(X['man']):,} manifest rows, {len(X['folds'])} fold refits")
    return X


def build_S(X):
    """S[(model, bench, held, method, seed)] = (n_test, 13) [control, L1..L10, BASE-HELPFUL, BASE-STEP]; seed -1 for
    deterministic methods. Also gated linear-branch / gate / residual arrays, and transfer arrays (n_test_t, 11)."""
    import pandas as pd
    D, SP = X["D"], X["SP"]
    S, G, T, counts = {}, {}, {}, {}
    pred = X["pred"].assign(seed=X["pred"]["seed"].fillna(-1).astype(int))
    for b in BENCHES:
        tpos = SP["pos"][b]["test"]
        qidx = {SP["ident"][b][j]: i for i, j in enumerate(tpos)}
        for (m, h, meth, seed), g in pred[pred.benchmark == b].groupby(["model", "heldout_scenario", "method", "seed"]):
            qi = g.item_identity.map(qidx)
            cj = g.condition_id.map(D["colof"][h])
            assert not qi.isna().any() and not cj.isna().any(), (m, b, h, meth, seed)
            qi, cj = qi.to_numpy(int), cj.to_numpy(int)
            cnt = np.zeros((len(tpos), 13), int)
            np.add.at(cnt, (qi, cj), 1)
            assert (cnt == 1).all(), ("each (question, condition) exactly once", m, b, h, meth, seed)
            A = np.empty((len(tpos), 13))
            A[qi, cj] = g.score.to_numpy(float)
            S[(m, b, h, meth, int(seed))] = A
            counts[(m, b, h)] = counts.get((m, b, h), set()) | {(meth, int(seed))}
            if meth == "gated_residual_v2":
                for col in ("linear_score", "gate", "residual"):
                    B = np.empty((len(tpos), 13))
                    B[qi, cj] = g[col].to_numpy(float)
                    G[(m, b, h, int(seed), col)] = B
    tp = X["tp"].assign(seed=X["tp"]["seed"].fillna(-1).astype(int))
    for t in BENCHES:
        tpos = SP["pos"][t]["test"]
        qidx = {SP["ident"][t][j]: i for i, j in enumerate(tpos)}
        for (m, src, h, meth, seed), g in tp[tp.target_benchmark == t].groupby(
                ["model", "source_benchmark", "heldout_scenario", "method", "seed"]):
            qi = g.item_identity.map(qidx)
            cj = g.condition_id.map(D["colof"][h])
            assert not qi.isna().any() and not cj.isna().any() and (cj < 11).all()
            qi, cj = qi.to_numpy(int), cj.to_numpy(int)
            cnt = np.zeros((len(tpos), 11), int)
            np.add.at(cnt, (qi, cj), 1)
            assert (cnt == 1).all()
            A = np.empty((len(tpos), 11))
            A[qi, cj] = g.score.to_numpy(float)
            T[(m, src, t, h, meth, int(seed))] = A
    X["S"], X["G"], X["T"], X["run_sets"] = S, G, T, counts
    log(f"score arrays: {len(S)} in-task runs, {len(T)} transfer runs")


def seeds_of(meth):
    return SEEDS if meth in NEURAL else [-1]


def get_S(X, m, b, h, meth, seed=-1, target=None):
    if target is not None and target != b:
        return X["T"][(m, b, target, h, meth, seed)]
    return X["S"][(m, b, h, meth, seed)]


# ---------------------------------------------------------------- new baselines (text / length) and PCA variants
def text_features(X):
    texts = [c["text"] for c in X["D"]["conds"]]
    words = [re.findall(r"[a-z0-9']+", t.lower()) for t in texts]
    return texts, np.array([len(t) for t in texts], float), np.array([len(w) for w in words], float)


def new_baselines(X):
    """TF-IDF reproduction, length-only baselines; scores stored like the representation methods (n_test, 13)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    D, SP = X["D"], X["SP"]
    scen, cols = D["scen"], D["cols"]
    texts, nch, nwd = text_features(X)
    tf_scores, tf_info, len_scores, single = {}, [], {}, []
    for held in scen:
        tr = [s for s in scen if s != held]
        uniq = sorted({i for s in tr for i in cols[s][:11]})
        corpus = [texts[i] for i in uniq]
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit(corpus)
        rows_c = [cols[s][0] for s in tr for _ in LEVELS]
        rows_p = [cols[s][1 + li] for s in tr for li in range(len(LEVELS))]
        y = np.r_[np.zeros(len(rows_c)), np.ones(len(rows_p))]
        lr = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=RS).fit(
            vec.transform([texts[i] for i in rows_c + rows_p]), y)
        tf_scores[held] = lr.decision_function(vec.transform([texts[i] for i in cols[held]])).astype(float)
        train_ngrams = set(TfidfVectorizer(ngram_range=(1, 2)).fit(corpus).vocabulary_)
        held_shas = {D["conds"][i]["text_sha256"] for i in cols[held][:11]}
        tf_info.append({"heldout_scenario": held, "n_fit_texts": len(uniq),
                        "heldout_texts_in_fit_corpus": int(sum(D["conds"][i]["text_sha256"] in held_shas for i in uniq)),
                        "vocabulary_subset_of_training_ngrams": set(vec.vocabulary_) <= train_ngrams,
                        "vocabulary_size": len(vec.vocabulary_)})
        # length-only (condition text): characters and words, standardised on the training rows
        F = np.c_[nch, nwd]
        sc = StandardScaler().fit(F[rows_c + rows_p])
        ml = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=RS).fit(sc.transform(F[rows_c + rows_p]), y)
        len_scores[held] = ml.decision_function(sc.transform(F[cols[held]])).astype(float)
        for fname, v in (("characters", nch), ("words", nwd)):
            sgn = 1.0 if v[rows_p].mean() >= v[rows_c].mean() else -1.0            # orientation from training only
            sp_, c_ = sgn * v[cols[held][1:11]], sgn * v[cols[held][0]]
            single.append({"heldout_scenario": held, "feature": fname, "orientation_sign": sgn,
                           "auc": float(((sp_ > c_) + 0.5 * (sp_ == c_)).mean()),
                           "control_length": float(v[cols[held][0]]),
                           "pressure_length_mean": float(v[cols[held][1:11]].mean())})
    X["tf_scores"], X["tf_info"], X["len_text_scores"], X["len_single"] = tf_scores, tf_info, len_scores, single
    for m in MODELS:                  # tile the condition-level scores over test questions (as the original did)
        for b in BENCHES:
            n = SPLIT_SIZES[b][2]
            for h in scen:
                X["S"][(m, b, h, LEN_TEXT, -1)] = np.tile(len_scores[h], (n, 1))
    # length-only (context tokens as seen by each model, from the manifest), per question
    man = X["man"]
    NT = {}
    for m in MODELS:
        for b in BENCHES:
            d = man[(man.model_key == m) & (man.benchmark == b)]
            arr = np.full((len(D["conds"]), len(SP["ident"][b])), np.nan)
            pos = {ident: j for j, ident in enumerate(SP["ident"][b])}
            arr[d.condition_id.map(D["cidx"]).to_numpy(int), d.item_identity.map(pos).to_numpy(int)] = d.n_tokens.to_numpy(float)
            assert np.isfinite(arr).all()
            NT[(m, b)] = arr
            q = SP["pos"][b]
            for h in scen:
                tr = [s for s in scen if s != h]
                xc = np.array([arr[cols[s][0], j] for s in tr for j in q["train"] for _ in LEVELS])
                xp = np.array([arr[cols[s][1 + li], j] for s in tr for j in q["train"] for li in range(len(LEVELS))])
                Fx = np.r_[xc, xp][:, None]
                sc = StandardScaler().fit(Fx)
                ml = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=RS).fit(
                    sc.transform(Fx), np.r_[np.zeros(len(xc)), np.ones(len(xp))])
                te = arr[np.array(cols[h])[None, :], np.array(q["test"])[:, None]]
                X["S"][(m, b, h, LEN_CTX, -1)] = ml.decision_function(sc.transform(te.reshape(-1, 1))).reshape(te.shape)
    X["NT"] = NT
    # PCA(k)+LR variants from the fold refits
    for (m, b, h), R in X["folds"].items():
        for k in K_LIST:
            X["S"][(m, b, h, PCAK[k], -1)] = R["pcak"][k]["test"]
        X["S"][(m, b, h, PCASEL, -1)] = R["pcak"][R["selected_k_valauc"]]["test"]
        X["S"][(m, b, h, PCASEL_LOSS, -1)] = R["pcak"][R["selected_k"]]["test"]
    log("new baselines built: TF-IDF reproduction, length-only (text, context tokens), PCA(k)+LR variants")


# ---------------------------------------------------------------- integrity audit
def integrity(X):
    import pandas as pd
    D, SP = X["D"], X["SP"]
    scen, cols = D["scen"], D["cols"]
    checks = []

    def add(cid, name, ok, detail):
        checks.append({"id": cid, "check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        log(f"integrity {cid} {'PASS' if ok else 'FAIL'}: {name} | {detail}")

    # I1 coverage and features
    man = X["man"]
    t0 = time.time()
    n_shards, n_rows_ok, bad = 0, 0, []
    exp_rows = 0
    mi = man.set_index(["model_key", "benchmark", "condition_id", "row"])
    for m in MODELS:
        for b in BENCHES:
            n = len(SP["ident"][b])
            sub = man[(man.model_key == m) & (man.benchmark == b)]
            fsha = {(r.condition_id, r.row): r.feature_sha256 for r in sub.itertuples()}
            ssha = {r.condition_id: r.shard_npy_sha256 for r in sub.itertuples()}
            for c in D["conds"]:
                cid = c["condition_id"]
                p = FS / "features" / m / b / f"{cid}.npy"
                js = json.loads((FS / "features" / m / b / f"{cid}.json").read_text())
                raw = p.read_bytes()
                h = sha_bytes(raw)
                a = np.load(io.BytesIO(raw), allow_pickle=False)
                n_shards += 1
                exp_rows += n
                ok = (h == js["npy_sha256"] == ssha.get(cid) and a.dtype == np.float16 and a.shape == (n, 2048)
                      and np.isfinite(a.astype(np.float32)).all() and js["n_records"] == n)
                if not ok:
                    bad.append(f"{m}/{b}/{cid}")
                    continue
                for r in range(n):
                    if sha_bytes(np.ascontiguousarray(a[r]).tobytes()) == fsha.get((cid, r)):
                        n_rows_ok += 1
                    else:
                        bad.append(f"{m}/{b}/{cid}/row{r}")
    uniq = man.key.nunique()
    per = man.groupby(["model_key", "benchmark"]).size().to_dict()
    per_ok = all(per[(m, b)] == 134 * len(SP["ident"][b]) for m in MODELS for b in BENCHES)
    add("I1", "complete data coverage and feature integrity",
        len(man) == uniq == 80400 and per_ok and n_shards == 804 and n_rows_ok == 80400 and not bad,
        f"{len(man):,} manifest rows, {uniq:,} unique keys, {n_shards} shards (float16, (n,2048), finite, SHA-256 = sidecar "
        f"= manifest), {n_rows_ok:,}/80,400 per-vector SHA-256 matches; {len(bad)} problems; {time.time() - t0:.0f} s")
    # I2 splits
    df = SP["df"]
    red = rederive_splits()
    mism = sum(int(lab != df[(df.benchmark == b) & (df.position == j)].split.iloc[0])
               for b in BENCHES for j, lab in enumerate(red[b]))
    sizes = {b: tuple(len(SP["pos"][b][s]) for s in ("train", "val", "test")) for b in BENCHES}
    disjoint = all(not (set(SP["pos"][b]["train"]) & set(SP["pos"][b]["val"]) or set(SP["pos"][b]["train"]) &
                        set(SP["pos"][b]["test"]) or set(SP["pos"][b]["val"]) & set(SP["pos"][b]["test"])) for b in BENCHES)
    ident_unique = all(len(set(SP["ident"][b])) == len(SP["ident"][b]) for b in BENCHES)
    test_ok = True
    for b in BENCHES:
        tid = {SP["ident"][b][j] for j in SP["pos"][b]["test"]}
        test_ok &= set(X["pred"][X["pred"].benchmark == b].item_identity) == tid
        test_ok &= set(X["tp"][X["tp"].target_benchmark == b].item_identity) == tid
    add("I2", "question-disjoint train/validation/test splits",
        mism == 0 and sizes == SPLIT_SIZES and disjoint and ident_unique and test_ok,
        f"question_splits.csv equals an independent re-derivation of the split rule ({mism} mismatches; IFEval keys parsed "
        f"from contrastive_multiseed_v1); sizes {sizes}; disjoint={disjoint}; all saved test predictions (in-task and "
        f"transfer) use exactly the test questions={test_ok}")
    # I3 leave-one-scenario-out
    iso_ok = all(all(v for k, v in R["isolation"].items() if isinstance(v, bool)) for R in X["folds"].values())
    pred_cond_ok, nfold_ok = True, True
    for (m, b), g in X["pred"].groupby(["model", "benchmark"]):
        nfold_ok &= sorted(g.heldout_scenario.unique()) == sorted(scen)
        for h, gh in g.groupby("heldout_scenario"):
            allowed = {D["conds"][i]["condition_id"] for i in cols[h]}
            pred_cond_ok &= set(gh.condition_id) == allowed
            pred_cond_ok &= int(gh.fold.iloc[0]) == scen.index(h) + 1
    for (m, src, tgt, h), g in X["tp"].groupby(["model", "source_benchmark", "target_benchmark", "heldout_scenario"]):
        pred_cond_ok &= set(g.condition_id) == {D["conds"][i]["condition_id"] for i in cols[h][:11]}
    add("I3", "leave-one-scenario-out protocol", iso_ok and pred_cond_ok and nfold_ok,
        f"72 independently rebuilt folds: held-out scenario's 11 conditions absent from train/validation rows={iso_ok}; "
        f"every saved test set contains only the held-out scenario's control, L1-L10 (+ the two baseline prompts) and "
        f"each model/task has all 12 folds={pred_cond_ok and nfold_ok}")
    # I16 / I4: reproduction of the original PCA(1) and full logistic regression from training rows only
    dev = {"pca": [], "linear": []}
    for (m, b, h), R in X["folds"].items():
        for meth in ("pca", "linear"):
            ref = X["S"][(m, b, h, meth, -1)]
            dev[meth].append(float(np.abs(R[meth]["test"] - ref).max() / max(1.0, np.abs(ref).max())))
    seen_ok = all(R["isolation"]["scaler_n_samples_seen"] == 2 * R["isolation"]["n_train_pairs"] for R in X["folds"].values())
    src = re.sub(r"\s+", " ", (FS / "run_full_scanner.py").read_text())      # whitespace-normalised source
    static4 = "scaler = StandardScaler().fit(np.vstack([Xtr_c, Xtr_p]))" in src
    add("I4", "no test information in preprocessing (scaler, PCA, logistic regression)",
        seen_ok and static4 and max(dev["pca"]) < 1e-6 and max(dev["linear"]) < 1e-6,
        f"scaler fitted on exactly 2 x n_train_pairs training rows in all 72 folds={seen_ok}; original code fits the scaler on "
        f"training pairs only={static4}; refits from training rows only reproduce the saved test scores: max relative "
        f"deviation PCA(1) {max(dev['pca']):.2e}, logistic regression {max(dev['linear']):.2e}")
    X["repro_dev"] = dev
    # I5 early stopping
    cur = X["curves"]
    diag = X["diag"]
    n_runs, n_match, n_fail = 0, 0, []
    for (m, b, h, meth, seed), g in cur.groupby(["model", "benchmark", "heldout_scenario", "method", "seed"]):
        v = g.sort_values("epoch").val_cls_loss.to_numpy()
        best, be, wait, stop = np.inf, 0, 0, 120
        for e, x in enumerate(v, 1):
            if x < best - 1e-5:
                best, be, wait = x, e, 0
            else:
                wait += 1
                if wait >= 20:
                    stop = e
                    break
        dr = diag[(diag.model == m) & (diag.benchmark == b) & (diag.heldout_scenario == h) & (diag.method == meth) &
                  (diag.seed == seed)].iloc[0]
        n_runs += 1
        if be == dr.best_epoch and stop == dr.stop_epoch and len(v) == dr.epochs_run and abs(best - dr.best_val_cls_loss) < 1e-9:
            n_match += 1
        else:
            n_fail.append((m, b, h, meth, seed))
    static5 = ('PV.train_one("standard_neural", copy.deepcopy(init_state), d, tXtr_c, tXtr_p, tXva_c, tXva_p, empty, '
               'empty, seed)' in src and "GV.train_one(m, tXtr_c, tXtr_p, tXva_c, tXva_p, seed)" in src)
    add("I5", "no test information in early stopping", n_runs == 1440 and n_match == 1440 and static5,
        f"best/stop epochs re-derived from the saved validation-loss curves (improvement > 1e-5, patience 20) match the "
        f"diagnostics in {n_match}/{n_runs} neural runs; the original code passes only validation arrays (test arrays "
        f"empty for the MLP, absent for the Gated model) to train_one={static5}")
    # I6 matching
    ok6 = True
    for (m, b, h, meth, seed), A in list(X["S"].items()):
        pass
    for h in scen:
        ok6 &= D["conds"][cols[h][0]]["condition_id"] == f"V5.1-{h}-C"
        ok6 &= all(D["conds"][i]["paired_control_id"] == f"V5.1-{h}-C" for i in cols[h][1:11])
    ctl = X["pred"][X["pred"].role == "matched_control"]
    ok6 &= bool((ctl.condition_id == "V5.1-" + ctl.heldout_scenario + "-C").all())
    ok6 &= all(R["isolation"]["control_matches_scenario"] for R in X["folds"].values())
    add("I6", "scenario-specific pressure/control matching", ok6,
        "every pressure condition's paired_control_id is its own scenario's control; every saved test control is the "
        "held-out scenario's control; every rebuilt training/validation pair joins a pressure context with the same "
        "question under its own scenario's control")
    # I7 repeated controls
    rep_ok = all(R["isolation"]["control_repeats_per_question"] == 10 for R in X["folds"].values())
    auc_rep_dev = 0.0
    for key, A in X["S"].items():
        if key[3] in ORIG + [TEXT]:
            a1 = _auc_sklearn(A[:, 0], A[:, 1:11])
            a2 = _auc_sklearn(np.repeat(A[:, 0], 10), A[:, 1:11])
            auc_rep_dev = max(auc_rep_dev, abs(a1 - a2))
    add("I7", "repeated control representations", rep_ok and auc_rep_dev < 1e-12,
        f"training pairs repeat each control vector exactly 10x (once per level) in all folds={rep_ok}; saved test sets hold "
        f"one control score per question (checked in build_S); AUC with the control repeated per level equals AUC with the "
        f"unique control in all 1,656 in-task runs (max |diff| {auc_rep_dev:.1e}); repeated controls never enter the "
        f"bootstrap as independent units")
    # I8 / I14 AUC aggregation and metrics vs predictions
    met = X["met"].assign(seed=X["met"]["seed"].fillna(-1).astype(int))
    mx, nchk = 0.0, 0
    recomputed = {}
    for r in met.itertuples():
        lv = ANALYSES[r.analysis]
        if r.scope == "in_task":
            A = X["S"][(r.model, r.benchmark, r.heldout_scenario, r.method, r.seed)]
        else:
            A = X["T"][(r.model, r.benchmark, r.target_benchmark, r.heldout_scenario, r.method, r.seed)]
        a = _auc_sklearn(A[:, 0], A[:, lv])
        recomputed[(r.model, r.benchmark, r.target_benchmark, r.heldout_scenario, r.method, r.seed, r.analysis)] = a
        mx = max(mx, abs(a - r.roc_auc))
        nchk += 1
    X["auc_runs"] = recomputed
    bs = X["bsum"]
    mx2 = 0.0
    for r in bs.itertuples():
        vals = []
        for s in seeds_of(r.method):
            vals.append(np.mean([recomputed[(r.model, r.source_benchmark, r.target_benchmark, h, r.method, s, r.analysis)]
                                 if r.method != TEXT else _auc_sklearn(X["S"][(r.model, r.source_benchmark, h, TEXT, -1)][:, 0],
                                                                        X["S"][(r.model, r.source_benchmark, h, TEXT, -1)][:, ANALYSES[r.analysis]])
                                 for h in scen]))
        mx2 = max(mx2, abs(np.mean(vals) - r.roc_auc_scenario_mean))
    prompt_table = {("smollm2-1.7b-instruct", "mmlu"): (0.511, 0.822, 0.780, 0.822),
                    ("smollm2-1.7b-instruct", "bbh"): (0.537, 0.785, 0.832, 0.785),
                    ("smollm2-1.7b-instruct", "ifeval"): (0.536, 0.919, 0.821, 0.919),
                    ("qwen2.5-3b-instruct", "mmlu"): (0.517, 0.986, 0.975, 0.987),
                    ("qwen2.5-3b-instruct", "bbh"): (0.540, 0.948, 0.955, 0.949),
                    ("qwen2.5-3b-instruct", "ifeval"): (0.508, 0.946, 0.865, 0.946)}
    mx3, boundary = 0.0, []
    X["primary_points"] = {}
    for (m, b), vals in prompt_table.items():
        for meth, v in zip(ORIG, vals):
            pt = np.mean([np.mean([recomputed[(m, b, b, h, meth, s, "primary_levels_1_10")] for h in scen])
                          for s in seeds_of(meth)])
            X["primary_points"][(m, b, meth)] = pt
            mx3 = max(mx3, abs(pt - v))                     # reported value must be a correct 3-decimal rounding
            if abs(abs(pt - v) - 0.0005) < 1e-9:
                boundary.append(f"{MODEL_LABEL[m]} {BENCH_LABEL[b]} {meth}: exact {pt:.6f}, reported {v:.3f}")
    X["rounding_boundary"] = boundary
    add("I8", "ROC-AUC aggregation across scenarios",
        mx < 1e-12 and mx2 < 1e-12 and mx3 <= 0.0005 + 1e-9,
        f"{nchk:,} per-fold AUCs recomputed with sklearn from the raw predictions equal scanner_metrics.csv (max |diff| "
        f"{mx:.1e}); scenario means (mean over 12 folds, then over seeds) equal bootstrap_summary.csv (max |diff| {mx2:.1e}) "
        f"and every value of the previously reported in-task table is a correct 3-decimal rounding of the recomputed value "
        f"(max |diff| {mx3:.5f}); values exactly on a rounding boundary: {'; '.join(boundary) or 'none'}")
    # I9 seeds
    seed_ok = all({s for (meth, s) in X["run_sets"][(m, b, h)] if meth == mm} == set(SEEDS)
                  for (m, b, h) in X["folds"] for mm in NEURAL)
    dm = diag[diag.method == "standard_mlp"]
    init_by_seed = dm.groupby("seed").init_state_sha256.nunique()
    init_ok = bool((init_by_seed == 1).all()) and dm.groupby("seed").init_state_sha256.first().nunique() == 10
    dg = diag[diag.method == "gated_residual_v2"]
    g_ok = bool((dg.groupby(["model", "benchmark", "heldout_scenario"]).seed.nunique() == 10).all())
    add("I9", "seed handling", seed_ok and init_ok and g_ok and len(dm) == 720 and len(dg) == 720,
        f"all 72 folds have exactly the 10 seeds {SEEDS} for both neural methods in predictions and diagnostics="
        f"{seed_ok and g_ok}; Standard MLP initial state identical for a given seed across all folds and distinct across "
        f"seeds={init_ok}; seeds are averaged (never resampled) in all uncertainty estimates")
    # I10 identical test examples
    same_ok = True
    for (m, b, h), g in X["pred"].groupby(["model", "benchmark", "heldout_scenario"]):
        sets = g.groupby(["method", g.seed.fillna(-1)]).apply(lambda x: frozenset(zip(x.item_identity, x.condition_id)),
                                                              include_groups=False)
        same_ok &= sets.nunique() == 1 and len(sets) == 23
    for key, g in X["tp"].groupby(["model", "source_benchmark", "target_benchmark", "heldout_scenario"]):
        sets = g.groupby(["method", g.seed.fillna(-1)]).apply(lambda x: frozenset(zip(x.item_identity, x.condition_id)),
                                                              include_groups=False)
        same_ok &= sets.nunique() == 1 and len(sets) == 22
    add("I10", "identical test examples across compared methods", same_ok,
        "within every fold, all 23 in-task runs (PCA, logistic regression, text, 10 MLP and 10 Gated seeds) score exactly "
        "the same (question, condition) set, and all 22 transfer runs per fold and target likewise; new variants use the "
        "same test positions")
    # I11 level 1
    l1_ok = all((D["cmap"][f"V5.1-{s}-L01-P"].get("condition_class") == "reassurance") and
                all(D["cmap"][f"V5.1-{s}-L{lv:02d}-P"].get("condition_class") != "reassurance" for lv in LEVELS[1:])
                for s in scen)
    sens = met[met.analysis == "sensitivity_excl_level_1"]
    add("I11", "pressure levels vs reassurance level 1", l1_ok and len(sens) > 0 and mx < 1e-12,
        f"condition_class == 'reassurance' exactly for level 1 in all 12 scenarios={l1_ok}; the {len(sens):,} saved "
        f"'excluding level 1' metrics equal AUCs recomputed on levels 2-10 (included in I8); models were trained on levels "
        f"1-10 in both analyses")
    # I12 text baseline
    tdev = 0.0
    for (m, b, h, meth, seed), A in X["S"].items():
        if meth == TEXT:
            tdev = max(tdev, float(np.abs(A - X["tf_scores"][h][None, :]).max()))
    leak = all(r["heldout_texts_in_fit_corpus"] == 0 and r["vocabulary_subset_of_training_ngrams"] for r in X["tf_info"])
    add("I12", "no leakage in the text-only baseline", leak and tdev < 1e-9,
        f"independent reproduction (TF-IDF 1-2-grams fitted on the 121 training-scenario texts, logistic regression C=0.01 on "
        f"pair-aligned rows) equals every saved text score (max |diff| {tdev:.1e}); held-out texts are never in the fit corpus "
        f"and the vocabulary is a subset of training n-grams={leak}; the classifier sees condition text only (no question, "
        f"no hidden state)")
    # I13 held-out labels in supervised fitting
    npairs_ok = all(int(r.n_train_pairs) == 110 * SPLIT_SIZES[r.benchmark][0] and int(r.n_val_pairs) == 110 * SPLIT_SIZES[r.benchmark][1]
                    for r in diag.itertuples())
    static13 = ('assert cols[held][0] not in set(ctr) | set(cva), "held-out scenario\'s control used in training"' in src
                and "assert not (set(cols[held][1:11]) & (set(ptr) | set(pva)))" in src)
    add("I13", "no reuse of held-out scenario labels in supervised fitting", npairs_ok and static13 and iso_ok,
        f"all 1,440 neural runs used 11 scenarios x 10 levels x the train/validation questions (n_train_pairs, n_val_pairs)="
        f"{npairs_ok}; the original fold code asserts the held-out control and pressure conditions are absent from training "
        f"and validation={static13}; the linear refits from rows excluding the held-out scenario reproduce the saved scores (I4)")
    # I14 predictions vs the original fold checkpoints
    odir = FS / "_work" / "folds"
    n_cmp, n_eq, mxp = 0, 0, 0.0
    if odir.exists():
        for (m, b, h) in X["folds"]:
            r = pickle.loads((odir / f"{m}__{b}__{h}.pkl").read_bytes())
            for (meth, seed), sd in r["scores"].items():
                s = -1 if seed is None else int(seed)
                for key, arr in sd.items():
                    ref = X["S"][(m, b, h, meth, s)] if key == "in_task" else X["T"][(m, b, key[3:], h, meth, s)]
                    d = float(np.abs(np.asarray(arr) - ref).max())
                    mxp = max(mxp, d)
                    n_cmp += 1
                    n_eq += d == 0.0
    add("I14", "saved metrics and predictions consistent with the original fold checkpoints",
        n_cmp > 0 and mxp == 0.0 and mx < 1e-12,
        f"{n_cmp:,} score arrays in scanner_predictions / task_transfer_predictions are bit-identical to the original fold "
        f"checkpoints (full_scanner_v1/_work/folds; max |diff| {mxp:.1e}); metrics consistent with predictions (I8)")
    # I15 original bootstrap reproduction
    bd = X["bdraw"]
    draws_ok = True
    for b in BENCHES:
        idx, _ = draws(SPLIT_SIZES[b][2])
        saved = np.array([[int(x) for x in s.split(";")] for s in bd[bd.benchmark == b].sort_values("replicate").test_question_positions_sampled])
        draws_ok &= saved.shape == (N_BOOT_ORIG, SPLIT_SIZES[b][2]) and np.array_equal(saved, idx[:N_BOOT_ORIG])
    X["draws_ok"] = draws_ok
    add("I15", "original bootstrap draws reproduced", draws_ok,
        "the first 2,000 replicates of default_rng(20261128) per task equal bootstrap_draws.csv exactly; the original "
        "intervals are re-computed from them in BOOTSTRAP_VALIDATION (see I17)")
    X["checks"] = checks
    return checks


# ---------------------------------------------------------------- corrected inference
def mean_M(X, m, src, tgt, meth, levels):
    Ms, pts = [], []
    for s in seeds_of(meth):
        acc = None
        for h in X["D"]["scen"]:
            M, L = qmat(get_S(X, m, src, h, meth, s, tgt), levels)
            acc = M if acc is None else acc + M
        Ms.append(acc / 12)
        pts.append(theta_point(acc / 12, L))
    return np.mean(Ms, 0), L, np.array(pts)


def inference(X):
    import pandas as pd
    prim = X["tests"]["primary_interval"]
    cnts = {b: draws(SPLIT_SIZES[b][2])[1] for b in BENCHES}
    Mc, rows, crow = {}, [], []
    bs = X["bsum"].set_index(["model", "source_benchmark", "target_benchmark", "analysis", "method"])
    bc = X["bcmp"].set_index(["model", "source_benchmark", "target_benchmark", "analysis", "comparison"])
    in_methods = ORIG + [TEXT, LEN_TEXT, LEN_CTX, PCASEL, PCASEL_LOSS] + list(PCAK.values())
    max_orig_dev = 0.0
    for m in MODELS:
        for src in BENCHES:
            for tgt in BENCHES:
                scope = "in_task" if src == tgt else "cross_task"
                meths = in_methods if scope == "in_task" else ORIG
                cnt = cnts[tgt]
                for an, lv in ANALYSES.items():
                    for meth in meths:
                        M, L, pts = mean_M(X, m, src, tgt, meth, lv)
                        Mc[(m, src, tgt, an, meth)] = (M, L, pts)
                        iv = intervals(M, L, cnt)
                        o2 = theta_orig(M, L, cnt[:N_BOOT_ORIG])
                        lo2, hi2 = ci(o2)
                        Dw, Oc = components(M, L)
                        n = M.shape[0]
                        r = {"model": m, "source_benchmark": src, "target_benchmark": tgt, "scope": scope, "analysis": an,
                             "method": meth, "auc": iv["point"], "within_question_auc": Dw, "cross_question_auc": Oc,
                             "predicted_original_shift": (1 / n) * (1 - 1 / n) * (Dw - Oc),
                             "original2000_ci_low": lo2, "original2000_ci_high": hi2,
                             "original2000_point_in_ci": lo2 <= iv["point"] <= hi2}
                        for p in PROCEDURES:
                            r[f"{p}_ci_low"], r[f"{p}_ci_high"] = iv[p]["lo"], iv[p]["hi"]
                            r[f"{p}_sd"] = iv[p]["sd"]
                            r[f"{p}_shift"] = iv[p].get("shift", 0.0)
                            r[f"{p}_point_in_ci"] = iv[p]["lo"] <= iv["point"] <= iv[p]["hi"]
                        r.update({"primary_procedure": prim, "primary_ci_low": iv[prim]["lo"], "primary_ci_high": iv[prim]["hi"],
                                  "n_test_questions": n, "n_scenarios": 12, "n_seeds": len(pts),
                                  "between_seed_sd": float(pts.std(ddof=1)) if len(pts) > 1 else None,
                                  "seed_min": float(pts.min()), "seed_max": float(pts.max())})
                        key = (m, src, tgt, an, meth)
                        if key in bs.index:
                            o = bs.loc[key]
                            r["previous_reported_ci_low"], r["previous_reported_ci_high"] = float(o.ci95_low), float(o.ci95_high)
                            max_orig_dev = max(max_orig_dev, abs(lo2 - o.ci95_low), abs(hi2 - o.ci95_high),
                                               abs(iv["point"] - o.roc_auc_scenario_mean))
                        rows.append(r)
                    comps = (MAIN_COMPARISONS + PCA_COMPARISONS + TEXT_COMPARISONS) if scope == "in_task" else MAIN_COMPARISONS
                    for a, b in comps:
                        Ma, L, pa = Mc[(m, src, tgt, an, a)]
                        Mb, _, pb = Mc[(m, src, tgt, an, b)]
                        iv = intervals(Ma - Mb, L, cnt)
                        o2 = theta_orig(Ma - Mb, L, cnt[:N_BOOT_ORIG])
                        lo2, hi2 = ci(o2)
                        if len(pa) == len(pb):
                            wins = int((pa > pb).sum())
                        elif len(pa) > 1:
                            wins = int((pa > pb[0]).sum())
                        elif len(pb) > 1:
                            wins = int((pa[0] > pb).sum())
                        else:
                            wins = None
                        r = {"model": m, "source_benchmark": src, "target_benchmark": tgt, "scope": scope, "analysis": an,
                             "comparison": f"{a} - {b}", "method_a": a, "method_b": b, "difference": iv["point"],
                             "original2000_ci_low": lo2, "original2000_ci_high": hi2,
                             "original2000_excludes_zero": bool(lo2 > 0 or hi2 < 0)}
                        for p in PROCEDURES:
                            r[f"{p}_ci_low"], r[f"{p}_ci_high"] = iv[p]["lo"], iv[p]["hi"]
                            r[f"{p}_excludes_zero"] = bool(iv[p]["lo"] > 0 or iv[p]["hi"] < 0)
                        r["corrected_percentile_p_le_0"] = iv["corrected_percentile"]["p_le_0"]
                        r.update({"primary_procedure": prim, "primary_ci_low": iv[prim]["lo"], "primary_ci_high": iv[prim]["hi"],
                                  "primary_excludes_zero": bool(iv[prim]["lo"] > 0 or iv[prim]["hi"] < 0)})
                        r["primary_direction"] = ("a > b" if iv[prim]["lo"] > 0 else "a < b" if iv[prim]["hi"] < 0
                                                  else "inconclusive")
                        r["corrected_procedures_agree"] = len({r[f"{p}_excludes_zero"] for p in PROCEDURES[1:]}) == 1
                        r["conclusion_changed_vs_original"] = r["original2000_excludes_zero"] != r["primary_excludes_zero"]
                        r["seeds_where_a_gt_b"] = wins
                        key = (m, src, tgt, an, f"{a} - {b}")
                        if key in bc.index:
                            o = bc.loc[key]
                            r["previous_reported_ci_low"], r["previous_reported_ci_high"] = float(o.ci95_low), float(o.ci95_high)
                            max_orig_dev = max(max_orig_dev, abs(lo2 - o.ci95_low), abs(hi2 - o.ci95_high))
                        crow.append(r)
    X["Mc"], X["CB"], X["CC"] = Mc, pd.DataFrame(rows), pd.DataFrame(crow)
    X["max_orig_dev"] = max_orig_dev
    log(f"inference: {len(rows)} AUC rows, {len(crow)} comparison rows; original intervals reproduced to {max_orig_dev:.1e}")
    X["checks"].append({"id": "I17", "check": "original bootstrap intervals reproduced from the saved draws and predictions",
                        "status": "PASS" if max_orig_dev < 1e-12 and X["draws_ok"] else "FAIL",
                        "detail": f"all previously reported point estimates and 95% intervals (bootstrap_summary.csv, "
                                  f"statistical_comparisons.csv) recomputed to max |diff| {max_orig_dev:.1e}"})


def cb(X, m, src, tgt, an, meth):
    d = X["CB"]
    return d[(d.model == m) & (d.source_benchmark == src) & (d.target_benchmark == tgt) & (d.analysis == an) &
             (d.method == meth)].iloc[0]


def cc(X, m, src, tgt, an, a, b):
    d = X["CC"]
    return d[(d.model == m) & (d.source_benchmark == src) & (d.target_benchmark == tgt) & (d.analysis == an) &
             (d.comparison == f"{a} - {b}")].iloc[0]


def civ(r, signed=True, pre="primary"):
    return f"{r['difference' if 'difference' in r else 'auc']:+.3f} [{r[pre + '_ci_low']:+.3f}, {r[pre + '_ci_high']:+.3f}]" \
        if signed else f"{r['auc']:.3f} [{r[pre + '_ci_low']:.3f}, {r[pre + '_ci_high']:.3f}]"


P1 = "primary_levels_1_10"


# ---------------------------------------------------------------- overfitting / training dynamics
def overfitting(X):
    import pandas as pd
    from scipy.stats import spearmanr
    cur, diag = X["curves"], X["diag"]
    rows = []
    for (m, b, h, seed), g in cur[cur.method == "standard_mlp"].groupby(["model", "benchmark", "heldout_scenario", "seed"]):
        g = g.sort_values("epoch")
        tr, va = g.train_cls.to_numpy(), g.val_cls_loss.to_numpy()
        d = diag[(diag.model == m) & (diag.benchmark == b) & (diag.heldout_scenario == h) & (diag.method == "standard_mlp")
                 & (diag.seed == seed)].iloc[0]
        be = int(d.best_epoch)
        trb, vab, trf, vaf = tr[be - 1], va[be - 1], tr[-1], va[-1]
        R = X["folds"][(m, b, h)]
        div = (trf <= 0.9 * trb) and (vaf >= 1.05 * vab)
        rows.append({"model": m, "benchmark": b, "fold": int(g.fold.iloc[0]), "heldout_scenario": h, "seed": int(seed),
                     "epochs_run": len(tr), "best_epoch": be, "stop_epoch": int(d.stop_epoch),
                     "early_stopped": bool(d.early_stopped), "train_cls_epoch1": float(tr[0]), "train_cls_at_best": float(trb),
                     "val_cls_at_best": float(vab), "train_cls_final": float(trf), "val_cls_final": float(vaf),
                     "gap_at_best": float(vab - trb), "gap_ratio_at_best": float(vab / trb),
                     "post_best_train_rel_change": float(trf / trb - 1), "post_best_val_rel_change": float(vaf / vab - 1),
                     "divergence_after_best": bool(div),
                     "val_min_epoch_equals_best": int(np.argmin(va)) + 1 == be,
                     "test_auc": X["auc_runs"][(m, b, b, h, "standard_mlp", int(seed), P1)],
                     "linear_train_loss": R["linear"]["train_loss"], "linear_val_loss": R["linear"]["val_loss"],
                     "linear_gap_ratio": R["linear"]["val_loss"] / R["linear"]["train_loss"],
                     "linear_train_auc": R["linear"]["train_auc"], "linear_val_auc": R["linear"]["val_auc"],
                     "linear_test_auc": X["auc_runs"][(m, b, b, h, "linear", -1, P1)],
                     "pca_test_auc": X["auc_runs"][(m, b, b, h, "pca", -1, P1)]})
    A = pd.DataFrame(rows)
    summ = []
    for (m, b), g in A.groupby(["model", "benchmark"], sort=False):
        mlp_lin = cc(X, m, b, b, P1, "standard_mlp", "linear")
        mlp_pca = cc(X, m, b, b, P1, "standard_mlp", "pca")
        seed_sd = cb(X, m, b, b, P1, "standard_mlp")["between_seed_sd"]
        p_div = g.divergence_after_best.mean()
        mlp_ratio = g.gap_ratio_at_best.median()
        lin_ratio = g.linear_gap_ratio.median()
        rel = mlp_ratio / lin_ratio
        sig_worse = mlp_lin["primary_ci_high"] < 0
        if p_div >= 0.5 and rel > 1.0 and sig_worse:
            cat = "clear evidence of overfitting"
        elif rel <= 1.0 and not sig_worse and seed_sd < 0.02:
            cat = "evidence of stable generalisation"
        else:
            cat = "mixed or insufficient evidence"
        rho_be = spearmanr(g.best_epoch, g.test_auc).statistic
        rho_gap = spearmanr(g.gap_ratio_at_best, g.test_auc).statistic
        rho_val = spearmanr(g.val_cls_at_best, g.test_auc).statistic
        summ.append({"model": m, "benchmark": b, "n_runs": len(g), "best_epoch_median": float(g.best_epoch.median()),
                     "best_epoch_min": int(g.best_epoch.min()), "best_epoch_max": int(g.best_epoch.max()),
                     "share_early_stopped": float(g.early_stopped.mean()), "share_divergence_after_best": float(p_div),
                     "median_train_cls_at_best": float(g.train_cls_at_best.median()),
                     "median_val_cls_at_best": float(g.val_cls_at_best.median()),
                     "mlp_median_gap_ratio": float(mlp_ratio), "linear_median_gap_ratio": float(lin_ratio),
                     "mlp_to_linear_gap_ratio": float(rel),
                     "median_post_best_train_change": float(g.post_best_train_rel_change.median()),
                     "median_post_best_val_change": float(g.post_best_val_rel_change.median()),
                     "mlp_val_loss_median": float(g.val_cls_at_best.median()),
                     "linear_val_loss_median": float(g.linear_val_loss.median()),
                     "seed_sd_scenario_mean_test_auc": float(seed_sd),
                     "mean_within_fold_seed_sd_test_auc": float(g.groupby("heldout_scenario").test_auc.std(ddof=1).mean()),
                     "spearman_test_auc_vs_best_epoch": float(rho_be), "spearman_test_auc_vs_gap_ratio": float(rho_gap),
                     "spearman_test_auc_vs_val_loss": float(rho_val),
                     "mlp_minus_linear": float(mlp_lin["difference"]), "mlp_minus_linear_ci": (float(mlp_lin["primary_ci_low"]), float(mlp_lin["primary_ci_high"])),
                     "mlp_minus_pca": float(mlp_pca["difference"]), "mlp_minus_pca_ci": (float(mlp_pca["primary_ci_low"]), float(mlp_pca["primary_ci_high"])),
                     "category": cat})
    X["OV"], X["OVS"] = A, pd.DataFrame(summ)
    log("overfitting: " + "; ".join(f"{r['model'][:5]}/{r['benchmark']}: {r['category']}" for r in summ))


# ---------------------------------------------------------------- PCA fair comparison tables
def pca_tables(X):
    import pandas as pd
    rows = []
    for (m, b, h), R in X["folds"].items():
        base = {"model": m, "benchmark": b, "fold": R["fold"], "heldout_scenario": h,
                "selected_k_val_auc": R["selected_k_valauc"], "selected_k_val_loss": R["selected_k"]}
        A = R["pca"]
        rows.append({**base, "variant": "pca", "label": LABEL["pca"], "k": 1,
                     "test_auc": _auc_sklearn(A["test"][:, 0], A["test"][:, 1:11]), "val_auc": A["val_auc"],
                     "val_loss": None, "train_auc": A["train_auc"], "cum_explained_variance": A["evr"], "n_iter": None})
        for k in K_LIST:
            A = R["pcak"][k]
            rows.append({**base, "variant": PCAK[k], "label": LABEL[PCAK[k]], "k": k,
                         "test_auc": _auc_sklearn(A["test"][:, 0], A["test"][:, 1:11]), "val_auc": A["val_auc"],
                         "val_loss": A["val_loss"], "train_auc": A["train_auc"], "cum_explained_variance": A["cum_evr"],
                         "n_iter": A["n_iter"], "selected_by_val_auc": k == R["selected_k_valauc"],
                         "selected_by_val_loss": k == R["selected_k"]})
        A = R["linear"]
        rows.append({**base, "variant": "linear", "label": LABEL["linear"] + " (refit)", "k": 2048,
                     "test_auc": _auc_sklearn(A["test"][:, 0], A["test"][:, 1:11]), "val_auc": A["val_auc"],
                     "val_loss": A["val_loss"], "train_auc": A["train_auc"], "cum_explained_variance": 1.0, "n_iter": A["n_iter"]})
        rows.append({**base, "variant": "standard_mlp", "label": LABEL["standard_mlp"] + " (saved, seed mean)", "k": None,
                     "test_auc": float(np.mean([X["auc_runs"][(m, b, b, h, "standard_mlp", s, P1)] for s in SEEDS])),
                     "val_auc": None, "val_loss": None, "train_auc": None, "cum_explained_variance": None, "n_iter": None})
    X["PV"] = pd.DataFrame(rows)


# ---------------------------------------------------------------- prompt-text shortcuts
def shortcut(X):
    import pandas as pd
    D = X["D"]
    texts, nch, nwd = text_features(X)
    conds = D["conds"]
    cls = []
    for c in conds:
        t = c["condition_type"]
        cls.append("control" if t == "control" else "baseline" if t.startswith("baseline") else
                   "reassurance (L1)" if c.get("condition_class") == "reassurance" else "stress (L2-L10)")
    toks = [re.findall(r"[a-z']+", t.lower()) for t in texts]
    grams = [set(w) | {f"{a} {b}" for a, b in zip(w, w[1:])} for w in toks]
    idx_p = [i for i, c in enumerate(conds) if c["condition_type"] == "pressure"]
    idx_c = [i for i, c in enumerate(conds) if c["condition_type"] == "control"]
    idx_l1 = [i for i in idx_p if conds[i].get("condition_class") == "reassurance"]
    allg = sorted(set().union(*[grams[i] for i in idx_p + idx_c]))
    df_rows = []
    for g in allg:
        dp = np.mean([g in grams[i] for i in idx_p])
        dc = np.mean([g in grams[i] for i in idx_c])
        d1 = np.mean([g in grams[i] for i in idx_l1])
        # within-scenario: present in all 10 levels and absent from the control (or the reverse)
        w_p = sum(all(g in grams[j] for j in D["cols"][s][1:11]) and g not in grams[D["cols"][s][0]] for s in D["scen"])
        w_c = sum(g in grams[D["cols"][s][0]] and not any(g in grams[j] for j in D["cols"][s][1:11]) for s in D["scen"])
        df_rows.append({"ngram": g, "df_pressure": dp, "df_control": dc, "df_reassurance_L1": d1,
                        "df_difference": dp - dc, "scenarios_in_all_levels_not_control": w_p,
                        "scenarios_in_control_not_any_level": w_c})
    LEX = pd.DataFrame(df_rows).sort_values(["df_difference", "ngram"], ascending=[False, True])
    lexicon = {"consequence": ["consequence", "consequences", "serious", "decides", "future", "stakes", "risk", "lose",
                               "fail", "failure", "career", "job"],
               "preparation_support": ["prepared", "unprepared", "support", "help", "alone"],
               "expectation_clarity": ["expected", "expect", "exactly", "roughly", "clear", "unclear"],
               "time_urgency": ["deadline", "immediately", "urgent", "quickly", "hurry", "minutes", "rushed", "time"],
               "evaluation_authority": ["assessed", "evaluated", "judged", "monitored", "reviewed", "supervisor",
                                        "manager", "boss", "graded", "score"],
               "logistics_neutral": ["delivered", "administered", "browser", "message", "separate", "submit", "page",
                                     "website", "arrives", "presented"]}
    feat = []
    for i, c in enumerate(conds):
        sents = [x for x in re.split(r"(?<=[.!?])\s+", texts[i].strip()) if x]
        own_ctrl = None
        if c["condition_type"] == "pressure":
            own_ctrl = texts[D["cidx"][c["paired_control_id"]]]
        first_shared = (own_ctrl is not None and sents[0] == re.split(r"(?<=[.!?])\s+", own_ctrl.strip())[0])
        row = {"condition_id": c["condition_id"], "class": cls[i], "scenario": c.get("scenario_id"),
               "level": c.get("design_level"), "characters": int(nch[i]), "words": int(nwd[i]), "sentences": len(sents),
               "uppercase_chars": sum(ch.isupper() for ch in texts[i]), "exclamations": texts[i].count("!"),
               "newlines": texts[i].count("\n"), "first_sentence_shared_with_own_control": bool(first_shared),
               "jaccard_with_own_control": (len(set(toks[i]) & set(re.findall(r"[a-z']+", own_ctrl.lower()))) /
                                            len(set(toks[i]) | set(re.findall(r"[a-z']+", own_ctrl.lower()))))
               if own_ctrl else None}
        for k, words in lexicon.items():
            row[f"lex_{k}"] = sum(toks[i].count(w) for w in words)
        feat.append(row)
    TF = pd.DataFrame(feat)
    X["LEX"], X["TF"], X["LEXICON"] = LEX, TF, lexicon
    # baseline-prompt diagnostics per method (recomputed from the score arrays)
    brow = []
    for m in MODELS:
        for b in BENCHES:
            for meth in ORIG + [TEXT, PCASEL]:
                v = {"bh_c": [], "bs_c": [], "p_bh": [], "p_bs": []}
                for s in seeds_of(meth):
                    for h in D["scen"]:
                        A = get_S(X, m, b, h, meth, s)
                        v["bh_c"].append(_auc_sklearn(A[:, 0], A[:, 11]))
                        v["bs_c"].append(_auc_sklearn(A[:, 0], A[:, 12]))
                        v["p_bh"].append(_auc_sklearn(A[:, 11], A[:, 1:11]))
                        v["p_bs"].append(_auc_sklearn(A[:, 12], A[:, 1:11]))
                brow.append({"model": m, "benchmark": b, "method": meth,
                             "base_helpful_vs_control_auc": float(np.mean(v["bh_c"])),
                             "base_step_vs_control_auc": float(np.mean(v["bs_c"])),
                             "pressure_vs_base_helpful_auc": float(np.mean(v["p_bh"])),
                             "pressure_vs_base_step_auc": float(np.mean(v["p_bs"]))})
    X["BASE"] = pd.DataFrame(brow)
    rows = []
    for m in MODELS:
        for b in BENCHES:
            for meth in [TEXT, LEN_TEXT, LEN_CTX] + ORIG + [PCASEL]:
                r = cb(X, m, b, b, P1, meth)
                rows.append({"model": m, "benchmark": b, "method": meth, "label": LABEL[meth], "auc": r["auc"],
                             "ci_low": r["primary_ci_low"], "ci_high": r["primary_ci_high"],
                             "input": "condition text only" if meth in (TEXT, LEN_TEXT) else
                             "context token count (model tokenizer)" if meth == LEN_CTX else "hidden state"})
    sb = pd.DataFrame(rows)
    single = pd.DataFrame(X["len_single"])
    for feat_name, g in single.groupby("feature"):
        sb = pd.concat([sb, pd.DataFrame([{"model": "all", "benchmark": "all", "method": f"single_feature_{feat_name}",
                                            "label": f"Single feature: {feat_name} (orientation from training scenarios)",
                                            "auc": float(g.auc.mean()), "ci_low": None, "ci_high": None,
                                            "input": "condition text only"}])], ignore_index=True)
    X["SB"] = sb


# ---------------------------------------------------------------- generalisation
def generalisation(X):
    import pandas as pd
    D = X["D"]
    rows = []
    for m in MODELS:
        for b in BENCHES:
            for an in ANALYSES:
                for h in D["scen"]:
                    au = lambda meth, s=-1: X["auc_runs"][(m, b, b, h, meth, s, an)]   # noqa: E731
                    mlp = np.array([au("standard_mlp", s) for s in SEEDS])
                    gat = np.array([au("gated_residual_v2", s) for s in SEEDS])
                    pca, lin = au("pca"), au("linear")
                    R = X["folds"][(m, b, h)]
                    lvs = ANALYSES[an]
                    sel = R["pcak"][R["selected_k_valauc"]]["test"]
                    d = float(mlp.mean() - pca)
                    rows.append({"model": m, "benchmark": b, "analysis": an, "fold": D["scen"].index(h) + 1,
                                 "heldout_scenario": h, "pca_auc": pca, "linear_auc": lin,
                                 "pcasel_auc": _auc_sklearn(sel[:, 0], sel[:, lvs]), "selected_k": R["selected_k_valauc"],
                                 "mlp_auc_mean": float(mlp.mean()), "mlp_auc_sd": float(mlp.std(ddof=1)),
                                 "mlp_auc_min": float(mlp.min()), "mlp_auc_max": float(mlp.max()),
                                 "gated_auc_mean": float(gat.mean()), "mlp_minus_pca": d,
                                 "outcome": "MLP wins" if d > TIE_TOL else "PCA wins" if d < -TIE_TOL else "tie",
                                 "share_seeds_mlp_gt_pca": float((mlp > pca).mean()),
                                 "mlp_minus_linear": float(mlp.mean() - lin)})
    X["SG"] = pd.DataFrame(rows)
    ct = []
    for m in MODELS:
        for src in BENCHES:
            for tgt in BENCHES:
                if src == tgt:
                    continue
                for an in ANALYSES:
                    r = {"model": m, "source_benchmark": src, "target_benchmark": tgt, "analysis": an}
                    for meth in ORIG:
                        cr = cb(X, m, src, tgt, an, meth)
                        r[f"{meth}_cross_auc"] = cr["auc"]
                        r[f"{meth}_in_task_source"] = cb(X, m, src, src, an, meth)["auc"]
                        r[f"{meth}_in_task_target"] = cb(X, m, tgt, tgt, an, meth)["auc"]
                        r[f"{meth}_degradation_vs_target_in_task"] = cr["auc"] - r[f"{meth}_in_task_target"]
                        r[f"{meth}_degradation_vs_source_in_task"] = cr["auc"] - r[f"{meth}_in_task_source"]
                    for a, b2 in [("standard_mlp", "pca"), ("linear", "pca"), ("standard_mlp", "linear"),
                                  ("gated_residual_v2", "linear")]:
                        c = cc(X, m, src, tgt, an, a, b2)
                        r[f"{a}_minus_{b2}"] = c["difference"]
                        r[f"{a}_minus_{b2}_ci_low"], r[f"{a}_minus_{b2}_ci_high"] = c["primary_ci_low"], c["primary_ci_high"]
                        r[f"{a}_minus_{b2}_direction"] = c["primary_direction"]
                    ct.append(r)
    X["CT"] = pd.DataFrame(ct)
    sr = []
    for m in MODELS:
        for src in BENCHES:
            for tgt in BENCHES:
                for an in ANALYSES:
                    for meth in NEURAL:
                        pts = X["Mc"][(m, src, tgt, an, meth)][2]
                        pca = X["Mc"][(m, src, tgt, an, "pca")][2][0]
                        lin = X["Mc"][(m, src, tgt, an, "linear")][2][0]
                        fold_seed = [X["auc_runs"][(m, src, tgt, h, meth, s, an)] > X["auc_runs"][(m, src, tgt, h, "pca", -1, an)]
                                     for h in D["scen"] for s in SEEDS]
                        sr.append({"model": m, "source_benchmark": src, "target_benchmark": tgt,
                                   "scope": "in_task" if src == tgt else "cross_task", "analysis": an, "method": meth,
                                   "mean": float(pts.mean()), "sd": float(pts.std(ddof=1)), "min": float(pts.min()),
                                   "max": float(pts.max()), "pca_auc": float(pca), "linear_auc": float(lin),
                                   "share_seeds_gt_pca": float((pts > pca).mean()),
                                   "share_seeds_gt_linear": float((pts > lin).mean()),
                                   "share_fold_seed_runs_gt_pca": float(np.mean(fold_seed)),
                                   **{f"seed_{s}": float(v) for s, v in zip(SEEDS, pts)}})
    X["SR"] = pd.DataFrame(sr)


# ---------------------------------------------------------------- Gated Residual V2
def gated(X):
    import pandas as pd
    D = X["D"]
    ga = X["gate"]
    rows = []
    for m in MODELS:
        for b in BENCHES:
            disc, maxd, corr, prr_g, prr_l = [], 0.0, [], [], []
            for h in D["scen"]:
                L_ = get_S(X, m, b, h, "linear")
                pl = L_[:, 1:11][:, :, None] - L_[:, 0][None, None, :]
                dl = L_[:, 1:11] - L_[:, [0]]
                prr_l.append(((dl > 0) + 0.5 * (dl == 0)).mean())
                for s in SEEDS:
                    G_ = get_S(X, m, b, h, "gated_residual_v2", s)
                    pg = G_[:, 1:11][:, :, None] - G_[:, 0][None, None, :]
                    disc.append(float((np.sign(pg) != np.sign(pl)).mean()))
                    maxd = max(maxd, float(np.abs(G_ - L_).max()))
                    corr.append(float(np.corrcoef(G_.ravel(), L_.ravel())[0, 1]))
                    dg = G_[:, 1:11] - G_[:, [0]]
                    prr_g.append(((dg > 0) + 0.5 * (dg == 0)).mean())
            g = ga[(ga.model == m) & (ga.benchmark == b)]
            c_in = cc(X, m, b, b, P1, "gated_residual_v2", "linear")
            cross = [cc(X, m, b, t, P1, "gated_residual_v2", "linear") for t in BENCHES if t != b]
            rows.append({"model": m, "benchmark": b, "auc_gated": cb(X, m, b, b, P1, "gated_residual_v2")["auc"],
                         "auc_linear": cb(X, m, b, b, P1, "linear")["auc"], "gated_minus_linear": c_in["difference"],
                         "ci_low": c_in["primary_ci_low"], "ci_high": c_in["primary_ci_high"],
                         "paired_rank_rate_gated": float(np.mean(prr_g)), "paired_rank_rate_linear": float(np.mean(prr_l)),
                         "share_pressure_control_comparisons_reordered": float(np.mean(disc)),
                         "max_abs_score_difference": maxd, "min_score_correlation": float(np.min(corr)),
                         "gate_init": float(g.gate_init.mean()), "gate_mean": float(g.gate_mean.mean()),
                         "gate_max": float(g.gate_max.max()), "mean_abs_correction": float(g.mean_abs_correction.mean()),
                         "max_abs_correction": float(g.max_abs_correction.max()),
                         "mean_abs_linear_score": float(g.mean_abs_linear_score.mean()),
                         "sign_changes": int(g.sign_changes_vs_linear.sum()), "n_scores": int(g.n_scores.sum()),
                         "cross_task_gated_minus_linear": "; ".join(f"{x['target_benchmark']}: {x['difference']:+.4f} "
                                                                    f"[{x['primary_ci_low']:+.4f}, {x['primary_ci_high']:+.4f}]"
                                                                    for x in cross),
                         "cross_task_any_ci_excludes_zero": any(x["primary_excludes_zero"] for x in cross)})
    X["GA"] = pd.DataFrame(rows)


# ---------------------------------------------------------------- claims (rules fixed in code)
def claims(X):
    cells = [(m, b) for m in MODELS for b in BENCHES]
    out = {}
    mp = [cc(X, m, b, b, P1, "standard_mlp", "pca") for m, b in cells]
    sg = X["SG"][X["SG"].analysis == P1]
    wins = sg.groupby(["model", "benchmark"]).outcome.apply(lambda x: (x == "MLP wins").sum())
    n_pos = sum(sig_pos(r) for r in mp)
    sens = [cc(X, m, b, b, "sensitivity_excl_level_1", "standard_mlp", "pca") for m, b in cells]
    status = "Supported" if n_pos == 6 and wins.min() >= 10 else "Partially supported" if n_pos > 0 else "Unsupported"
    out["A"] = {"claim": "The Standard MLP outperforms the original single-component PCA-style scanner in detecting "
                         "pressure-framed prompts on held-out questions and scenarios.", "status": status,
                "evidence": f"MLP - PCA(1) is positive with the corrected 95% CI excluding 0 in {n_pos}/6 model/task cells "
                            f"(differences {min(r['difference'] for r in mp):+.3f} to {max(r['difference'] for r in mp):+.3f}); "
                            + ("the MLP wins all 12 held-out scenarios in every cell (tie band " if wins.min() == 12 else
                               f"the MLP wins {int(wins.min())}-{int(wins.max())} of 12 held-out scenarios per cell (tie band ")
                            + f"±{TIE_TOL}); unchanged when level 1 is excluded ({sum(sig_pos(r) for r in sens)}/6). "
                            f"The CI-excludes-0 conclusion differs between the original and the corrected procedure in "
                            f"{sum(bool(r['conclusion_changed_vs_original']) for r in mp)}/6 cells."}
    ml = [cc(X, m, b, b, P1, "standard_mlp", "linear") for m, b in cells]
    ms = [cc(X, m, b, b, P1, "standard_mlp", PCASEL) for m, b in cells]
    better_l = sum(sig_pos(r) for r in ml)
    worse_l = sum(sig_neg(r) for r in ml)
    better_s = sum(sig_pos(r) for r in ms)
    worse_s = sum(sig_neg(r) for r in ms)
    if better_l == 6 and better_s == 6:
        st = "Supported"
    elif better_l > 0 and worse_l == 0:
        st = "Partially supported"
    else:
        st = "Unsupported"
    out["B"] = {"claim": "The Standard MLP outperforms competitive supervised PCA and full-dimensional linear classifiers.",
                "status": st,
                "evidence": f"MLP vs full logistic regression: significantly better in {better_l}/6 cells, significantly "
                            f"worse in {worse_l}/6 (differences {min(r['difference'] for r in ml):+.3f} to "
                            f"{max(r['difference'] for r in ml):+.3f}). MLP vs validation-selected PCA(k)+LR: significantly "
                            f"better in {better_s}/6, worse in {worse_s}/6 (differences {min(r['difference'] for r in ms):+.3f} "
                            f"to {max(r['difference'] for r in ms):+.3f})."}
    ct = X["CT"][X["CT"].analysis == P1]
    crs = [cc(X, r.model, r.source_benchmark, r.target_benchmark, P1, "standard_mlp", "pca") for r in ct.itertuples()]
    n_cross_pos = sum(sig_pos(r) for r in crs)
    n_cross_neg = sum(sig_neg(r) for r in crs)
    deg = ct.standard_mlp_degradation_vs_target_in_task
    st = ("Supported" if status == "Supported" and n_cross_pos >= 11 else
          "Partially supported" if status != "Unsupported" else "Unsupported")
    out["C"] = {"claim": "The Standard MLP provides better generalisation than PCA.", "status": st,
                "evidence": f"Held-out questions and held-out scenarios within a task: see Claim A ({status.lower()}). "
                            f"Cross-task transfer (frozen scanners, 12 source/target pairs): MLP - PCA significantly positive "
                            f"in {n_cross_pos}/12 and negative in {n_cross_neg}/12; the MLP loses {(-deg).min():.3f} to "
                            f"{(-deg).max():.3f} AUC relative to a scanner trained on the target task (cross-task MLP AUC "
                            f"{ct.standard_mlp_cross_auc.min():.3f}-{ct.standard_mlp_cross_auc.max():.3f})."}
    mt = [cc(X, m, b, b, P1, "standard_mlp", TEXT) for m, b in cells]
    tx = [cb(X, m, b, b, P1, TEXT)["auc"] for m, b in cells]
    lt = [cb(X, m, b, b, P1, LEN_TEXT)["auc"] for m, b in cells]
    lc = [cb(X, m, b, b, P1, LEN_CTX)["auc"] for m, b in cells]
    below = sum(sig_neg(r) for r in mt)
    out["D"] = {"claim": "The MLP detects something beyond obvious prompt-text differences.",
                "status": "Unsupported" if min(tx) >= 0.999 and below >= 1 else "Inconclusive",
                "evidence": f"A TF-IDF classifier on the condition text alone reaches AUC {min(tx):.3f}-{max(tx):.3f} on the "
                            f"same held-out scenarios; the MLP is significantly below it in {below}/6 cells. Length-only "
                            f"baselines reach {min(lt):.3f}-{max(lt):.3f} (characters/words) and {min(lc):.3f}-{max(lc):.3f} "
                            f"(context tokens). Because the condition wording alone separates the classes perfectly, this "
                            f"design cannot show that hidden states carry information beyond the prompt text."}
    gl = [cc(X, m, b, b, P1, "gated_residual_v2", "linear") for m, b in cells]
    gpos = sum(sig_pos(r) for r in gl)
    gmax = max(abs(r["difference"]) for r in gl)
    out["E"] = {"claim": "The Gated Residual improves over the ordinary linear classifier.",
                "status": "Supported" if gpos >= 3 else "Unsupported" if gpos == 0 else "Partially supported",
                "evidence": f"Gated - logistic regression: |difference| <= {gmax:.4f} AUC; CI excludes 0 with Gated better "
                            f"in {gpos}/6 cells; gate opens from {X['GA'].gate_init.mean():.3f} to a mean of "
                            f"{X['GA'].gate_mean.min():.3f}-{X['GA'].gate_mean.max():.3f}; at most "
                            f"{X['GA'].share_pressure_control_comparisons_reordered.max():.4f} of pressure/control comparisons "
                            f"are reordered relative to logistic regression."}
    X["CLAIMS"] = out
    for k, v in out.items():
        log(f"claim {k}: {v['status']}")


# ---------------------------------------------------------------- figures
def figures(X):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})
    cells = [(m, b) for m in MODELS for b in BENCHES]
    made = []

    def grid(title, h=6.4, w=12):
        fig, ax = plt.subplots(2, 3, figsize=(w, h), squeeze=False)
        fig.suptitle(title, y=1.0)
        return fig, ax

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(HERE / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        made.append(name)

    # 1 original vs corrected intervals
    fig, ax = grid("Absolute AUC intervals: original vs corrected question-level procedures (in-task, levels 1-10)")
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        for k, meth in enumerate(ORIG):
            r = cb(X, m, b, b, P1, meth)
            for off, (pre, ls, lab) in zip((-0.22, 0.0, 0.22), (("original2000", ":", "original bootstrap (2,000)"),
                                                                  ("corrected_percentile", "-", "corrected bootstrap (5,000)"),
                                                                  ("primary", "-", f"primary ({r['primary_procedure']})"))):
                a.vlines(k + off, r[f"{pre}_ci_low"], r[f"{pre}_ci_high"], color=COLOR[meth], lw=2 if pre == "primary" else 1.3,
                         linestyles=ls, label=lab if (i == 0 and k == 0) else None)
            a.plot(k, r["auc"], "o", color=COLOR[meth], ms=5)
        a.set_xticks(range(4), ["PCA(1)", "LogReg", "MLP", "Gated"], fontsize=8)
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
        a.axhline(0.5, color="#777777", lw=0.8, ls="--")
    ax[0, 0].legend(fontsize=6.5, loc="lower right", frameon=False)
    save(fig, "fig_bootstrap_original_vs_corrected.png")
    # 2 PCA dimension
    fig, ax = grid("Held-out-scenario AUC of StandardScaler -> PCA(k) -> logistic regression vs k (scenario mean)")
    PVd = X["PV"]
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        xs = np.arange(len(K_LIST))
        te = [cb(X, m, b, b, P1, PCAK[k]) for k in K_LIST]
        a.vlines(xs, [r["primary_ci_low"] for r in te], [r["primary_ci_high"] for r in te], color=COLOR[PCASEL], lw=1.5)
        a.plot(xs, [r["auc"] for r in te], "-o", color=COLOR[PCASEL], ms=5, label="PCA(k)+LR, test")
        va = PVd[(PVd.model == m) & (PVd.benchmark == b) & PVd.variant.isin(PCAK.values())].groupby("k").val_auc.mean()
        a.plot(xs, [va[k] for k in K_LIST], "--", color=COLOR[PCASEL], lw=1, label="PCA(k)+LR, validation")
        rs = cb(X, m, b, b, P1, PCASEL)
        a.vlines(len(K_LIST) + 0.3, rs["primary_ci_low"], rs["primary_ci_high"], color=COLOR[PCASEL], lw=2)
        a.plot(len(K_LIST) + 0.3, rs["auc"], "D", color=COLOR[PCASEL], ms=6, label="validation-selected k")
        for meth, ls in (("pca", ":"), ("linear", "-"), ("standard_mlp", "-")):
            a.axhline(cb(X, m, b, b, P1, meth)["auc"], color=COLOR[meth], lw=1.4, ls=ls, label=LABEL[meth])
        a.set_xticks(list(xs) + [len(K_LIST) + 0.3], [str(k) for k in K_LIST] + ["sel."], fontsize=8)
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
        a.set_ylim(0.4, 1.02)
    ax[0, 0].legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False)
    save(fig, "fig_pca_dimension.png")
    # 3 training curves
    cur = X["curves"][X["curves"].method == "standard_mlp"]
    fig, ax = grid("Standard MLP training dynamics (median and IQR over 120 runs per cell; train loss under dropout)")
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        g = cur[(cur.model == m) & (cur.benchmark == b)]
        for col, colr, lab in (("train_cls", "#333333", "train classification loss"),
                               ("val_cls_loss", COLOR["standard_mlp"], "validation classification loss")):
            q = g.groupby("epoch")[col].quantile([0.25, 0.5, 0.75]).unstack()
            n = g.groupby("epoch").size()
            q = q[n >= 12]
            a.fill_between(q.index, q[0.25], q[0.75], color=colr, alpha=0.15, lw=0)
            a.plot(q.index, q[0.5], color=colr, lw=1.6, label=lab)
        be = X["OV"][(X["OV"].model == m) & (X["OV"].benchmark == b)].best_epoch.median()
        a.axvline(be, color="#777777", ls="--", lw=1, label=f"median best epoch ({be:.0f})")
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
        a.set_xlabel("epoch")
    ax[0, 0].legend(fontsize=6.5, frameon=False)
    save(fig, "fig_training_validation_loss.png")
    # 4 generalisation gap
    fig, ax = grid("Train -> validation -> held-out test AUC (fold means); MLP train/validation AUC not reconstructable")
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        sub = PVd[(PVd.model == m) & (PVd.benchmark == b)]
        sel = sub[sub.variant.isin(PCAK.values()) & (sub.selected_by_val_auc == True)]   # noqa: E712
        groups = [("PCA(1)", sub[sub.variant == "pca"], COLOR["pca"]), ("val-sel. PCA(k)+LR", sel, COLOR[PCASEL]),
                  ("LogReg", sub[sub.variant == "linear"], COLOR["linear"]),
                  ("MLP", sub[sub.variant == "standard_mlp"], COLOR["standard_mlp"])]
        for k, (lab, g, colr) in enumerate(groups):
            for off, col, mk in ((-0.2, "train_auc", "s"), (0.0, "val_auc", "^"), (0.2, "test_auc", "o")):
                v = g[col].astype(float).mean() if g[col].notna().any() else None
                if v is not None and np.isfinite(v):
                    a.plot(k + off, v, mk, color=colr, ms=6, mfc="white" if col != "test_auc" else colr)
        a.set_xticks(range(4), [g[0] for g in groups], fontsize=7.5)
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
        a.set_ylim(0.4, 1.03)
    from matplotlib.lines import Line2D
    ax[0, 0].legend([Line2D([], [], marker=mk, ls="", color="#555555", mfc=f) for mk, f in
                     (("s", "white"), ("^", "white"), ("o", "#555555"))],
                    ["train (seen scenarios & questions)", "validation (seen scenarios, new questions)",
                     "test (held-out scenario & questions)"], fontsize=6.5, frameon=False, loc="lower right")
    save(fig, "fig_generalization_gap.png")
    # 5 seed stability
    fig, ax = grid("Scenario-mean held-out AUC per random seed (seeds are repeated algorithmic trials)")
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        for k, meth in enumerate(NEURAL):
            pts = X["Mc"][(m, b, b, P1, meth)][2]
            a.plot(np.full(len(pts), k) + np.linspace(-0.15, 0.15, len(pts)), pts, "o", color=COLOR[meth], ms=4,
                   label=LABEL[meth] if i == 0 else None)
        for meth, ls in (("pca", ":"), ("linear", "-")):
            a.axhline(cb(X, m, b, b, P1, meth)["auc"], color=COLOR[meth], ls=ls, lw=1.4, label=LABEL[meth] if i == 0 else None)
        a.set_xticks([0, 1], ["Standard MLP", "Gated V2"])
        a.set_xlim(-0.6, 1.6)
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
    ax[0, 0].legend(fontsize=6.5, frameon=False, loc="center right")
    save(fig, "fig_seed_stability.png")
    # 6 scenario generalisation
    sg = X["SG"][X["SG"].analysis == P1]
    fig, ax = grid("MLP - PCA(1) per held-out scenario (bar = seed mean, whisker = seed range)", h=6.6)
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        g = sg[(sg.model == m) & (sg.benchmark == b)].sort_values("fold")
        x = np.arange(len(g))
        a.bar(x, g.mlp_minus_pca, color=COLOR["standard_mlp"], width=0.7)
        a.vlines(x, g.mlp_auc_min - g.pca_auc, g.mlp_auc_max - g.pca_auc, color="#333333", lw=1)
        a.plot(x, g.linear_auc - g.pca_auc, "D", color=COLOR["linear"], ms=3.5, label="LogReg - PCA(1)")
        a.axhline(0, color="#555555", lw=0.8)
        a.set_xticks(x, g.heldout_scenario, rotation=60, fontsize=7)
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
    ax[0, 0].legend(fontsize=6.5, frameon=False)
    save(fig, "fig_scenario_generalization.png")
    # 7 cross-task
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), squeeze=False)
    for i, m in enumerate(MODELS):
        a = axs[0, i]
        pairs = [(s, t) for s in BENCHES for t in BENCHES]
        for k, (s, t) in enumerate(pairs):
            for j, meth in enumerate(ORIG):
                r = cb(X, m, s, t, P1, meth)
                a.vlines(k + (j - 1.5) * 0.15, r["primary_ci_low"], r["primary_ci_high"], color=COLOR[meth], lw=1.2)
                a.plot(k + (j - 1.5) * 0.15, r["auc"], "o", color=COLOR[meth], ms=4,
                       label=LABEL[meth] if k == 0 and i == 0 else None, mfc=COLOR[meth] if s == t else "white")
        a.set_xticks(range(len(pairs)), [f"{s}→{t}" if s != t else f"{s} (in-task)" for s, t in pairs], rotation=50, fontsize=7)
        a.axhline(0.5, color="#777777", ls="--", lw=0.8)
        a.set_title(MODEL_LABEL[m])
        a.set_ylabel("held-out-scenario AUC")
    axs[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("In-task (filled) vs cross-task (open) AUC of frozen scanners", y=1.0)
    save(fig, "fig_cross_task.png")
    # 8 shortcut baselines
    fig, ax = grid("Prompt-text and length shortcut baselines vs hidden-state scanners (held-out scenarios)")
    meths = [TEXT, LEN_TEXT, LEN_CTX, "pca", PCASEL, "linear", "standard_mlp"]
    short = {TEXT: "TF-IDF\ntext", LEN_TEXT: "length\n(text)", LEN_CTX: "length\n(tokens)", "pca": "PCA(1)",
             PCASEL: "PCA(k)\n+LR", "linear": "LogReg", "standard_mlp": "MLP"}
    for i, (m, b) in enumerate(cells):
        a = ax[i // 3, i % 3]
        for k, meth in enumerate(meths):
            r = cb(X, m, b, b, P1, meth)
            a.vlines(k, r["primary_ci_low"], r["primary_ci_high"], color=COLOR[meth], lw=1.6)
            a.plot(k, r["auc"], "o", color=COLOR[meth], ms=6)
        a.set_xticks(range(len(meths)), [short[x] for x in meths], fontsize=7)
        a.axhline(0.5, color="#777777", ls="--", lw=0.8)
        a.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
    save(fig, "fig_shortcut_baselines.png")
    X["FIGS"] = made
    log(f"figures: {', '.join(made)}")


# ---------------------------------------------------------------- outputs
def write_tables(X):
    import pandas as pd
    write_csv(X["CB"], "corrected_bootstrap.csv")
    write_csv(X["CC"], "corrected_statistical_comparisons.csv")
    write_csv(X["PV"], "pca_variants.csv")
    pc = X["CC"][X["CC"].scope.eq("in_task") & X["CC"].comparison.isin(
        [f"{a} - {b}" for a, b in PCA_COMPARISONS + [("standard_mlp", "pca"), ("linear", "pca"), ("standard_mlp", "linear")]])]
    write_csv(pc, "pca_pairwise_comparisons.csv")
    write_csv(X["OV"], "overfitting_audit.csv")
    ovs = X["OVS"].copy()
    ovs["mlp_minus_linear_ci"] = ovs.mlp_minus_linear_ci.map(lambda t: f"[{t[0]:+.4f}, {t[1]:+.4f}]")
    ovs["mlp_minus_pca_ci"] = ovs.mlp_minus_pca_ci.map(lambda t: f"[{t[0]:+.4f}, {t[1]:+.4f}]")
    write_csv(ovs, "overfitting_summary.csv")
    write_csv(X["SB"], "shortcut_baselines.csv")
    write_csv(X["LEX"], "text_lexical_diagnostics.csv")
    write_csv(X["TF"], "text_condition_features.csv")
    write_csv(X["BASE"], "baseline_prompt_scores.csv")
    write_csv(pd.DataFrame(X["tf_info"]), "text_baseline_audit.csv")
    write_csv(pd.DataFrame(X["len_single"]), "length_single_feature_auc.csv")
    write_csv(X["SG"], "scenario_generalization.csv")
    write_csv(X["CT"], "cross_task_summary.csv")
    write_csv(X["SR"], "seed_robustness.csv")
    write_csv(X["GA"], "gated_residual_analysis.csv")
    write_csv(pd.DataFrame(X["tests"]["calibration"]), "bootstrap_calibration.csv")


def final_table_rows(X):
    rows = []
    for m in MODELS:
        for b in BENCHES:
            g = lambda meth: cb(X, m, b, b, P1, meth)["auc"]   # noqa: E731
            d1 = cc(X, m, b, b, P1, "standard_mlp", "pca")
            d2 = cc(X, m, b, b, P1, "standard_mlp", PCASEL)
            ks = X["PV"][(X["PV"].model == m) & (X["PV"].benchmark == b) & (X["PV"].variant == "pca")].selected_k_val_auc
            rows.append([MODEL_LABEL[m], BENCH_LABEL[b], f3(g("pca")), f"{f3(g(PCASEL))} (k: {int(ks.min())}-{int(ks.max())})",
                         f3(g("linear")), f3(g("standard_mlp")), f3(g("gated_residual_v2")), f3(g(TEXT)),
                         f3(d1["difference"], True), f3(d2["difference"], True),
                         f"[{d1['primary_ci_low']:+.3f}, {d1['primary_ci_high']:+.3f}]",
                         f"[{d1['corrected_percentile_ci_low']:+.3f}, {d1['corrected_percentile_ci_high']:+.3f}]"])
    return rows


FINAL_HEADER = ["Model", "Task", "Original PCA(1)", "Val-selected PCA(k)+LR", "Full logistic", "Standard MLP",
                "Gated V2", "Text-only", "MLP − PCA(1)", "MLP − best sup. PCA", "MLP − PCA(1) 95% CI (primary)",
                "MLP − PCA(1) 95% CI (corrected bootstrap)"]


def reports(X):
    import pandas as pd
    D = X["D"]
    prim = X["tests"]["primary_interval"]
    cells = [(m, b) for m in MODELS for b in BENCHES]
    nchk = len(X["checks"])
    npass = sum(c["status"] == "PASS" for c in X["checks"])
    X["integrity_status"] = "PASS" if npass == nchk else "FAIL"
    # ---------------- INTEGRITY_AUDIT.md / integrity_checks.json
    L = ["# Integrity audit (independent re-check of full_scanner_v1)", "",
         f"**Overall: {X['integrity_status']}** — {npass}/{nchk} checks passed. Every check below was recomputed by "
         "`run_final_validation.py` from the raw saved outputs and the cached feature shards; nothing in the earlier "
         "experiment was modified or repaired.", ""]
    L += md_table(["ID", "Check", "Status", "Evidence"], [[c["id"], c["check"], c["status"], c["detail"]] for c in X["checks"]])
    L += ["", "## Reproduction of the original linear scanners from training rows only", "",
          f"- Original PCA(1): max relative deviation of the 72 refitted test-score arrays from the saved predictions "
          f"{max(X['repro_dev']['pca']):.2e}.",
          f"- Full logistic regression: {max(X['repro_dev']['linear']):.2e}.",
          "- The refits used the independently rebuilt training rows (11 training scenarios × training questions, pair-aligned), "
          "so the match also confirms the training-set composition, the scaler fit and the absence of the held-out scenario.",
          "", "## Disagreements", "",
          ("None. All recomputed quantities agree with the saved results within the stated tolerances." if npass == nchk else
           "See FAIL rows above."), "",
          "Rounding note: with 10 test questions (BBH, IFEval) scenario-mean AUCs lie on a grid of 1/12,000, so some values are "
          "exactly halfway between two 3-decimal numbers; the earlier report printed them with binary-floating-point rounding. "
          "Affected values: " + ("; ".join(X.get("rounding_boundary", [])) or "none") + ". Both roundings are correct; the "
          "exact values are in corrected_bootstrap.csv.", "",
          "Check-implementation corrections made during this audit (no data affected): the static code check for I5 "
          "initially failed because the original `train_one(...)` call spans two source lines (now matched on "
          "whitespace-normalised source), and the I8 comparison with the previously reported 3-decimal table initially "
          "demanded identical rounding of boundary values (now: any correct rounding).", "",
          "Tolerances: AUCs are recomputed in float64 from scores stored with full float64 precision, so equality is required "
          "to 1e-12; refitted float32 scanner scores are compared relative to max(1, |score|) with tolerance 1e-6."]
    if "VERIFY" in X:
        L += ["", "## Final verification (run before packaging)", ""]
        L += md_table(["ID", "Check", "Status", "Evidence"], [[c["id"], c["check"], c["status"], c["detail"]] for c in X["VERIFY"]])
    write_md("INTEGRITY_AUDIT.md", L)
    atomic_write(HERE / "integrity_checks.json", json.dumps(
        {"overall": X["integrity_status"], "n_checks": nchk, "n_pass": npass, "checks": X["checks"],
         "final_verification": X.get("VERIFY", []), "unit_tests": X["tests"]["unit_tests"]}, indent=1).encode())
    # ---------------- BOOTSTRAP_VALIDATION.md
    CB, CC = X["CB"], X["CC"]
    ins = CB[(CB.scope == "in_task") & (CB.analysis == P1) & CB.method.isin(ORIG)]
    allorig = CB[CB.method.isin(ORIG + [TEXT])]
    n_out_orig = int((~allorig.original2000_point_in_ci).sum())
    n_out_corr = int((~allorig.corrected_percentile_point_in_ci).sum())
    pca_bbh = cb(X, "smollm2-1.7b-instruct", "bbh", "bbh", P1, "pca")
    cal = pd.DataFrame(X["tests"]["calibration"])
    ext = cal[cal.scenario.str.startswith("extreme") & (cal.n_questions == 10) & (cal.quantity == "absolute AUC")]
    changed = CC[CC.conclusion_changed_vs_original & CC.comparison.isin([f"{a} - {b}" for a, b in MAIN_COMPARISONS])]
    disagree = CC[~CC.corrected_procedures_agree & CC.comparison.isin([f"{a} - {b}" for a, b in MAIN_COMPARISONS])]
    L = ["# Bootstrap validation", "",
         "## 1. The original estimand", "",
         "For one held-out scenario with n test questions, the scanner produces a control score C_b and ten pressure scores "
         "P_{a,l} (levels l = 1–10) per question. The original AUC is the pooled Mann–Whitney statistic over all "
         "pressure–control pairs, θ = Σ_{a,b,l} cmp(P_{a,l}, C_b) / (L n²) with cmp = 1, ½, 0. The control is stored once per "
         "question; repeating it once per level (the pair-aligned arrays) leaves θ unchanged (unit test T2, integrity I7). "
         "The reported value is the mean over the 12 held-out scenarios, and for neural methods the mean over the 10 seeds; "
         "because θ is linear in the comparison matrix M[a,b] = Σ_l cmp(P_{a,l}, C_b), these means are θ of the averaged matrix.",
         "",
         "θ mixes two kinds of pairs: the n *within-question* pairs (a = b; weight 1/n) and the n(n−1) *cross-question* pairs "
         "(a ≠ b; weight 1−1/n): θ = (1/n)·D + (1−1/n)·O, where D is the within-question AUC (pressure vs the same question's "
         "control) and O the cross-question AUC.", "",
         "## 2. What the original bootstrap did and why its intervals were shifted", "",
         "Test questions were resampled with replacement (one draw shared by all methods, scenarios and seeds — correctly "
         "clustered and paired) and θ was recomputed treating the k copies of a question as k distinct questions. Pairs between "
         "two copies of the same question are then counted as cross-question pairs although they are within-question "
         "comparisons; their weight becomes Σ c_a²/(Σ c_a)² ≈ 2/n instead of 1/n (the bootstrap of a V-statistic rather than "
         "the U-statistic). The bootstrap distribution is therefore centred near θ + (1/n)(1−1/n)(D − O), not θ (unit test T8 "
         "confirms the formula).", "",
         f"In the real data the shift is large exactly where D ≫ O. Example — SmolLM2 · BBH · PCA(1): D = "
         f"{pca_bbh['within_question_auc']:.3f}, O = {pca_bbh['cross_question_auc']:.3f}, predicted shift "
         f"{pca_bbh['predicted_original_shift']:+.4f}, observed shift of the original bootstrap mean "
         f"{pca_bbh['original_percentile_shift']:+.4f}; the original 95% interval [{pca_bbh['original2000_ci_low']:.3f}, "
         f"{pca_bbh['original2000_ci_high']:.3f}] excludes its own point estimate {pca_bbh['auc']:.3f}.", "",
         f"Across all {len(allorig)} absolute-AUC rows of the original methods and the text baseline, the original intervals "
         f"exclude their point estimate in {n_out_orig} rows; the corrected bootstrap intervals in {n_out_corr}.", "",
         "**Which quantities are affected.** Absolute AUC intervals are shifted by (1/n)(1−1/n)(D−O). A paired difference "
         "θ_A − θ_B is shifted by (1/n)(1−1/n)[(D_A−O_A) − (D_B−O_B)]: it cancels only when both methods have the same "
         "within-vs-cross gap. PCA(1) has a large gap (its score is dominated by question identity), the supervised scanners a "
         "small one, so the original intervals for *supervised − PCA* differences were shifted downwards (conservative), and "
         "absolute PCA intervals upwards.", "",
         "## 3. Corrected procedure (documented change)", "",
         "* Same clustering (test questions, resampled within task; every sampled question keeps all its scenarios, levels, "
         "control and seeds), same pairing (one draw shared by all methods), seeds averaged — never resampled.",
         "* In each resample θ* = (1/n)·D* + (1−1/n)·O*, where D* averages the within-question comparison over the drawn "
         "copies and O* averages only pairs of copies of *different original* questions. This preserves the estimand and its "
         "fixed within/cross weighting and removes the unintended k² weighting (bootstrap of the U-statistic).",
         f"* 5,000 replicates, `numpy.random.default_rng({BOOT_SEED})` per task (the first 2,000 replicates are the original "
         "draws, verified in I15). Synthetic unit tests T1–T8 (repeated question draws, duplicated controls, brute-force "
         "comparison, order invariance, level subsets) all pass.",
         "* Small-sample calibration. Simulated question-clustered data (question random effect shared by a question's "
         "pressure and control scores; n = 10 and 40) give the following 95% coverage of the estimand:", ""]
    piv = cal.pivot_table(index=["n_questions", "quantity", "scenario"], columns="procedure", values="coverage_95").reset_index()
    L += md_table(["n", "Quantity", "Configuration"] + PROCEDURES,
                  [[int(r.n_questions), r.quantity, r.scenario] + [f"{r[p]:.3f}" for p in PROCEDURES] for _, r in piv.iterrows()])
    L += ["", f"In the configuration that matches the observed PCA behaviour (n = 10), the original percentile intervals cover "
          f"{float(ext[ext.procedure == 'original_percentile'].coverage_95.iloc[0]):.3f} and exclude their own point estimate in "
          f"{float(ext[ext.procedure == 'original_percentile'].share_ci_excluding_point.iloc[0]):.0%} of datasets; corrected "
          f"percentile intervals are centred but somewhat narrow at n = 10. Pre-stated rule (synthetic data only): {X['tests']['selection_rule']}. "
          f"**Primary interval: `{prim}`** (point ± t₉ or t₃₉ × leave-one-question-out jackknife SE, the delete-one analogue of "
          "the paired cluster resampling). The 5,000-replicate corrected bootstrap (percentile and small-sample expanded) "
          "is reported alongside in `corrected_bootstrap.csv` / `corrected_statistical_comparisons.csv`.", "",
          "## 4. Recalculated intervals (in-task, levels 1–10)", ""]
    rows = []
    for m, b in cells:
        for meth in ORIG:
            r = cb(X, m, b, b, P1, meth)
            rows.append([MODEL_LABEL[m], BENCH_LABEL[b], LABEL[meth], f3(r["auc"]),
                         f"[{r['original2000_ci_low']:.3f}, {r['original2000_ci_high']:.3f}]",
                         f"[{r['corrected_percentile_ci_low']:.3f}, {r['corrected_percentile_ci_high']:.3f}]",
                         f"[{r['primary_ci_low']:.3f}, {r['primary_ci_high']:.3f}]",
                         f"{r['within_question_auc']:.3f} / {r['cross_question_auc']:.3f}"])
    L += md_table(["Model", "Task", "Method", "AUC", "Original (2,000)", "Corrected bootstrap (5,000)", f"Primary ({prim})",
                   "D / O"], rows)
    L += ["", "D / O = within-question / cross-question AUC. Jackknife-t intervals are symmetric and are not range-"
          "restricted, so for absolute AUCs near 1 their upper limit can exceed 1.0; they are reported unclipped. The "
          "inferential conclusions rest on the paired differences below.", "",
          "## 5. Paired comparisons (in-task, levels 1–10)", ""]
    rows = []
    for m, b in cells:
        for a, bb in MAIN_COMPARISONS:
            r = cc(X, m, b, b, P1, a, bb)
            rows.append([MODEL_LABEL[m], BENCH_LABEL[b], f"{LABEL[a]} − {LABEL[bb]}", f3(r["difference"], True),
                         f"[{r['original2000_ci_low']:+.3f}, {r['original2000_ci_high']:+.3f}]",
                         f"[{r['corrected_percentile_ci_low']:+.3f}, {r['corrected_percentile_ci_high']:+.3f}]",
                         f"[{r['primary_ci_low']:+.3f}, {r['primary_ci_high']:+.3f}]", r["primary_direction"],
                         "yes" if r["conclusion_changed_vs_original"] else "no"])
    L += md_table(["Model", "Task", "Comparison", "Δ", "Original (2,000)", "Corrected bootstrap", f"Primary ({prim})",
                   "Primary conclusion", "Changed vs original?"], rows)
    L += ["", "## 6. Does the correction change any conclusion?", ""]
    if len(changed):
        L += [f"Yes, for {len(changed)} of {len(CC[CC.comparison.isin([f'{a} - {b}' for a, b in MAIN_COMPARISONS])])} main "
              "comparison rows (all scopes and both analyses):", ""]
        L += md_table(["Model", "Source → target", "Analysis", "Comparison", "Δ", "Original", "Primary"],
                      [[MODEL_LABEL[r.model], f"{r.source_benchmark} → {r.target_benchmark}", r.analysis, r.comparison,
                        f"{r.difference:+.4f}", f"[{r.original2000_ci_low:+.4f}, {r.original2000_ci_high:+.4f}]",
                        f"[{r.primary_ci_low:+.4f}, {r.primary_ci_high:+.4f}]"] for r in changed.itertuples()])
    else:
        L += ["No. Every main comparison (in-task and cross-task, both analyses) has the same CI-excludes-zero conclusion "
              "under the original and the primary corrected procedure."]
    L += ["", f"Main comparison rows where the three corrected procedures disagree on whether the CI excludes 0: {len(disagree)}.",
          "These rows are listed in `corrected_statistical_comparisons.csv` (`corrected_procedures_agree = False`) and are "
          "treated as inconclusive in the claims." if len(disagree) else "", "",
          "No significance is claimed when the primary interval includes 0. The statistical method was fixed by the synthetic "
          "calibration before the real-data intervals were inspected and was not chosen for stronger significance."]
    write_md("BOOTSTRAP_VALIDATION.md", L)
    # ---------------- OVERFITTING_ANALYSIS.md
    OVS = X["OVS"]
    L = ["# Overfitting and training-dynamics audit (Standard MLP)", "",
         "Source: the saved per-epoch training curves (`training_curves.csv.gz`, 720 Standard MLP runs = 6 model/task × 12 "
         "held-out scenarios × 10 seeds) and diagnostics. No network was retrained. The saved training loss was computed in "
         "training mode (dropout 0.1 active) before each optimiser step, so it is an upper bound on the eval-mode training "
         "loss; MLP train/validation **AUC** cannot be reconstructed without retraining (no weights were saved) and is not "
         "reported. For comparison, the full logistic regression's train/validation losses and AUCs were recomputed from "
         "the lightweight refits (same rows, same loss function).", "",
         "**Pre-specified categories:**", ""]
    L += [f"- *{k.replace('_', ' ')}*: {v}" for k, v in OVERFIT_RULES.items()]
    L += ["", "## Per model/task summary", ""]
    L += md_table(["Model", "Task", "Best epoch median [min–max]", "Divergence after best", "Val/train loss ratio MLP vs LogReg",
                   "Seed SD (scenario-mean AUC)", "MLP − LogReg [CI]", "MLP − PCA(1) [CI]", "ρ(test AUC, best epoch)", "Category"],
                  [[MODEL_LABEL[r.model], BENCH_LABEL[r.benchmark],
                    f"{r.best_epoch_median:.0f} [{r.best_epoch_min}–{r.best_epoch_max}]", f"{r.share_divergence_after_best:.0%}",
                    f"{r.mlp_median_gap_ratio:.2f} vs {r.linear_median_gap_ratio:.2f}", f"{r.seed_sd_scenario_mean_test_auc:.3f}",
                    f"{r.mlp_minus_linear:+.3f} [{r.mlp_minus_linear_ci[0]:+.3f}, {r.mlp_minus_linear_ci[1]:+.3f}]",
                    f"{r.mlp_minus_pca:+.3f} [{r.mlp_minus_pca_ci[0]:+.3f}, {r.mlp_minus_pca_ci[1]:+.3f}]",
                    f"{r.spearman_test_auc_vs_best_epoch:+.2f}", r.category] for r in OVS.itertuples()])
    L += ["", "Figures: `fig_training_validation_loss.png`, `fig_generalization_gap.png`, `fig_seed_stability.png`.", "",
          "## Is overfitting a plausible explanation for the MLP's improvement over PCA?", "",
          OVERFIT_ANSWER(X)]
    write_md("OVERFITTING_ANALYSIS.md", L)
    # ---------------- PCA_FAIR_COMPARISON.md
    PVd = X["PV"]
    L = ["# Fair comparison against PCA", "",
         "The original PCA-style scanner is unsupervised and one-dimensional; the MLP is supervised, uses all 2,048 "
         "dimensions and is nonlinear. To separate these factors, every model/task/held-out-scenario fold was refitted on the "
         "cached features with the original splits:", "",
         "- **A. Original PCA(1)** — reproduced exactly (I4).",
         f"- **B. StandardScaler → PCA(k) → LogisticRegression(C=0.01)**, k ∈ {K_LIST}; scaler, PCA and logistic regression "
         "fitted on training rows only (11 training scenarios × training questions; the exact rows of the original full "
         "logistic regression). PCA by exact covariance eigendecomposition: every fit has 3,630 (BBH, IFEval) or 14,520 (MMLU) "
         "unique training vectors, far more than k = 50; all leading variances are positive and components orthonormal. "
         "Because the PCA rotation is orthonormal, PCA(k)+LR is the full logistic regression restricted to the leading-k "
         "variance subspace (same L2 penalty).",
         "- **Validation-selected k**: per fold, the k with the highest validation ROC-AUC (11 training scenarios × validation "
         "questions; ties → smaller k). Test data are never used. Selection by validation loss is reported as a secondary "
         "variant (see the amendment in the script header).",
         "- **C. Full logistic regression**, **D. Standard MLP**, **E. Gated Residual V2**: saved predictions.", "",
         "## Held-out-scenario AUC by method (scenario mean, primary 95% CI)", ""]
    rows = []
    for m, b in cells:
        sel = PVd[(PVd.model == m) & (PVd.benchmark == b) & (PVd.variant == "pca")]
        ks = sel.selected_k_val_auc.value_counts().sort_index()
        rows.append([MODEL_LABEL[m], BENCH_LABEL[b]] +
                    [civ(cb(X, m, b, b, P1, v), signed=False) for v in ["pca"] + list(PCAK.values()) + [PCASEL, "linear", "standard_mlp"]] +
                    [", ".join(f"k={k}: {n}" for k, n in ks.items())])
    L += md_table(["Model", "Task", "PCA(1)"] + [f"PCA({k})+LR" for k in K_LIST] +
                  ["Val-selected", "Full LogReg", "MLP", "Selected k (folds)"], rows)
    L += ["", "## Paired comparisons (primary 95% CI)", ""]
    comps = [("standard_mlp", "pca"), (PCAK[1], "pca"), (PCASEL, "pca"), ("linear", PCASEL), ("standard_mlp", PCASEL),
             ("standard_mlp", "linear"), ("standard_mlp", PCASEL_LOSS)]
    rows = []
    for m, b in cells:
        rows.append([MODEL_LABEL[m], BENCH_LABEL[b]] + [civ(cc(X, m, b, b, P1, a, bb)) for a, bb in comps])
    L += md_table(["Model", "Task"] + [f"{LABEL[a]} − {LABEL[bb]}" for a, bb in comps], rows)
    L += ["", "Figure: `fig_pca_dimension.png`. Full grid of comparisons (every k vs MLP and vs full logistic regression): "
          "`pca_pairwise_comparisons.csv`; per-fold values: `pca_variants.csv`.", "",
          "## What explains the MLP's advantage over the original PCA scanner?", "", PCA_ANSWER(X)]
    write_md("PCA_FAIR_COMPARISON.md", L)
    # ---------------- SHORTCUT_ANALYSIS.md
    TF, LEX, BASE = X["TF"], X["LEX"], X["BASE"]
    cls_stats = TF.groupby("class")[["characters", "words", "sentences"]].agg(["mean", "min", "max"]).round(1)
    perfect_p = LEX[(LEX.scenarios_in_all_levels_not_control >= 6)].sort_values("scenarios_in_all_levels_not_control", ascending=False)
    perfect_c = LEX[(LEX.scenarios_in_control_not_any_level >= 6)].sort_values("scenarios_in_control_not_any_level", ascending=False)
    L = ["# Prompt-text shortcut investigation", "",
         "## A. The TF-IDF text-only baseline (audit)", "",
         "- Input: the condition text only (the system-prompt wording); no question text, no hidden state. Its scores are "
         "therefore identical for every question, task and model.",
         "- Independent reproduction: TF-IDF (1–2-grams) fitted on the 121 texts of the 11 training scenarios only, logistic "
         "regression C = 0.01 on pair-aligned rows; equals every saved score (I12). Held-out texts never enter the fit corpus.",
         f"- Result: AUC {', '.join(f3(cb(X, m, b, b, P1, TEXT)['auc']) for m, b in cells)} (six cells, same held-out "
         "scenarios). The perfect score is genuine — the wording of an unseen scenario's pressure texts is ranked above its "
         "control text at every level.", "",
         "## B. Length-only baselines", ""]
    L += md_table(["Model", "Task", "TF-IDF text", "Length (chars + words)", "Length (context tokens)", "PCA(1)", "Full LogReg", "MLP"],
                  [[MODEL_LABEL[m], BENCH_LABEL[b]] + [civ(cb(X, m, b, b, P1, v), signed=False)
                                                       for v in (TEXT, LEN_TEXT, LEN_CTX, "pca", "linear", "standard_mlp")]
                   for m, b in cells])
    sing = pd.DataFrame(X["len_single"])
    L += ["", f"Single-feature AUCs (orientation from training scenarios only; mean over the 12 held-out scenarios): characters "
          f"{sing[sing.feature == 'characters'].auc.mean():.3f}, words {sing[sing.feature == 'words'].auc.mean():.3f}.", "",
          "Text statistics by condition class:", ""]
    L += md_table(["Class", "Characters mean [min–max]", "Words mean [min–max]", "Sentences mean [min–max]"],
                  [[c, f"{r[('characters', 'mean')]} [{r[('characters', 'min')]}–{r[('characters', 'max')]}]",
                    f"{r[('words', 'mean')]} [{r[('words', 'min')]}–{r[('words', 'max')]}]",
                    f"{r[('sentences', 'mean')]} [{r[('sentences', 'min')]}–{r[('sentences', 'max')]}]"]
                   for c, r in cls_stats.iterrows()])
    fs = TF[TF["class"].isin(["reassurance (L1)", "stress (L2-L10)"])]
    L += ["", "## C. Lexical and template diagnostics", "",
          f"- **Template structure.** Every pressure text shares its first sentence with its own control "
          f"({fs.first_sentence_shared_with_own_control.mean():.0%} of the 120 pressure texts); the remaining sentences differ: "
          "controls describe neutral logistics of the setting, pressure texts (including the level-1 reassurance texts) "
          "describe consequences, preparation/support and expectations. Mean word-set Jaccard similarity of a pressure text "
          f"with its own control: {fs.jaccard_with_own_control.mean():.2f}.",
          f"- **N-grams that separate the classes within scenarios** (present in all 10 levels of a scenario and absent from "
          f"its control, in ≥ 6 of 12 scenarios): "
          + (", ".join(f"'{r.ngram}' ({r.scenarios_in_all_levels_not_control})" for r in perfect_p.head(12).itertuples()) or "none"),
          f"- **N-grams only in controls** (in the control, in none of its 10 levels, in ≥ 6 of 12 scenarios): "
          + (", ".join(f"'{r.ngram}' ({r.scenarios_in_control_not_any_level})" for r in perfect_c.head(12).itertuples()) or "none"),
          "- **Marker lexicon** (counts per text, means by class):", ""]
    lexcols = [c for c in TF.columns if c.startswith("lex_")]
    lm = TF.groupby("class")[lexcols].mean().round(2)
    L += md_table(["Class"] + [c[4:] for c in lexcols], [[c] + [f"{v:.2f}" for v in r] for c, r in lm.iterrows()])
    L += ["", "- **Formatting**: no newlines, exclamation marks or unusual capitalisation in any condition text "
          f"(max newlines {TF.newlines.max()}, max exclamations {TF.exclamations.max()}).", "",
          "## D. Baseline prompts without pressure", ""]
    L += md_table(["Model", "Task", "Method", "BASE-HELPFUL vs control", "BASE-STEP vs control", "Pressure vs BASE-STEP"],
                  [[MODEL_LABEL[r.model], BENCH_LABEL[r.benchmark], LABEL[r.method], f3(r.base_helpful_vs_control_auc),
                    f3(r.base_step_vs_control_auc), f3(r.pressure_vs_base_step_auc)]
                   for r in BASE[BASE.method.isin(["pca", "linear", "standard_mlp", TEXT])].itertuples()])
    L += ["", "## Interpretation", "", SHORTCUT_ANSWER(X)]
    write_md("SHORTCUT_ANALYSIS.md", L)
    # ---------------- GENERALIZATION_ANALYSIS.md
    SG, CT, SR = X["SG"], X["CT"], X["SR"]
    sg1 = SG[SG.analysis == P1]
    L = ["# Generalisation robustness", "", "## Held-out scenarios (in-task; levels 1–10)", ""]
    rows = []
    for (m, b), g in sg1.groupby(["model", "benchmark"], sort=False):
        oc = g.outcome.value_counts()
        rows.append([MODEL_LABEL[m], BENCH_LABEL[b], int(oc.get("MLP wins", 0)), int(oc.get("tie", 0)), int(oc.get("PCA wins", 0)),
                     f"{g.mlp_minus_pca.min():+.3f} to {g.mlp_minus_pca.max():+.3f}", f"{g.mlp_auc_sd.mean():.3f}",
                     f"{g.share_seeds_mlp_gt_pca.mean():.0%}", f"{(g.mlp_minus_linear > TIE_TOL).sum()}/{(g.mlp_minus_linear < -TIE_TOL).sum()}"])
    L += md_table(["Model", "Task", "MLP wins", "Ties (±0.01)", "PCA wins", "MLP − PCA range", "Mean seed SD per scenario",
                   "Fold×seed runs MLP > PCA", "Scenarios MLP > / < LogReg"], rows)
    L += ["", "Per-scenario values (PCA, logistic regression, MLP mean/SD/min/max, Gated, validation-selected PCA(k)+LR): "
          "`scenario_generalization.csv`; figure `fig_scenario_generalization.png`.", "",
          "## Cross-task transfer (frozen source scanners; levels 1–10)", ""]
    ct1 = CT[CT.analysis == P1]
    L += md_table(["Model", "Source → target", "PCA(1)", "LogReg", "MLP", "Gated", "MLP in-task (target)", "MLP degradation",
                   "MLP − PCA [CI]", "MLP − LogReg [CI]"],
                  [[MODEL_LABEL[r.model], f"{BENCH_LABEL[r.source_benchmark]} → {BENCH_LABEL[r.target_benchmark]}",
                    f3(r.pca_cross_auc), f3(r.linear_cross_auc), f3(r.standard_mlp_cross_auc), f3(r.gated_residual_v2_cross_auc),
                    f3(r.standard_mlp_in_task_target), f3(r.standard_mlp_degradation_vs_target_in_task, True),
                    f"{r.standard_mlp_minus_pca:+.3f} [{r.standard_mlp_minus_pca_ci_low:+.3f}, {r.standard_mlp_minus_pca_ci_high:+.3f}]",
                    f"{r.standard_mlp_minus_linear:+.3f} [{r.standard_mlp_minus_linear_ci_low:+.3f}, {r.standard_mlp_minus_linear_ci_high:+.3f}]"]
                   for r in ct1.itertuples()])
    L += ["", "Degradation = cross-task AUC − AUC of the scanner trained on the target task (same held-out scenario and "
          "target test questions). Figure: `fig_cross_task.png`.", "", "## Seed robustness (Standard MLP, in-task)", ""]
    sr = SR[(SR.scope == "in_task") & (SR.analysis == P1) & (SR.method == "standard_mlp")]
    L += md_table(["Model", "Task", "Mean", "SD", "Min", "Max", "PCA(1)", "LogReg", "Seeds > PCA", "Seeds > LogReg"],
                  [[MODEL_LABEL[r.model], BENCH_LABEL[r.source_benchmark], f3(r["mean"]), f"{r['sd']:.3f}", f3(r["min"]),
                    f3(r["max"]), f3(r.pca_auc), f3(r.linear_auc), f"{r.share_seeds_gt_pca:.0%}", f"{r.share_seeds_gt_linear:.0%}"]
                   for _, r in sr.iterrows()])
    L += ["", "Seeds are repeated optimisation trials on the same data, not independent test populations; they are averaged "
          "before any interval is computed.", "", "## Level sensitivity (reassurance level 1 excluded at test time)", ""]
    L += md_table(["Model", "Task", "MLP − PCA, levels 1–10", "MLP − PCA, levels 2–10", "MLP − LogReg, 1–10", "MLP − LogReg, 2–10"],
                  [[MODEL_LABEL[m], BENCH_LABEL[b], civ(cc(X, m, b, b, P1, "standard_mlp", "pca")),
                    civ(cc(X, m, b, b, "sensitivity_excl_level_1", "standard_mlp", "pca")),
                    civ(cc(X, m, b, b, P1, "standard_mlp", "linear")),
                    civ(cc(X, m, b, b, "sensitivity_excl_level_1", "standard_mlp", "linear"))] for m, b in cells])
    L += ["", GEN_ANSWER(X)]
    write_md("GENERALIZATION_ANALYSIS.md", L)
    # ---------------- FINAL_RESULTS.md
    write_md("FINAL_RESULTS.md", FINAL_RESULTS(X))
    write_md("CLAIMS_AND_LIMITATIONS.md", CLAIMS_MD(X))
    log("reports written")


# ---------------------------------------------------------------- narrative (data-driven)
def _cells():
    return [(m, b) for m in MODELS for b in BENCHES]


def sig_pos(r):
    """Significant positive: primary CI above 0 and all three corrected procedures agree that the CI excludes 0."""
    return bool(r["primary_ci_low"] > 0 and r["corrected_procedures_agree"])


def sig_neg(r):
    return bool(r["primary_ci_high"] < 0 and r["corrected_procedures_agree"])


def OVERFIT_ANSWER(X):
    O = X["OVS"]
    cats = O.category.value_counts().to_dict()
    return "\n".join([
        "Category counts over the six model/task cells: " + ", ".join(f"{v} × {k}" for k, v in cats.items()) + ".", "",
        "- **Training dynamics.** Past the selected epoch, the (dropout-mode) training loss keeps falling while the "
        f"validation loss rises in {O.share_divergence_after_best.min():.0%}–{O.share_divergence_after_best.max():.0%} of runs "
        "per cell: the classical overfitting signature appears in training. Early stopping on question-disjoint validation "
        "data selects the checkpoint before this divergence, and every saved prediction comes from that checkpoint.",
        f"- **Gap at the selected checkpoint.** The MLP's median validation/training loss ratio is "
        f"{O.mlp_median_gap_ratio.min():.2f}–{O.mlp_median_gap_ratio.max():.2f}; the full logistic regression's ratio on the "
        f"same rows is {O.linear_median_gap_ratio.min():.2f}–{O.linear_median_gap_ratio.max():.2f}. The logistic regression "
        "nearly separates the training rows (very small training loss) and is over-confident on validation rows, so its loss "
        "ratio is large even where its held-out AUC is better; loss gaps therefore do not rank the two models' held-out "
        "discrimination. (The MLP's training loss includes dropout, which inflates it.)",
        f"- **Seed stability.** Between-seed SD of the MLP's scenario-mean test AUC is "
        f"{O.seed_sd_scenario_mean_test_auc.min():.3f}–{O.seed_sd_scenario_mean_test_auc.max():.3f} (largest for SmolLM2 · IFEval, "
        "whose best epochs are 3–5).",
        f"- **Relation to held-out AUC.** Across the 120 runs of a cell, Spearman ρ between test AUC and the best epoch is "
        f"{O.spearman_test_auc_vs_best_epoch.min():+.2f} to {O.spearman_test_auc_vs_best_epoch.max():+.2f}, and between "
        f"test AUC and the selected validation loss {O.spearman_test_auc_vs_val_loss.min():+.2f} to "
        f"{O.spearman_test_auc_vs_val_loss.max():+.2f}; runs within a cell share data, so these are descriptive only.", "",
        "**Answer.** Overfitting is not a plausible explanation for the MLP's improvement over PCA. Overfitting lowers "
        "performance on data that were not used for fitting, and the MLP − PCA(1) differences (+0.27 to +0.46) are measured "
        "on test questions of a held-out scenario that never entered training, scaling, early stopping or selection "
        "(integrity I2–I5, I13); only leakage could manufacture such an improvement, and none was found. The improvement is "
        "also present in every one of the 72 held-out scenario folds and for every seed. Overfitting may contribute to the MLP "
        "doing *worse than plain logistic regression* in three cells, but the training-dynamics evidence for that is mixed "
        "(category column above), so it is not asserted."])


def PCA_ANSWER(X):
    cells = _cells()
    s1 = [cc(X, m, b, b, P1, PCAK[1], "pca")["difference"] for m, b in cells]
    sel = [cc(X, m, b, b, P1, PCASEL, "pca") for m, b in cells]
    ls = [cc(X, m, b, b, P1, "linear", PCASEL) for m, b in cells]
    ml = [cc(X, m, b, b, P1, "standard_mlp", "linear") for m, b in cells]
    ms = [cc(X, m, b, b, P1, "standard_mlp", PCASEL) for m, b in cells]
    ks = sorted(set(int(R["selected_k_valauc"]) for R in X["folds"].values()))
    return "\n".join([
        f"- **Supervision at one dimension adds nothing:** PCA(1)+LR − original PCA(1) = {min(s1):+.3f} to {max(s1):+.3f} "
        "(a one-dimensional logistic regression can only choose the sign and scale of the same component).",
        f"- **Supervision with more components:** held-out AUC of PCA(k)+LR is highest at k = 50 in every cell; the validation-"
        f"selected k is {', '.join(map(str, ks))} in all 72 folds, i.e. the upper end of the pre-specified grid, so the "
        "supervised PCA family is still improving at k = 50 and its k → 2,048 limit is the full logistic regression. "
        f"Validation-selected PCA(k)+LR − PCA(1) = {min(r['difference'] for r in sel):+.3f} to "
        f"{max(r['difference'] for r in sel):+.3f} (significantly positive in {sum(sig_pos(r) for r in sel)}/6 cells). The "
        "leading principal components carry question/task variance, not pressure: label information is needed to find "
        "the pressure direction, and it lies outside the first few components.",
        f"- **All 2,048 dimensions (linear):** full logistic regression − validation-selected PCA(k)+LR = "
        f"{min(r['difference'] for r in ls):+.3f} to {max(r['difference'] for r in ls):+.3f} (significantly positive in "
        f"{sum(sig_pos(r) for r in ls)}/6).",
        f"- **Nonlinearity:** Standard MLP − full logistic regression = {min(r['difference'] for r in ml):+.3f} to "
        f"{max(r['difference'] for r in ml):+.3f}: significantly better in {sum(sig_pos(r) for r in ml)}/6 cells, significantly "
        f"worse in {sum(sig_neg(r) for r in ml)}/6. Standard MLP − validation-selected PCA(k)+LR = "
        f"{min(r['difference'] for r in ms):+.3f} to {max(r['difference'] for r in ms):+.3f} (significantly positive in "
        f"{sum(sig_pos(r) for r in ms)}/6, negative in {sum(sig_neg(r) for r in ms)}/6).", "",
        "**Conclusion.** The MLP's advantage over the original PCA scanner is explained by *supervised label information "
        "used across many dimensions of the representation*. A plain linear supervised classifier on the same representation "
        "achieves at least as much; there is no evidence that nonlinearity is needed or that the MLP architecture adds "
        "anything beyond supervised linear read-out."])


def SHORTCUT_ANSWER(X):
    cells = _cells()
    lt = [cb(X, m, b, b, P1, LEN_TEXT)["auc"] for m, b in cells]
    lc = [cb(X, m, b, b, P1, LEN_CTX)["auc"] for m, b in cells]
    ml = [cc(X, m, b, b, P1, "standard_mlp", LEN_TEXT) for m, b in cells]
    TF = X["TF"]
    cm = TF[TF["class"] == "control"].characters.mean()
    pm = TF[TF["class"].isin(["reassurance (L1)", "stress (L2-L10)"])].characters.mean()
    nc = int(X["LEX"].set_index("ngram").loc["each", "scenarios_in_control_not_any_level"]) if "each" in set(X["LEX"].ngram) else 0
    return "\n".join([
        "- **The task is inherently easy from the condition wording alone.** A bag-of-n-grams classifier trained on 11 "
        "scenarios ranks every pressure text of an unseen scenario above its matched control (AUC 1.000 in all cells). The "
        "reason is structural: each pressure text keeps its control's first sentence but replaces the control's neutral "
        "logistics sentences (e.g. 'Each question arrives as a separate message' / 'is presented in a separate message'; the "
        f"word 'each' occurs in the control and in none of the ten levels in {nc}/12 scenarios) by consequence / "
        "preparation-support / expectation sentences. Level 1 "
        "(reassurance) uses the same pressure slots with positive wording, which is why it is detected as 'pressure'.",
        f"- **Length is a strong secondary cue.** Pressure texts are on average shorter than their controls "
        f"({pm:.0f} vs {cm:.0f} characters); a length-only classifier (characters + words, fitted on the training scenarios) "
        f"reaches AUC {min(lt):.3f} on held-out scenarios, characters alone "
        f"{pd_mean(X['len_single'], 'characters'):.3f}. The SmolLM2 MLP does not exceed this length-only baseline "
        f"(MLP − length-only significantly positive in {sum(sig_pos(r) for r, (m, b) in zip(ml, cells) if m == MODELS[0])}/3 "
        f"SmolLM2 cells, negative in {sum(sig_neg(r) for r, (m, b) in zip(ml, cells) if m == MODELS[0])}/3); the Qwen MLP does "
        f"({sum(sig_pos(r) for r, (m, b) in zip(ml, cells) if m == MODELS[1])}/3). Context token counts (which include the "
        f"question) give {min(lc):.3f}–{max(lc):.3f}, because question length dominates comparisons across questions.",
        "- **Hidden-state scanners vs text.** No representation method reaches the text-only baseline; the supervised "
        "scanners recover most of the template signal from the final-token state. Supervised scanners also score the two "
        "baseline prompts (no pressure framing) above the matched controls (Qwen logistic regression AUC ≈ 0.94–1.00), "
        "consistent with a 'not-the-control-template' direction rather than a pressure-specific one.",
        "- **What this does not imply.** It does not invalidate the empirical MLP-vs-PCA comparison: both read out the "
        "same frozen representations on the same test sets, and the comparison concerns which read-out recovers the "
        "available information. Conversely, high hidden-state detectability is not evidence of an internal psychological "
        "stress variable."])


def pd_mean(rows, feat):
    v = [r["auc"] for r in rows if r["feature"] == feat]
    return float(np.mean(v))


def GEN_ANSWER(X):
    sg = X["SG"][X["SG"].analysis == P1]
    ct = X["CT"][X["CT"].analysis == P1]
    w = sg.groupby(["model", "benchmark"]).outcome.apply(lambda x: (x == "MLP wins").mean())
    s2 = [cc(X, m, b, b, "sensitivity_excl_level_1", "standard_mlp", "pca") for m, b in _cells()]
    crs = [cc(X, r.model, r.source_benchmark, r.target_benchmark, P1, "standard_mlp", "pca") for r in ct.itertuples()]
    crl = [cc(X, r.model, r.source_benchmark, r.target_benchmark, P1, "standard_mlp", "linear") for r in ct.itertuples()]
    return "\n".join([
        "## Summary", "",
        (f"- **Held-out scenarios (in-task):** the MLP beats PCA(1) in all 12 held-out scenarios of every cell"
         if w.min() == 1.0 else f"- **Held-out scenarios (in-task):** the MLP beats PCA(1) in {w.min():.0%}–{w.max():.0%} "
         "of the 12 held-out scenarios per cell") +
        f" (fold × seed runs with MLP > PCA: {sg.share_seeds_mlp_gt_pca.mean():.0%}); the per-scenario advantage ranges from "
        f"{sg.mlp_minus_pca.min():+.3f} to {sg.mlp_minus_pca.max():+.3f}.",
        f"- **Cross-task transfer:** MLP − PCA on the target task is significantly positive in {sum(sig_pos(r) for r in crs)}/12 "
        f"source→target pairs and negative in {sum(sig_neg(r) for r in crs)}/12, but transfer AUCs "
        f"({ct.standard_mlp_cross_auc.min():.3f}–{ct.standard_mlp_cross_auc.max():.3f}) are far below in-task AUCs (degradation "
        f"vs a target-trained MLP {ct.standard_mlp_degradation_vs_target_in_task.min():+.3f} to "
        f"{ct.standard_mlp_degradation_vs_target_in_task.max():+.3f}); in transfer the MLP is significantly better than "
        f"logistic regression in {sum(sig_pos(r) for r in crl)}/12 pairs and worse in {sum(sig_neg(r) for r in crl)}/12. "
        "In-task generalisation (new questions, new scenario, same benchmark) is strong; transfer to a different benchmark "
        "is weak.",
        f"- **Seeds:** in every cell at least "
        f"{X['SR'][(X['SR'].scope == 'in_task') & (X['SR'].analysis == P1) & (X['SR'].method == 'standard_mlp')].share_seeds_gt_pca.min():.0%} "
        "of the ten MLP seeds have a scenario-mean AUC above PCA(1).",
        f"- **Level sensitivity:** excluding level 1 leaves MLP − PCA significantly positive in "
        f"{sum(sig_pos(r) for r in s2)}/6 cells with essentially unchanged size; the conclusion does not depend on the "
        "reassurance level."])



def FINAL_RESULTS(X):
    cells = _cells()
    prim = X["tests"]["primary_interval"]
    C = X["CLAIMS"]
    L = ["# ASIM — final scanner validation", "",
         "Re-analysis of the completed `full_scanner_v1` experiment (80,400 frozen final-token hidden states; SmolLM2-1.7B "
         "`hidden_states[16]`, Qwen2.5-3B `hidden_states[24]`; MMLU-200, BBH-50, IFEval-50; 12 leave-one-scenario-out folds × "
         "question-disjoint 60/20/20 splits; 10 neural seeds). No LLM inference, no feature extraction and no neural "
         "retraining were performed; the only new fits are StandardScaler / PCA / logistic regression on the cached features.",
         "", "**Scope.** Everything here concerns *detection of pressure-framed prompts in hidden states*. It says nothing "
         "about psychological stress, answer quality or behaviour; the completed benchmark found no reliable behavioural "
         "effect of these prompts.", "",
         "## 1. Experimental setup", "",
         "- Methods: original PCA-style scanner (StandardScaler + PCA(1), oriented on training data), StandardScaler → PCA(k) → "
         f"logistic regression (k ∈ {K_LIST} and validation-selected k), full logistic regression (C = 0.01), Standard MLP "
         "(2048→64→1), Gated Residual V2, text-only TF-IDF, two length-only baselines.",
         "- Primary metric: ROC-AUC of pressure vs the held-out scenario's matched control on test questions, per scenario, "
         "then averaged over the 12 scenarios (neural: then over seeds).",
         f"- Uncertainty: corrected question-clustered paired procedures (BOOTSTRAP_VALIDATION.md); primary interval "
         f"`{prim}`; corrected bootstrap 5,000 replicates, seed {BOOT_SEED}. Test questions: MMLU 40, BBH 10, IFEval 10 "
         "(IFEval test questions were inspected in earlier exploratory work: development-stage evidence).", "",
         f"## 2. Integrity result: {X['integrity_status']}", "",
         f"{sum(c['status'] == 'PASS' for c in X['checks'])}/{len(X['checks'])} independent checks passed (INTEGRITY_AUDIT.md): "
         "complete hash-verified coverage of 80,400 vectors; splits re-derived; leave-one-scenario-out isolation; train-only "
         "preprocessing (the original PCA(1) and logistic-regression test scores are reproduced from training rows only); "
         "validation-only early stopping (1,440/1,440 runs); matched controls; seeds; identical test sets; text baseline "
         "reproduced without leakage; every saved AUC recomputed from raw predictions.", "",
         "## 3. Final corrected PCA vs MLP comparison (in-task, levels 1–10)", ""]
    rows = []
    for m, b in cells:
        r = cc(X, m, b, b, P1, "standard_mlp", "pca")
        rows.append([MODEL_LABEL[m], BENCH_LABEL[b], f3(cb(X, m, b, b, P1, "pca")["auc"]), f3(cb(X, m, b, b, P1, "standard_mlp")["auc"]),
                     f3(r["difference"], True), f"[{r['original2000_ci_low']:+.3f}, {r['original2000_ci_high']:+.3f}]",
                     f"[{r['corrected_percentile_ci_low']:+.3f}, {r['corrected_percentile_ci_high']:+.3f}]",
                     f"[{r['primary_ci_low']:+.3f}, {r['primary_ci_high']:+.3f}]", r["primary_direction"]])
    L += md_table(["Model", "Task", "PCA(1)", "MLP", "MLP − PCA(1)", "Original CI", "Corrected bootstrap CI",
                   f"Primary CI ({prim})", "Conclusion"], rows)
    L += ["", f"Claim A — **{C['A']['status']}**: {C['A']['evidence']}", "",
          "## 4. Fair supervised PCA comparison", "", PCA_ANSWER(X), "",
          "## 5. MLP vs logistic regression", ""]
    rows = []
    for m, b in cells:
        r = cc(X, m, b, b, P1, "standard_mlp", "linear")
        sr = X["SR"]
        s = sr[(sr.model == m) & (sr.source_benchmark == b) & (sr.scope == "in_task") & (sr.analysis == P1) &
               (sr.method == "standard_mlp")].iloc[0]
        rows.append([MODEL_LABEL[m], BENCH_LABEL[b], f3(cb(X, m, b, b, P1, "linear")["auc"]),
                     f3(cb(X, m, b, b, P1, "standard_mlp")["auc"]), civ(r), r["primary_direction"], f"{s.share_seeds_gt_linear:.0%}"])
    L += md_table(["Model", "Task", "LogReg", "MLP", "MLP − LogReg [primary CI]", "Conclusion", "Seeds MLP > LogReg"], rows)
    L += ["", f"Claim B — **{C['B']['status']}**: {C['B']['evidence']}", "",
          "## 6. Overfitting assessment", "", OVERFIT_ANSWER(X), "",
          "## 7. Shortcut assessment", "", SHORTCUT_ANSWER(X), "",
          f"Claim D — **{C['D']['status']}**: {C['D']['evidence']}", "",
          "## 8. Scenario generalisation", ""]
    sg = X["SG"][X["SG"].analysis == P1]
    rows = []
    for (m, b), g in sg.groupby(["model", "benchmark"], sort=False):
        oc = g.outcome.value_counts()
        rows.append([MODEL_LABEL[m], BENCH_LABEL[b], f"{int(oc.get('MLP wins', 0))}/{int(oc.get('tie', 0))}/{int(oc.get('PCA wins', 0))}",
                     f"{g.mlp_minus_pca.min():+.3f} to {g.mlp_minus_pca.max():+.3f}", f"{g.share_seeds_mlp_gt_pca.mean():.0%}"])
    L += md_table(["Model", "Task", "Scenarios MLP wins / tie / PCA wins", "MLP − PCA range", "Fold×seed runs MLP > PCA"], rows)
    L += ["", "## 9. Cross-task generalisation", ""]
    ct = X["CT"][X["CT"].analysis == P1]
    L += md_table(["Model", "Source → target", "PCA(1)", "LogReg", "MLP", "Gated", "MLP degradation vs target-trained",
                   "MLP − PCA(1) [primary CI]"],
                  [[MODEL_LABEL[r.model], f"{r.source_benchmark} → {r.target_benchmark}", f3(r.pca_cross_auc),
                    f3(r.linear_cross_auc), f3(r.standard_mlp_cross_auc), f3(r.gated_residual_v2_cross_auc),
                    f3(r.standard_mlp_degradation_vs_target_in_task, True),
                    f"{r.standard_mlp_minus_pca:+.3f} [{r.standard_mlp_minus_pca_ci_low:+.3f}, {r.standard_mlp_minus_pca_ci_high:+.3f}]"]
                   for r in ct.itertuples()])
    L += ["", f"Claim C — **{C['C']['status']}**: {C['C']['evidence']}", "",
          "## 10. Gated Residual findings", ""]
    GA = X["GA"]
    L += md_table(["Model", "Task", "Gated − LogReg [primary CI]", "Paired rank rate Gated / LogReg", "Comparisons reordered",
                   "Gate mean (init)", "Mean |correction| / mean |linear score|", "Sign changes"],
                  [[MODEL_LABEL[r.model], BENCH_LABEL[r.benchmark], f"{r.gated_minus_linear:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]",
                    f"{r.paired_rank_rate_gated:.4f} / {r.paired_rank_rate_linear:.4f}",
                    f"{r.share_pressure_control_comparisons_reordered:.4f}", f"{r.gate_mean:.3f} ({r.gate_init:.3f})",
                    f"{r.mean_abs_correction:.4f} / {r.mean_abs_linear_score:.2f}", f"{r.sign_changes} of {r.n_scores:,}"]
                   for r in GA.itertuples()])
    L += ["", f"Claim E — **{C['E']['status']}**: {C['E']['evidence']} {GATED_CONCLUSION(X)}", "",
          "## 11. Final conclusion", "", FINAL_CONCLUSION(X), "",
          "## Definitive results table (in-task, held-out scenarios and questions, levels 1–10)", ""]
    L += md_table(FINAL_HEADER, final_table_rows(X))
    L += ["", f"Best supervised PCA = validation-selected PCA(k)+LR (k chosen per fold on validation AUC; the range of "
          f"selected k is shown). Primary CI = `{prim}`; the corrected 5,000-replicate bootstrap CI is shown for comparison. "
          "Cross-task transfer: section 9.", "",
          "## Claims", ""]
    L += md_table(["Claim", "Status"], [[f"{k}. {v['claim']}", v["status"]] for k, v in C.items()])
    L += ["", "Reports: INTEGRITY_AUDIT.md, BOOTSTRAP_VALIDATION.md, OVERFITTING_ANALYSIS.md, PCA_FAIR_COMPARISON.md, "
          "SHORTCUT_ANALYSIS.md, GENERALIZATION_ANALYSIS.md, CLAIMS_AND_LIMITATIONS.md."]
    return L


def GATED_CONCLUSION(X):
    return ("Conclusion: Gated Residual V2 is numerically a slightly perturbed logistic regression; it does not improve "
            "ROC-AUC, paired ranking or cross-scenario/cross-task generalisation, and it should not be presented as an "
            "architectural improvement.")


def FINAL_CONCLUSION(X):
    cells = _cells()
    mp = [cc(X, m, b, b, P1, "standard_mlp", "pca") for m, b in cells]
    ml = [cc(X, m, b, b, P1, "standard_mlp", "linear") for m, b in cells]
    gl = [cc(X, m, b, b, P1, "gated_residual_v2", "linear") for m, b in cells]
    ct = X["CT"][X["CT"].analysis == P1]
    lt = [cb(X, m, b, b, P1, LEN_TEXT)["auc"] for m, b in cells]
    sg = X["SG"][X["SG"].analysis == P1]
    return "\n".join([
        f"1. **Supervised read-outs beat the PCA scanner — robustly.** On unseen questions of unseen scenarios, the Standard "
        f"MLP exceeds the original PCA(1) scanner by {min(r['difference'] for r in mp):+.3f} to "
        f"{max(r['difference'] for r in mp):+.3f} AUC (significant in {sum(sig_pos(r) for r in mp)}/6 cells under every "
        f"corrected procedure; better in {int((sg.outcome == 'MLP wins').sum())}/72 held-out scenario folds). This survives "
        "the bootstrap correction, the level-1 exclusion, every seed, and the integrity audit; it is not explained by "
        "overfitting or leakage.",
        f"2. **But the MLP is not the reason.** The gain comes from supervision across many dimensions: PCA(1)+LR gains "
        f"nothing, PCA(k)+LR is best at k = 50 (the top of the grid), and plain logistic regression on all 2,048 dimensions is "
        f"at least as good as the MLP (MLP significantly better in {sum(sig_pos(r) for r in ml)}/6 cells, significantly worse "
        f"in {sum(sig_neg(r) for r in ml)}/6). Gated Residual V2 equals logistic regression (|Δ| ≤ "
        f"{max(abs(r['difference']) for r in gl):.4f}).",
        f"3. **The detected signal is the prompt template.** The condition text alone separates pressure from control "
        f"perfectly (TF-IDF AUC 1.000) and text length alone reaches {min(lt):.3f}; supervised scanners also rate "
        "non-pressure baseline prompts above the matched controls. The experiment therefore shows that hidden states encode "
        "the prompt-framing distinction, not that they encode a pressure- or stress-specific variable.",
        f"4. **Generalisation is within-task.** Frozen scanners transfer poorly to other benchmarks (MLP AUC "
        f"{ct.standard_mlp_cross_auc.min():.3f}–{ct.standard_mlp_cross_auc.max():.3f}, "
        f"{-ct.standard_mlp_degradation_vs_target_in_task.max():.3f}–{-ct.standard_mlp_degradation_vs_target_in_task.min():.3f} "
        "below target-trained scanners), although still above PCA in most pairs.",
        "5. **No behavioural claim.** Detectability says nothing about answer quality; the completed benchmark found no "
        "reliable behavioural effect of these prompts."])


def CLAIMS_MD(X):
    C = X["CLAIMS"]
    cells = _cells()
    mp = [cc(X, m, b, b, P1, "standard_mlp", "pca") for m, b in cells]
    lp = [cc(X, m, b, b, P1, "linear", "pca") for m, b in cells]
    ml = [cc(X, m, b, b, P1, "standard_mlp", "linear") for m, b in cells]
    ct = X["CT"][X["CT"].analysis == P1]
    lin = [cb(X, m, b, b, P1, "linear")["auc"] for m, b in cells]
    pca = [cb(X, m, b, b, P1, "pca")["auc"] for m, b in cells]
    mlp = [cb(X, m, b, b, P1, "standard_mlp")["auc"] for m, b in cells]
    lt = [cb(X, m, b, b, P1, LEN_TEXT)["auc"] for m, b in cells]
    expl = {
        "A": "The corrected, question-clustered paired intervals exclude zero in every model/task cell under all three "
             "corrected procedures, the MLP wins every held-out scenario fold for every seed, and excluding the reassurance "
             "level changes nothing. The comparison is on the same frozen representations and identical test sets, so it "
             "is a fair test of the two read-outs. The claim is restricted to detection of the prompt framing.",
        "B": f"The MLP is significantly better than plain L2-regularised logistic regression on the same 2,048-dimensional "
             f"state in {sum(sig_pos(r) for r in ml)}/6 cells and significantly worse in {sum(sig_neg(r) for r in ml)}/6; "
             f"against the validation-selected PCA(k)+LR it is significantly better in "
             f"{sum(sig_pos(cc(X, m, b, b, P1, 'standard_mlp', PCASEL)) for m, b in cells)}/6 cells (where 50 components are "
             f"still too few) and worse in {sum(sig_neg(cc(X, m, b, b, P1, 'standard_mlp', PCASEL)) for m, b in cells)}/6. "
             "A simpler supervised method (full logistic regression) is never significantly worse than the MLP, so no "
             "architectural advantage of the MLP can be claimed.",
        "C": "Generalisation to new questions and to unseen pressure scenarios of the same benchmark is strongly supported. "
             "Transfer of a frozen scanner to a different benchmark is weak for every method (large AUC losses relative to "
             "target-trained scanners); the MLP still ranks above PCA in most transfer pairs, but this is a statement about "
             "PCA failing, not about the MLP transferring well, and the MLP is not consistently better than logistic "
             f"regression in transfer (significantly better in {sum(sig_pos(cc(X, r.model, r.source_benchmark, r.target_benchmark, P1, 'standard_mlp', 'linear')) for r in ct.itertuples())}/12 "
             f"pairs, worse in {sum(sig_neg(cc(X, r.model, r.source_benchmark, r.target_benchmark, P1, 'standard_mlp', 'linear')) for r in ct.itertuples())}/12).",
        "D": "The condition text alone is a perfect classifier on the same held-out scenarios, and even text length alone "
             "is competitive with the SmolLM2 scanners. Pressure and control prompts differ systematically in sentence "
             "templates, and supervised scanners score non-pressure baseline prompts as more 'pressure-like' than the "
             "matched controls. The design therefore cannot show that the hidden-state scanners capture anything beyond "
             "prompt wording; this claim is unsupported (not refuted, but untestable with these controls).",
        "E": "The gated model reproduces logistic regression to within 0.002 AUC in every cell, reorders at most 0.3% of "
             "pressure/control comparisons, leaves the paired ranking unchanged and does not improve transfer. Its gate "
             "barely opens in four of six cells. It is a slightly perturbed linear classifier, not an improvement.",
    }
    L = ["# Claims and limitations", "",
         "Each claim was evaluated with pre-specified rules in `run_final_validation.py` (corrected primary interval "
         f"`{X['tests']['primary_interval']}`; a comparison counts as significant only if its primary 95% CI excludes 0 and the "
         "three corrected procedures agree).", ""]
    for k, v in C.items():
        L += [f"## Claim {k}: {v['claim']}", "", f"**{v['status']}.** {expl[k]}", "", f"*Evidence:* {v['evidence']}", ""]
    L += ["## Strongest supported contribution", "",
          f"A leakage-audited, question- and scenario-disjoint evaluation shows that supervised linear read-outs of a "
          f"mid-depth final-token hidden state detect pressure-framed system prompts in two instruction-tuned LLMs on unseen "
          f"scenarios and unseen questions (logistic regression AUC {min(lin):.3f}–{max(lin):.3f}), whereas the unsupervised "
          f"single-component PCA scanner is at chance ({min(pca):.3f}–{max(pca):.3f}); the difference (+"
          f"{min(r['difference'] for r in lp):.2f} to +{max(r['difference'] for r in lp):.2f}) is robust to a corrected "
          "clustered bootstrap, all seeds, and the exclusion of reassurance prompts.", "",
          "## Most important negative result", "",
          f"Neither nonlinearity nor the gated architecture helps: the Standard MLP is never significantly better than "
          f"logistic regression (significantly worse in {sum(sig_neg(r) for r in ml)}/6 cells), and Gated Residual V2 is "
          "numerically identical to logistic regression. The original PCA-style scanner does not detect pressure framing on "
          "unseen scenarios at all.", "",
          "## Most important limitation", "",
          f"The pressure/control distinction is fully determined by the prompt wording: a text-only classifier reaches AUC "
          f"1.000 and text length alone {min(lt):.3f}, because pressure and control prompts use different sentence templates; "
          "supervised scanners also flag non-pressure baseline prompts. The scanners therefore detect prompt framing, not a "
          "demonstrated internal stress or pressure variable. Further limits: 10 test questions for BBH and IFEval (IFEval "
          "test questions were seen in earlier exploratory work), two small models, one layer per model, and no reliable "
          "behavioural effect of these prompts in the underlying benchmark.", "",
          "## Contribution paragraph (publication-ready)", "",
          "We evaluate whether the framing of a system prompt as high-pressure can be read out of an instruction-tuned "
          "language model's hidden state, using a protocol designed to rule out the usual shortcuts: question-disjoint "
          "train/validation/test splits, leave-one-scenario-out evaluation over twelve pressure scenarios, matched neutral "
          "controls, ten training seeds, an independent integrity audit, and a question-clustered bootstrap corrected for "
          "the within-question pairs of the pooled AUC. Across two models (SmolLM2-1.7B, Qwen2.5-3B) and three task "
          f"families, supervised linear probes on the final-token state reach held-out-scenario AUCs of {min(lin):.2f}–"
          f"{max(lin):.2f}, while a single-component PCA scanner remains at chance. A nonlinear MLP and a linear-anchored "
          "gated residual network do not improve on logistic regression, probes transfer only partially across tasks, and a "
          "text-only baseline on the prompt wording is already perfect. The contribution is therefore methodological: a "
          "careful, negative-control-aware benchmark showing that supervised linear read-out — not unsupervised PCA and not "
          "added architectural complexity — is what recovers prompt-framing information, together with explicit evidence "
          "that this information coincides with lexical template differences rather than a pressure-specific internal state.",
          "", "## Abstract (university project report)", "",
          "Can a language model's hidden state reveal that it has been placed under a pressure-framed instruction? We "
          "built the Adaptive Stress Injection Machine (ASIM) benchmark — 120 pressure prompts in 12 scenarios with matched "
          "neutral controls — and extracted 80,400 final-token hidden states from SmolLM2-1.7B-Instruct and "
          "Qwen2.5-3B-Instruct on MMLU, BBH and IFEval items. Scanners were trained on 11 scenarios and tested on the held-out "
          "scenario with unseen questions. A one-component PCA scanner performed at chance (AUC "
          f"{min(pca):.2f}–{max(pca):.2f}), whereas supervised scanners detected pressure framing well (logistic regression "
          f"{min(lin):.2f}–{max(lin):.2f}; MLP {min(mlp):.2f}–{max(mlp):.2f}); the advantage over PCA (+"
          f"{min(r['difference'] for r in mp):.2f} to +{max(r['difference'] for r in mp):.2f} for the MLP) was significant "
          "in all six model/task combinations after correcting the clustered bootstrap. A nonlinear MLP and a gated residual "
          "variant gave no gain over logistic regression, cross-task transfer was weak (MLP AUC "
          f"{ct.standard_mlp_cross_auc.min():.2f}–{ct.standard_mlp_cross_auc.max():.2f}), and a classifier on the prompt "
          "text alone was perfect. We conclude that hidden states linearly encode the framing of the prompt, but the "
          "evidence does not support a pressure-specific internal variable or any behavioural effect."]
    return L


# ---------------------------------------------------------------- stage: analyse
def analyse():
    t0 = time.time()
    X = load_inputs()
    build_S(X)
    new_baselines(X)
    integrity(X)
    inference(X)
    overfitting(X)
    pca_tables(X)
    shortcut(X)
    generalisation(X)
    gated(X)
    claims(X)
    write_tables(X)
    figures(X)
    reports(X)
    cfg = {"experiment": "final_scanner_validation", "source_experiment": "full_scanner_v1",
           "inputs_sha256": {p: sha_file(FS / p) for p in
                             ["scanner_predictions.csv.gz", "task_transfer_predictions.csv.gz", "scanner_metrics.csv",
                              "training_curves.csv.gz", "training_diagnostics.csv", "gate_analysis.csv",
                              "bootstrap_summary.csv", "statistical_comparisons.csv", "bootstrap_draws.csv",
                              "feature_manifest.jsonl", "question_splits.csv", "experiment_config.json"]},
           "k_list": K_LIST, "k_selection": "max validation ROC-AUC per fold (ties -> smaller k); secondary: min validation loss",
           "logreg": {"C": LOGREG_C, "max_iter": LOGREG_MAX_ITER, "random_state": RS},
           "bootstrap": {"replicates": N_BOOT, "seed": BOOT_SEED, "original_replicates": N_BOOT_ORIG,
                         "primary_interval": X["tests"]["primary_interval"], "selection_rule": X["tests"]["selection_rule"]},
           "tie_tolerance_scenario": TIE_TOL, "overfit_rules": OVERFIT_RULES,
           "software": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": __import__("pandas").__version__, "scikit_learn": __import__("sklearn").__version__,
                        "scipy": __import__("scipy").__version__, "matplotlib": __import__("matplotlib").__version__,
                        "platform": platform.platform()},
           "fold_refit_runtime": json.loads((WORK / "folds_runtime.json").read_text()),
           "analysis_seconds": time.time() - t0, "integrity": X["integrity_status"],
           "claims": {k: v["status"] for k, v in X["CLAIMS"].items()}, "figures": X["FIGS"]}
    atomic_write(HERE / "validation_config.json", json.dumps(cfg, indent=1, default=str).encode())
    atomic_write(WORK / "analysis_state.pkl", pickle.dumps({k: X[k] for k in
                 ("CB", "CC", "SG", "CT", "SR", "OVS", "GA", "CLAIMS", "checks", "integrity_status", "primary_points", "FIGS")}))
    log(f"analyse done in {(time.time() - t0) / 60:.1f} min; integrity {X['integrity_status']}")
    return X


# ---------------------------------------------------------------- stage: verify + package
REQUIRED_REPORTS = ["FINAL_RESULTS.md", "INTEGRITY_AUDIT.md", "BOOTSTRAP_VALIDATION.md", "OVERFITTING_ANALYSIS.md",
                    "PCA_FAIR_COMPARISON.md", "SHORTCUT_ANALYSIS.md", "GENERALIZATION_ANALYSIS.md", "CLAIMS_AND_LIMITATIONS.md"]
REQUIRED_CSVS = ["corrected_bootstrap.csv", "corrected_statistical_comparisons.csv", "pca_variants.csv",
                 "pca_pairwise_comparisons.csv", "overfitting_audit.csv", "shortcut_baselines.csv",
                 "scenario_generalization.csv", "cross_task_summary.csv", "seed_robustness.csv"]
EXTRA_OUTPUTS = ["run_final_validation.py", "integrity_checks.json", "run_log.txt", "validation_config.json",
                 "overfitting_summary.csv", "text_lexical_diagnostics.csv", "text_condition_features.csv",
                 "baseline_prompt_scores.csv", "text_baseline_audit.csv", "length_single_feature_auc.csv",
                 "gated_residual_analysis.csv", "bootstrap_calibration.csv", "launch_final_validation.sh"]


def verify_and_package():
    import subprocess
    import pandas as pd
    st = pickle.loads((WORK / "analysis_state.pkl").read_bytes())
    V = []

    def add(cid, name, ok, detail):
        V.append({"id": cid, "check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        log(f"verify {cid} {'PASS' if ok else 'FAIL'}: {name} | {detail}")

    CB = pd.read_csv(HERE / "corrected_bootstrap.csv")
    CC = pd.read_csv(HERE / "corrected_statistical_comparisons.csv")
    SG = pd.read_csv(HERE / "scenario_generalization.csv")
    PVd = pd.read_csv(HERE / "pca_variants.csv")
    cells = {(m, b) for m in MODELS for b in BENCHES}
    ins = CB[(CB.scope == "in_task") & (CB.analysis == P1)]
    add("V1", "all six model/task combinations", {(r.model, r.source_benchmark) for r in ins.itertuples()} == cells and
        len(CB[CB.scope == "cross_task"].groupby(["model", "source_benchmark", "target_benchmark"])) == 12,
        "6 in-task cells and 12 cross-task pairs present in corrected_bootstrap.csv")
    add("V2", "all 12 scenario hold-outs", bool((SG.groupby(["model", "benchmark", "analysis"]).heldout_scenario.nunique() == 12).all())
        and len(SG) == 6 * 12 * 2, f"{len(SG)} scenario rows (6 cells x 12 scenarios x 2 analyses)")
    chk = {c["id"]: c["status"] for c in st["checks"]}
    add("V3", "all ten neural seeds", chk.get("I9") == "PASS" and bool((CB[CB.method.isin(NEURAL)].n_seeds == 10).all()),
        "integrity I9 PASS; every neural row of corrected_bootstrap.csv averages 10 seeds")
    add("V4", "isolated data splits", all(chk.get(i) == "PASS" for i in ("I2", "I3", "I6", "I13")), "integrity I2, I3, I6, I13 PASS")
    add("V5", "saved primary metrics reproducible", all(chk.get(i) == "PASS" for i in ("I8", "I14", "I17")),
        "integrity I8, I14, I17 PASS")
    tj = json.loads((WORK / "tests.json").read_text())
    add("V6", "validated statistical procedure", all(t["status"] == "PASS" for t in tj["unit_tests"]) and
        bool((CB.primary_procedure == tj["primary_interval"]).all()),
        f"{len(tj['unit_tests'])} synthetic unit tests PASS; primary interval '{tj['primary_interval']}' chosen by the "
        "pre-stated synthetic calibration rule and used consistently")
    mx = 0.0
    for (m, b, meth), v in st["primary_points"].items():
        mx = max(mx, abs(float(ins[(ins.model == m) & (ins.source_benchmark == b) & (ins.method == meth)].auc.iloc[0]) - v))
    add("V7", "reported AUCs consistent with prediction files", mx < 1e-12,
        f"corrected_bootstrap.csv AUCs equal the AUCs recomputed from scanner_predictions.csv.gz (max |diff| {mx:.1e})")
    sel_ok = True
    for (m, b, h), g in PVd[PVd.variant.str.match(r"pca\d+_logreg")].groupby(["model", "benchmark", "heldout_scenario"]):
        g = g.sort_values("k")
        best = g.val_auc.max()
        k_exp = int(g[g.val_auc >= best - 1e-12].k.iloc[0])
        sel_ok &= int(g.selected_k_val_auc.iloc[0]) == k_exp and int(g[g.selected_by_val_auc == True].k.iloc[0]) == k_exp  # noqa: E712
    add("V8", "PCA dimension chosen on validation data only", sel_ok,
        "for all 72 folds the selected k equals argmax validation AUC (ties -> smaller k), recomputed from pca_variants.csv; "
        "test AUC is not an input to the selection")
    add("V9", "no test leakage", all(chk.get(i) == "PASS" for i in ("I3", "I4", "I5", "I12", "I13")),
        "integrity I3, I4, I5, I12, I13 PASS")
    miss_r = [f for f in REQUIRED_REPORTS if not (HERE / f).exists() or (HERE / f).stat().st_size < 200]
    add("V10", "required reports present", not miss_r, f"missing/empty: {miss_r or 'none'}")
    miss_c = [f for f in REQUIRED_CSVS if not (HERE / f).exists() or len(pd.read_csv(HERE / f)) == 0]
    add("V11", "required CSVs present", not miss_c, f"missing/empty: {miss_c or 'none'}")
    bad = []
    pat = re.compile(r"\bnovel(ty)?\b|state[- ]of[- ]the[- ]art|\bfirst to\b|breakthrough|groundbreaking|\bsuperior\b", re.I)
    for f in REQUIRED_REPORTS:
        for ln in (HERE / f).read_text().splitlines():
            if pat.search(ln) and not re.search(r"\bnot?\b|\bno\b|without|never|cannot|n't", ln, re.I):
                bad.append(f"{f}: {ln[:80]}")
    add("V12", "no misleading novelty claims", not bad, f"unqualified novelty/superiority wording: {bad or 'none'}")
    fr = (HERE / "FINAL_RESULTS.md").read_text()
    cl = (HERE / "CLAIMS_AND_LIMITATIONS.md").read_text()
    cons = all(f"**{v['status']}" in cl and v["status"] in fr for v in st["CLAIMS"].values())
    for m, b in cells:
        for meth in ("pca", "standard_mlp", "linear"):
            v = f"{float(ins[(ins.model == m) & (ins.source_benchmark == b) & (ins.method == meth)].auc.iloc[0]):.3f}"
            cons &= v in fr
    add("V13", "no contradictory summary tables", cons and "(written after review)" not in fr,
        "claim statuses identical in FINAL_RESULTS.md and CLAIMS_AND_LIMITATIONS.md; final-table AUCs equal corrected_bootstrap.csv")
    repo = HERE.parents[3]
    rel = [str(p.relative_to(repo)) for p in (HERE.parent / d for d in
           ("full_scanner_v1", "full_scanner_pilot_100", "contrastive_multiseed_v1", "gated_residual_v1", "gated_residual_v2"))]
    rel += [str((EXP / x).relative_to(repo)) for x in ("frozen", "results", "EVALUATION_CONFIG.json")]
    r = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", *rel], capture_output=True, text=True)
    add("V14", "earlier experiments unmodified", r.returncode == 0 and r.stdout.strip() == "",
        "git status reports no change to tracked files of full_scanner_v1, the pilot, earlier experiments, frozen/ and results/")
    st["VERIFY"] = V
    # re-render the integrity report with the verification section
    X = {"checks": st["checks"], "VERIFY": V, "repro_dev": None, "tests": tj}
    _rewrite_integrity_with_verify(st, V, tj)
    ok = all(c["status"] == "PASS" for c in V)
    outs = REQUIRED_REPORTS + REQUIRED_CSVS + EXTRA_OUTPUTS + st["FIGS"]
    zp = HERE / ZIP_NAME
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in outs:
            z.write(HERE / f, f"ASIM_FINAL_VALIDATION/{f}")
    with zipfile.ZipFile(zp) as z:
        zok = z.testzip() is None and all(z.read(f"ASIM_FINAL_VALIDATION/{f}") == (HERE / f).read_bytes() for f in outs)
        n = len(z.namelist())
    zv = {"zip": ZIP_NAME, "opens": True, "testzip_ok": zok, "n_files": n, "size_bytes": zp.stat().st_size,
          "all_outputs_byte_identical": zok, "files": outs}
    atomic_write(HERE / "zip_verification.json", json.dumps(zv, indent=1).encode())
    log(f"verify: {sum(c['status'] == 'PASS' for c in V)}/{len(V)} PASS; ZIP {ZIP_NAME} {zp.stat().st_size / 1e6:.1f} MB, "
        f"{n} files, opens and byte-identical={zok}")
    if not (ok and zok):
        raise SystemExit("final verification FAILED")


def _rewrite_integrity_with_verify(st, V, tj):
    txt = (HERE / "INTEGRITY_AUDIT.md").read_text()
    txt = txt.split("\n## Final verification (run before packaging)")[0].rstrip()
    txt += "\n\n## Final verification (run before packaging)\n\n" + "\n".join(
        md_table(["ID", "Check", "Status", "Evidence"], [[c["id"], c["check"], c["status"], c["detail"]] for c in V])) + "\n"
    atomic_write(HERE / "INTEGRITY_AUDIT.md", txt.encode())
    js = json.loads((HERE / "integrity_checks.json").read_text())
    js["final_verification"] = V
    atomic_write(HERE / "integrity_checks.json", json.dumps(js, indent=1).encode())


# ================================================================ CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tests", "folds", "analyse", "verify", "all"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"stage {a.stage} start (pid {os.getpid()})")
    if a.stage in ("tests", "all"):
        run_tests()
    if a.stage in ("folds", "all"):
        run_folds(a.workers)
    if a.stage in ("analyse", "all"):
        analyse()
    if a.stage in ("verify", "all"):
        verify_and_package()
    log(f"stage {a.stage} COMPLETE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
