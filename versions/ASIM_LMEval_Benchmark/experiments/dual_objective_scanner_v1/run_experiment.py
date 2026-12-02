"""ASIM dual-objective (pressure + behaviour) MLP scanner, one fixed seed, existing folds, cached hidden states only.

Data (reused, never modified): the 80,400 float16 hidden-state vectors of full_scanner_v1 (SmolLM2-1.7B-Instruct
hs[16], Qwen2.5-3B-Instruct hs[24]; one layer per model), the 804 lm-eval result files (official per-question
correctness; MMLU/BBH answer log-likelihoods), V5.1.1 conditions, and full_scanner_v1's question splits and
12 leave-one-scenario-out folds (train = 11 scenarios x train questions, validation = 11 scenarios x validation
questions, test = held-out scenario x test questions).

Variants (identical seed-11 initialisation of the shared encoder; identical scaler, data, optimiser, schedule):
  mlp_pressure   original pressure-only Standard MLP, retrained through contrastive_multiseed_v1.train_one exactly as in
                 full_scanner_v1 (reproduction of the saved seed-11 scores is an integrity check);
  behavior_only  shared encoder Linear(2048,64)-GELU-Dropout(0.1) + behaviour head Linear(64,2)
                 [correctness logit, margin], loss L_behavior only;
  multitask      same network + pressure head Linear(64,1), loss L_pressure + L_behavior.
  L_pressure  = softplus(s_control).mean() + softplus(-s_pressure).mean()   (balanced BCE; the original loss)
  L_behavior  = L_correctness + 0.5 L_paired_change + 0.5 L_margin_change  (margin term MMLU/BBH only)
  L_correctness: BCE on actual correctness; every unique (condition, question) weighted once (each control row,
    repeated once per level in the pair layout, gets weight 1/10).
  L_paired_change: MSE(sigmoid(b_P) - sigmoid(b_C), y_P - y_C) per pair.
  L_margin_change: Huber(delta 1) on (m_P - m_C) vs (margin_P - margin_C) / SD_train(margin change).
  Checkpoints: best validation value of the variant's own training objective; patience 20, max 120 epochs, AdamW
  lr 1e-3, wd 0.01, clip 1.0, full batch (all unchanged from the original MLP). Behaviour targets are never inputs;
  test-question outcomes are replaced by NaN inside every fold job before any fitting.

  cd versions/ASIM_V5.1.1_LMEval_Benchmark && source scripts/env.sh
  $PY experiments/dual_objective_scanner_v1/run_experiment.py prepare   # behaviour arrays + integrity
  $PY experiments/dual_objective_scanner_v1/run_experiment.py smoke     # one fold twice -> bit-identical
  $PY experiments/dual_objective_scanner_v1/run_experiment.py run       # 72 folds (resumable)
  $PY experiments/dual_objective_scanner_v1/run_experiment.py analyse   # metrics, bootstrap, CSVs
  $PY experiments/dual_objective_scanner_v1/run_experiment.py report    # figures + RESULTS.md
  $PY experiments/dual_objective_scanner_v1/run_experiment.py verify    # integrity_checks.json
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FS = _load("full_scanner", EXP / "experiments/full_scanner_v1/run_full_scanner.py")          # folds, features
RA = _load("behav_link", EXP / "experiments/scanner_behavioral_link_v1/run_analysis.py")      # behaviour, stats
PV, I, PL = FS.PV, FS.I, FS.PL

# ---------------------------------------------------------------- pre-specified constants
MODELS, BENCHES, LEVELS = FS.MODELS, FS.BENCHES, FS.LEVELS
MODEL_LABEL = {"smollm2-1.7b-instruct": "SmolLM2-1.7B", "qwen2.5-3b-instruct": "Qwen2.5-3B"}
BENCH_LABEL = {"mmlu": "MMLU", "bbh": "BBH", "ifeval": "IFEval"}
MC = ("mmlu", "bbh")                         # margin auxiliary only here
PRIMARY_SEED = 11                            # first seed of the original seed list
EXTRA_SEEDS = [s for s in FS.SEEDS if s != PRIMARY_SEED]   # used only if the pre-specified trigger fires
W_PAIR_CHANGE, W_MARGIN, HUBER_DELTA = 0.5, 0.5, 1.0
REPEAT = len(LEVELS)                         # each control row appears once per level in the pair layout
B, BOOT_SEED, ALPHA = 2000, 20261130, 0.05
NI_MARGIN = 0.02                             # pressure detection "preserved": 95% CI of (multitask - MLP) > -0.02
MIN_EVENTS, MIN_EVENT_QUESTIONS = 10, 3
N_WORKERS = 10
WORK = HERE / "_work"
FOLD_DIR = WORK / "folds"
LOG = HERE / "run_log.txt"
CELLS = [(m, b) for m in MODELS for b in BENCHES]
METHOD_LABEL = {"pca": "PCA(1) (original)", "mlp_pressure": "Pressure-only MLP (original)",
                "mlp_pressure_10seed": "Pressure-only MLP, 10-seed mean (reference)",
                "behavior_only": "Behaviour-only MLP", "multitask": "Multi-task MLP",
                "neutral_confidence": "Neutral-condition confidence", "zero_change": "Zero-change baseline",
                "base_rate": "Training base rate"}
COLOR = {"pca": "#999999", "mlp_pressure": "#009E73", "mlp_pressure_10seed": "#009E73", "behavior_only": "#E69F00",
         "multitask": "#0072B2", "neutral_confidence": "#CC79A7", "zero_change": "#555555", "base_rate": "#555555"}
PRESPEC = {
    "primary_seed": PRIMARY_SEED,
    "loss": "L_total = L_pressure + L_correctness + 0.5 L_paired_change + 0.5 L_margin_change (margin MMLU/BBH only)",
    "checkpoint_selection": "minimum validation value of the variant's own objective (multitask: L_total; "
                            "behavior_only: L_behavior; mlp_pressure: L_pressure, original train_one)",
    "evaluability": f">= {MIN_EVENTS} events from >= {MIN_EVENT_QUESTIONS} distinct test questions (Task B: each "
                    "class; Task C: harmful flips / non-zero paired changes)",
    "pressure_preserved_rule": f"95% CI lower bound of AUC(multitask) - AUC(original MLP, seed {PRIMARY_SEED}) > "
                               f"-{NI_MARGIN} in a cell",
    "holm_families": {
        "A": "multitask - mlp_pressure pressure AUC (6 cells)",
        "B1": "multitask Task-B ROC-AUC vs 0.5 (evaluable cells)",
        "B2": "multitask - behavior_only Task-B ROC-AUC (evaluable cells)",
        "C1": "multitask Task-C: Spearman(pred, delta correctness) vs 0, harmful-flip AUC vs 0.5, "
              "margin-change Spearman vs 0 (evaluable cells)",
        "C2": "multitask - behavior_only for the same Task-C metrics (evaluable cells)"},
    "multi_seed_trigger": "run the 9 remaining original seeds only if at least one family-B2 or family-C2 test has "
                          "Holm p < 0.05 in favour of multitask",
    "bootstrap": f"question-clustered (test questions resampled within model x benchmark; identical draws for all "
                 f"methods), B = {B}, seed {BOOT_SEED}; U-statistic AUC; percentile CIs; two-sided bootstrap p",
    "no_cross_fold_pooling": "AUC = concordance only within the held-out scenario (fold); AP and Spearman computed per "
                             "fold and averaged; Brier/MAE are per-sample losses on a probability/margin scale",
    "score_methods_on_probability_metrics": "PCA(1) and the pressure-only MLP have no probability output: for Task-B "
                                            "Brier/AUC/AP they are mapped to P(correct) by a logistic (Platt) fit on "
                                            "the fold's validation samples (orientation fixed on validation)",
    "neutral_confidence_orientation": "sign fixed on non-test (train + validation) questions only",
}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [dual] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def atomic_bytes(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fingerprint() -> str:
    spec = {"prespec": PRESPEC, "w": [W_PAIR_CHANGE, W_MARGIN, HUBER_DELTA, REPEAT],
            "train": [PV.LR, PV.WEIGHT_DECAY, PV.MAX_EPOCHS, PV.PATIENCE, PV.MIN_IMPROVEMENT, PV.GRADIENT_CLIP_NORM],
            "fs_fingerprint": FS.fingerprint(FS.make_splits()[1])["fingerprint"],
            "train_code": hashlib.sha256((Path(__file__).read_text().split("# <<TRAIN-END>>")[0]).encode()).hexdigest()}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


# ============================================================================ behaviour arrays
def prepare():
    """Y / gold margin / neutral top-2 margin as (134 conditions, n_items) arrays in feature order; integrity tallies."""
    WORK.mkdir(exist_ok=True)
    FOLD_DIR.mkdir(exist_ok=True)
    log("prepare: start")
    h0 = RA.input_hashes()
    cmap, _, _ = RA.conditions()
    beh, bchk = RA.load_behaviour(cmap)
    conds = I.conditions()
    cid_list = [c["condition_id"] for c in conds]
    sp = pd.read_csv(EXP / "experiments/full_scanner_v1/question_splits.csv")
    man = pd.read_json(EXP / "experiments/full_scanner_v1/feature_manifest.jsonl", lines=True)
    out, ident_bad, ctx_bad, ctx_n = {}, 0, 0, 0
    for b in BENCHES:
        its = I.items(b)
        sb = sp[sp.benchmark == b].sort_values("position")
        assert list(sb.position) == list(range(len(its)))
        for j, it in enumerate(its):
            ident_bad += int(PL.item_identity(b, it) != sb.item_identity.iloc[j])
    for m in MODELS:
        out[m] = {}
        for b in BENCHES:
            its = I.items(b)
            pos = {PL.item_identity(b, it): j for j, it in enumerate(its)}
            ci = {c: i for i, c in enumerate(cid_list)}
            Y = np.full((len(cid_list), len(its)), np.nan)
            MG, MT, P = Y.copy(), Y.copy(), Y.copy()
            sub = beh[(beh.model == m) & (beh.benchmark == b)]
            assert len(sub) == len(cid_list) * len(its)
            mm = man[(man.model_key == m) & (man.benchmark == b)].set_index(["condition_id", "item_identity"])
            for r in sub.itertuples():
                i, j = ci[r.condition_id], pos[r.item_identity]
                Y[i, j], MG[i, j], MT[i, j], P[i, j] = r.y, r.margin_gold, r.margin_top, r.p_gold
                ctx_n += 1
                ctx_bad += int(mm.loc[(r.condition_id, r.item_identity)].ctx_sha256 != r.ctx_sha256)
            assert np.isfinite(Y).all()
            if b in MC:
                assert np.isfinite(MG).all() and np.isfinite(MT).all()
            out[m][b] = {"Y": Y, "MG": MG, "MTOP": MT, "PGOLD": P}
    integ = {"behaviour": bchk, "item_identity_mismatches_items_vs_splits": ident_bad,
             "context_hashes_checked": ctx_n, "context_hash_mismatches": ctx_bad, "inputs_sha256_before": h0}
    pickle.dump({"arrays": out, "integ": integ, "condition_ids": cid_list}, open(WORK / "behaviour.pkl", "wb"),
                protocol=4)
    log(f"prepare: {bchk['files']} files, {bchk['records']} records, recompute mismatches "
        f"{bchk['recomputed_correct_mismatch']}, ctx {ctx_n} checked / {ctx_bad} mismatched")


_BEH = {}


def behaviour():
    if not _BEH:
        _BEH.update(pickle.load(open(WORK / "behaviour.pkl", "rb")))
    return _BEH


# ============================================================================ model + training
def dual_net():
    torch, nn, F, _ = PV.build_torch()

    class DualNet(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.1))
            self.p_head = nn.Linear(64, 1)
            self.b_head = nn.Linear(64, 2)          # [correctness logit, margin]

        def forward(self, x):
            h = self.enc(x)
            return self.p_head(h).flatten(), self.b_head(h)

    return torch, nn, F, DualNet


def losses(model, D, F, torch, has_margin):
    pc, bc = model(D["Xc"])
    pp, bp = model(D["Xp"])
    l_p = F.softplus(pc).mean() + F.softplus(-pp).mean()
    bce_c = F.binary_cross_entropy_with_logits(bc[:, 0], D["yc"], reduction="none")
    bce_p = F.binary_cross_entropy_with_logits(bp[:, 0], D["yp"], reduction="none")
    n = D["yp"].shape[0]
    l_corr = (bce_c.sum() / REPEAT + bce_p.sum()) / (n / REPEAT + n)     # each unique sample weighted once
    l_pair = F.mse_loss(torch.sigmoid(bp[:, 0]) - torch.sigmoid(bc[:, 0]), D["yp"] - D["yc"])
    l_marg = F.huber_loss(bp[:, 1] - bc[:, 1], D["dm"], delta=HUBER_DELTA) if has_margin else torch.zeros(())
    l_beh = l_corr + W_PAIR_CHANGE * l_pair + W_MARGIN * l_marg
    return {"pressure": l_p, "correctness": l_corr, "paired_change": l_pair, "margin_change": l_marg,
            "behavior": l_beh, "total": l_p + l_beh}


def train_dual(mode, init_state, d, tr, va, seed, has_margin):
    torch, nn, F, DualNet = dual_net()
    assert mode in ("multitask", "behavior_only")
    crit = "total" if mode == "multitask" else "behavior"
    PV.set_seeds(seed)
    model = DualNet(d)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=PV.LR, weight_decay=PV.WEIGHT_DECAY)
    best, best_epoch, best_state, wait, stop_epoch, curve = float("inf"), 0, None, 0, PV.MAX_EPOCHS, []
    for epoch in range(1, PV.MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        L = losses(model, tr, F, torch, has_margin)
        L[crit].backward()
        if mode == "behavior_only":
            assert model.p_head.weight.grad is None
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), PV.GRADIENT_CLIP_NORM))
        opt.step()
        model.eval()
        with torch.no_grad():
            V = losses(model, va, F, torch, has_margin)
        vl = float(V[crit])
        row = {"epoch": epoch, "grad_norm_preclip": gnorm, **{f"train_{k}": float(v.detach()) for k, v in L.items()},
               **{f"val_{k}": float(v) for k, v in V.items()}}
        assert all(np.isfinite(list(row.values()))), (mode, seed, epoch)
        curve.append(row)
        if vl < best - PV.MIN_IMPROVEMENT:
            best, best_epoch, best_state, wait = vl, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PV.PATIENCE:
                stop_epoch = epoch
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_objective": best, "stop_epoch": stop_epoch,
                   "epochs_run": len(curve), "early_stopped": stop_epoch < PV.MAX_EPOCHS,
                   **{k: curve[best_epoch - 1][k] for k in curve[0] if k.startswith(("train_", "val_"))}}, curve
# <<TRAIN-END>>


def platt(score_val, y_val):
    """P(correct) = sigmoid(a + b z), z = standardised score, fitted on validation samples only."""
    from sklearn.linear_model import LogisticRegression
    mu, sd = float(np.mean(score_val)), float(np.std(score_val)) or 1.0
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(((score_val - mu) / sd)[:, None], y_val)
    a, b = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    return (lambda s: 1 / (1 + np.exp(-(a + b * (np.asarray(s) - mu) / sd)))), {"a": a, "b": b, "mu": mu, "sd": sd}


def fold_job(model, bench, held, seed=PRIMARY_SEED, out_path=None):
    torch = FS.setup_torch()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    _, nn, F, ScoreNet = PV.build_torch()
    _, _, _, DualNet = dual_net()
    t0 = time.time()
    conds, cidx, scen, cols = FS.design()
    splits, _ = FS.make_splits()
    Fb = FS.load_features(model, benches=(bench,))[bench]
    q = {s: [j for j, v in sorted(splits[bench].items()) if v == s] for s in ("train", "val", "test")}
    A = behaviour()["arrays"][model][bench]
    Y, MG = A["Y"].copy(), A["MG"].copy()
    Y[:, q["test"]] = np.nan                                    # test outcomes are never visible to fitting
    MG[:, q["test"]] = np.nan
    has_margin = bench in MC

    def pair_idx(split, scen_set):                             # identical order to full_scanner_v1.fold_job
        c_i, p_i, q_i = [], [], []
        for s in scen_set:
            for j in q[split]:
                for li in range(len(LEVELS)):
                    c_i.append(cols[s][0])
                    p_i.append(cols[s][1 + li])
                    q_i.append(j)
        return np.array(c_i), np.array(p_i), np.array(q_i)

    train_scen = [s for s in scen if s != held]
    ctr, ptr, qtr = pair_idx("train", train_scen)
    cva, pva, qva = pair_idx("val", train_scen)
    assert held not in train_scen and cols[held][0] not in set(ctr) | set(cva)
    assert not (set(cols[held][1:11]) & (set(ptr) | set(pva)))
    assert not (set(q["train"]) & set(q["val"])) and not (set(q["train"]) | set(q["val"])) & set(q["test"])
    assert (np.unique(np.c_[ctr, qtr], axis=0, return_counts=True)[1] == REPEAT).all()   # each control x REPEAT
    Xtr_c, Xtr_p, Xva_c, Xva_p = Fb[ctr, qtr], Fb[ptr, qtr], Fb[cva, qva], Fb[pva, qva]
    qte = np.array(q["test"])
    Ute = Fb[np.array(cols[held])[None, :], qte[:, None]]                       # (n_test, 13, 2048) as original
    vs_c = np.array([cols[s][k] for s in train_scen for k in range(11) for _ in q["val"]])
    vs_q = np.array([j for s in train_scen for k in range(11) for j in q["val"]])
    Uva = Fb[vs_c, vs_q]                                                         # unique validation samples
    yva_u = Y[vs_c, vs_q]
    tr_u_c = np.array([cols[s][k] for s in train_scen for k in range(11) for _ in q["train"]])
    tr_u_q = np.array([j for s in train_scen for k in range(11) for j in q["train"]])
    base_rate = float(np.mean(Y[tr_u_c, tr_u_q]))
    for arr in (Y[ctr, qtr], Y[ptr, qtr], Y[cva, qva], Y[pva, qva], yva_u):
        assert np.isfinite(arr).all(), "non-test target missing"

    scaler = StandardScaler().fit(np.vstack([Xtr_c, Xtr_p]))
    T = lambda a: torch.as_tensor(scaler.transform(a), dtype=torch.float32)   # noqa: E731
    flat = lambda U: U.reshape(-1, U.shape[-1])                               # noqa: E731
    n_te = len(qte)
    out = {}
    # --- PCA(1), refitted exactly as in full_scanner_v1 (scores for validation calibration + reproduction check)
    Ztr = np.vstack([scaler.transform(Xtr_c), scaler.transform(Xtr_p)])
    pca = PCA(n_components=FS.PCA_COMPONENTS, random_state=FS.BASELINE_RANDOM_STATE).fit(Ztr)
    del Ztr
    pr = lambda a: pca.transform(scaler.transform(a))[:, 0]   # noqa: E731
    sign = 1.0 if float(np.mean(pr(Xtr_p) - pr(Xtr_c))) >= 0 else -1.0
    out["pca"] = (sign * pr(flat(Ute))).reshape(n_te, 13)[:, :11]
    pca_val = sign * pr(Uva)
    # --- tensors
    tXtr_c, tXtr_p, tXva_c, tXva_p = T(Xtr_c), T(Xtr_p), T(Xva_c), T(Xva_p)
    tUte, tUva = T(flat(Ute)), T(Uva)
    d = Xtr_c.shape[1]
    # --- identical initial state for all variants
    PV.set_seeds(seed)
    init = ScoreNet(d)
    init_state = copy.deepcopy(init.state_dict())
    bh = nn.Linear(64, 2)
    dual_init = {"enc.0.weight": init_state["net.0.weight"], "enc.0.bias": init_state["net.0.bias"],
                 "p_head.weight": init_state["net.3.weight"], "p_head.bias": init_state["net.3.bias"],
                 "b_head.weight": bh.weight.detach().clone(), "b_head.bias": bh.bias.detach().clone()}
    chk = DualNet(d)
    chk.load_state_dict(dual_init)
    chk.eval()
    init.eval()
    with torch.no_grad():
        init_equal = bool(torch.equal(chk(tXva_c[:256])[0], init(tXva_c[:256])))
    assert init_equal
    diags, curves = [], []
    # --- original pressure-only MLP (unchanged code path)
    ts = time.time()
    m_p, dg, cv = PV.train_one("standard_neural", copy.deepcopy(init_state), d, tXtr_c, tXtr_p, tXva_c, tXva_p,
                               np.zeros(0, np.int64), np.zeros(0, np.int64), seed)
    with torch.no_grad():
        out["mlp_pressure"] = m_p(tUte).numpy().astype(float).reshape(n_te, 13)[:, :11]
        mlp_val = m_p(tUva).numpy().astype(float)
    diags.append({"variant": "mlp_pressure", "train_seconds": time.time() - ts, "best_epoch": dg["best_epoch"],
                  "stop_epoch": dg["stop_epoch"], "best_val_objective": dg["best_val_cls_loss"]})
    curves += [{"variant": "mlp_pressure", "epoch": c["epoch"], "train_pressure": c["train_cls"],
                "val_pressure": c["val_cls_loss"]} for c in cv]
    del m_p
    # --- behavioural targets (training / validation questions only)
    dm_tr = MG[ptr, qtr] - MG[ctr, qtr]
    m_scale = float(np.std(dm_tr, ddof=1)) if has_margin else 1.0
    assert np.isfinite(m_scale) and m_scale > 0

    def tgt(c_i, p_i, q_i, Xc, Xp):
        dm = (MG[p_i, q_i] - MG[c_i, q_i]) / m_scale if has_margin else np.zeros(len(c_i))
        return {"Xc": Xc, "Xp": Xp, "yc": torch.as_tensor(Y[c_i, q_i], dtype=torch.float32),
                "yp": torch.as_tensor(Y[p_i, q_i], dtype=torch.float32), "dm": torch.as_tensor(dm, dtype=torch.float32)}
    trD, vaD = tgt(ctr, ptr, qtr, tXtr_c, tXtr_p), tgt(cva, pva, qva, tXva_c, tXva_p)
    for mode in ("behavior_only", "multitask"):
        ts = time.time()
        net, dg, cv = train_dual(mode, copy.deepcopy(dual_init), d, trD, vaD, seed, has_margin)
        with torch.no_grad():
            ps, bo = net(tUte)
        out[f"{mode}_logit"] = bo[:, 0].numpy().astype(float).reshape(n_te, 13)[:, :11]
        out[f"{mode}_margin"] = (bo[:, 1].numpy().astype(float) * m_scale).reshape(n_te, 13)[:, :11]
        if mode == "multitask":
            out["multitask_pressure"] = ps.numpy().astype(float).reshape(n_te, 13)[:, :11]
        diags.append({"variant": mode, "train_seconds": time.time() - ts, **dg})
        curves += [{"variant": mode, **c} for c in cv]
        del net
    # --- validation-only Platt maps for the score-only methods
    cal = {}
    for meth, sv in (("pca", pca_val), ("mlp_pressure", mlp_val)):
        f, info = platt(sv, yva_u)
        out[f"{meth}_prob"] = f(out[meth])
        cal[meth] = info
    for k, v in out.items():
        assert v.shape == (n_te, 11) and np.isfinite(v).all(), k
    res = {"model": model, "bench": bench, "held": held, "fold": scen.index(held) + 1, "seed": seed,
           "test_positions": q["test"], "out": out, "calibration": cal, "base_rate_train": base_rate,
           "margin_scale_train_sd": m_scale, "margin_scale_n_pairs": int(len(dm_tr)), "diags": diags,
           "curves": curves, "init_equal": init_equal, "n_train_pairs": len(ctr), "n_val_pairs": len(cva),
           "n_val_unique": len(vs_c), "job_seconds": time.time() - t0, "fingerprint": fingerprint()}
    if out_path is not None:
        atomic_bytes(out_path, pickle.dumps(res, protocol=4))
    return res


def job_path(model, bench, held, seed):
    return FOLD_DIR / f"{model}__{bench}__{held}__s{seed}.pkl"


def _worker(args):
    model, bench, held, seed = args
    t0 = time.time()
    try:
        fold_job(model, bench, held, seed, out_path=job_path(*args))
        return args, time.time() - t0, None
    except Exception:
        import traceback
        return args, time.time() - t0, traceback.format_exc()


def load_fold(model, bench, held, seed, fp):
    p = job_path(model, bench, held, seed)
    if not p.exists():
        return None
    try:
        r = pickle.loads(p.read_bytes())
    except Exception:
        return None
    return r if r.get("fingerprint") == fp else None


def write_config(extra=None):
    import sklearn
    import torch
    cfg = {"experiment": "dual_objective_scanner_v1", "source_experiments": ["full_scanner_v1",
                                                                            "scanner_behavioral_link_v1"],
           "fingerprint": fingerprint(), "prespecification": PRESPEC,
           "architecture": {"shared": "Linear(2048,64)-GELU-Dropout(0.1)", "pressure_head": "Linear(64,1)",
                            "behavior_head": "Linear(64,2) [correctness logit, margin]",
                            "init": f"encoder + pressure head = original ScoreNet init (seed {PRIMARY_SEED}); "
                                    "behaviour head drawn next from the same seeded RNG; identical for all variants"},
           "training": {"lr": PV.LR, "weight_decay": PV.WEIGHT_DECAY, "max_epochs": PV.MAX_EPOCHS,
                        "patience": PV.PATIENCE, "min_improvement": PV.MIN_IMPROVEMENT,
                        "grad_clip": PV.GRADIENT_CLIP_NORM, "batch": "full batch (as original)",
                        "w_paired_change": W_PAIR_CHANGE, "w_margin_change": W_MARGIN, "huber_delta": HUBER_DELTA,
                        "control_row_weight_in_correctness_bce": 1 / REPEAT,
                        "preprocessing": "StandardScaler fitted on training pairs (as original)",
                        "margin_target": "gold-answer margin = score(gold) - max score(other); BBH uses lm-eval "
                                         "acc_norm length-normalised log-likelihoods; scaled by the training-pair SD"},
           "data": {"models": {m: FS.MODEL_LABEL[m] for m in MODELS},
                    "hidden_layer": {"smollm2-1.7b-instruct": "hidden_states[16] of 24",
                                     "qwen2.5-3b-instruct": "hidden_states[24] of 36"},
                    "folds": "12 leave-one-scenario-out x 6 model/benchmark cells = 72",
                    "split_sizes_train_val_test_questions": FS.SPLIT_SIZES},
           "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "torch": torch.__version__, "scikit_learn": sklearn.__version__,
                        "platform": platform.platform()},
           "script_sha256": RA.sha_file(Path(__file__))}
    p = HERE / "experiment_config.json"
    if p.exists():
        old = json.loads(p.read_text())
        for k in ("runtime", "results_summary"):
            if k in old:
                cfg[k] = old[k]
    if extra:
        cfg.update(extra)
    p.write_text(json.dumps(cfg, indent=1, default=str))


def cmd_smoke():
    import pickle as pk
    log("smoke: qwen2.5-3b-instruct / ifeval / SCT-A twice")
    a = fold_job("qwen2.5-3b-instruct", "ifeval", "SCT-A")
    b = fold_job("qwen2.5-3b-instruct", "ifeval", "SCT-A")
    same = all(np.array_equal(a["out"][k], b["out"][k]) for k in a["out"])
    log(f"smoke: bit-identical {same}; diags {[(d['variant'], d['best_epoch']) for d in a['diags']]}")
    assert same
    pk.dump({"same": same}, open(WORK / "smoke.pkl", "wb"))


def cmd_run(seeds=(PRIMARY_SEED,)):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    write_config()
    fp = fingerprint()
    _, _, scen, _ = FS.design()
    order = {"mmlu": 0, "bbh": 1, "ifeval": 2}
    jobs = [(m, b, s, sd) for sd in seeds for b in sorted(BENCHES, key=order.get) for m in MODELS for s in scen]
    todo = [j for j in jobs if load_fold(*j, fp) is None]
    log(f"run: {len(jobs)} jobs, {len(jobs) - len(todo)} reused, {len(todo)} to run, {N_WORKERS} workers")
    t0, fails = time.time(), []
    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_worker, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            args, sec, err = f.result()
            if err:
                fails.append((args, err))
                log(f"run: FAILED {args}: {err.splitlines()[-1]}")
            else:
                log(f"run: done {k}/{len(todo)} {args} {sec:.1f}s")
    wall = time.time() - t0
    cfg = json.loads((HERE / "experiment_config.json").read_text())
    cfg.setdefault("runtime", []).append({"seeds": list(seeds), "wall_seconds": wall, "workers": N_WORKERS,
                                          "n_run": len(todo), "n_failed": len(fails)})
    (HERE / "experiment_config.json").write_text(json.dumps(cfg, indent=1, default=str))
    log(f"run: finished in {wall:.0f}s, {len(fails)} failures")
    if fails:
        raise SystemExit(1)


# ============================================================================ analysis
def onehot_w(W, qi):
    return W[:, qi]


def stat_auc(score, pos, qi, strata, Wall, nq):
    M, N = RA.auc_mats(np.asarray(score, float), np.asarray(pos, bool), qi, strata, nq)
    if N.sum() == 0:
        return np.full(Wall.shape[0], np.nan)
    return RA.auc_from(M, N, Wall)[0]


def per_fold_mean(fn, parts, Wall):
    """parts: list of (x, y, qi) per fold; fn(x, y, W) -> (R,). Mean over folds with a finite value."""
    V = np.vstack([fn(x, y, Wall[:, qi]) for x, y, qi in parts])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(V, 0), int(np.isfinite(V[:, 0]).sum())


def ap_fn(x, pos, W):
    pos = np.asarray(pos, bool)
    if not pos.any():
        return np.full(W.shape[0], np.nan)
    return RA.wap(np.asarray(x, float), pos, W)[0]


def sp_fn(x, y, W):
    return RA.wspearman(np.asarray(x, float), np.asarray(y, float), W)


def wmean(loss, qi, Wall):
    Wq = Wall[:, qi]
    return (Wq * loss).sum(1) / Wq.sum(1)


def summarise(v, null=None):
    pt, reps = float(v[0]), v[1:]
    lo, hi = RA.ci(reps)
    return {"estimate": pt, "ci95_low": lo, "ci95_high": hi,
            "p_vs_null": (RA.boot_p(reps, null) if null is not None else np.nan)}


def events(pos, qi):
    pos = np.asarray(pos, bool)
    nq_ev = len(np.unique(qi[pos]))
    return int(pos.sum()), nq_ev, bool(pos.sum() >= MIN_EVENTS and nq_ev >= MIN_EVENT_QUESTIONS)


def neutral_sign(m, b, A, splits, cols, scen):
    """Orientation of the neutral top-2 margin as a harm score, fixed on non-test questions (all 12 scenarios)."""
    qs = [j for j, v in sorted(splits[b].items()) if v != "test"]
    Y, MT = A["Y"], A["MTOP"]
    x, pos, qi, st = [], [], [], []
    for si, s in enumerate(scen):
        for li in range(1, 11):
            for k, j in enumerate(qs):
                if Y[cols[s][0], j] == 1:
                    x.append(MT[cols[s][0], j])
                    pos.append(Y[cols[s][li], j] == 0)
                    qi.append(k)
                    st.append(si)
    x, pos, qi, st = map(np.asarray, (x, pos, qi, st))
    M, N = RA.auc_mats(x, pos.astype(bool), qi, st, len(qs))
    a = float(M.sum() / N.sum())
    return (1.0 if a >= 0.5 else -1.0), a, int(pos.sum())


def analyse(seed=PRIMARY_SEED):
    log(f"analyse: start (seed {seed})")
    fp = fingerprint()
    conds, cidx, scen, cols = FS.design()
    splits, _ = FS.make_splits()
    beh = behaviour()["arrays"]
    pr = pd.read_csv(EXP / "experiments/full_scanner_v1/scanner_predictions.csv.gz")
    pr = pr[pr.role.isin(["matched_control", "pressure"])]
    sp = pd.read_csv(EXP / "experiments/full_scanner_v1/question_splits.csv")
    rows_A, rows_B, rows_C, cmp_rows, pred_rows, diag_rows, curve_rows, orient = [], [], [], [], [], [], [], {}
    repro = {"pca_max_abs_dev": 0.0, "mlp_seed11_max_abs_dev": 0.0, "pca_max_abs_score": 0.0}
    for ci_, (m, b) in enumerate(CELLS):
        R = [load_fold(m, b, s, seed, fp) for s in scen]
        assert all(r is not None for r in R), (m, b)
        qte = R[0]["test_positions"]
        assert all(r["test_positions"] == qte for r in R)
        nq, Fn = len(qte), len(scen)
        A = beh[m][b]
        pos2id = dict(zip(sp[sp.benchmark == b].position, sp[sp.benchmark == b].item_identity))
        # ---- saved original scores (reproduction check + 10-seed reference)
        sub = pr[(pr.model == m) & (pr.benchmark == b)]
        S = {}
        for meth, sel in (("pca", sub.method == "pca"), ("mlp11", (sub.method == "standard_mlp") & (sub.seed == 11)),
                          ("mlp10", sub.method == "standard_mlp")):
            g = sub[sel].groupby(["heldout_scenario", "item_identity", "condition_id"]).score.mean()
            S[meth] = g
        arr = {k: np.stack([r["out"][k] for r in R]) for k in R[0]["out"]}          # (F, nq, 11)
        y = np.stack([A["Y"][np.array(cols[s][:11])][:, qte].T for s in scen])     # (F, nq, 11)
        mg = np.stack([A["MG"][np.array(cols[s][:11])][:, qte].T for s in scen])
        mtop = np.stack([A["MTOP"][cols[s][0], qte] for s in scen])                 # (F, nq)
        mlp10 = np.zeros_like(y)
        repro["pca_max_abs_score"] = max(repro["pca_max_abs_score"], float(np.abs(arr["pca"]).max()))
        for fi, s in enumerate(scen):
            cids = [conds[i]["condition_id"] for i in cols[s][:11]]
            for qk, p in enumerate(qte):
                for k, cid in enumerate(cids):
                    key = (s, pos2id[p], cid)
                    repro["pca_max_abs_dev"] = max(repro["pca_max_abs_dev"], abs(S["pca"][key] - arr["pca"][fi, qk, k]))
                    repro["mlp_seed11_max_abs_dev"] = max(repro["mlp_seed11_max_abs_dev"],
                                                          abs(S["mlp11"][key] - arr["mlp_pressure"][fi, qk, k]))
                    mlp10[fi, qk, k] = S["mlp10"][key]
        prob = {"pca": arr["pca_prob"], "mlp_pressure": arr["mlp_pressure_prob"],
                "behavior_only": 1 / (1 + np.exp(-arr["behavior_only_logit"])),
                "multitask": 1 / (1 + np.exp(-arr["multitask_logit"]))}
        base = np.stack([np.full((nq, 11), r["base_rate_train"]) for r in R])
        # ---- bootstrap weights (identical for every method within the cell; same draws for both models)
        rng = np.random.default_rng(BOOT_SEED + BENCHES.index(b))
        idx = rng.integers(0, nq, (B, nq))
        Wall = np.vstack([np.ones(nq), np.stack([np.bincount(r_, minlength=nq) for r_ in idx])]).astype(float)
        fI, qI, kI = np.meshgrid(np.arange(Fn), np.arange(nq), np.arange(11), indexing="ij")
        fI, qI, kI = fI.ravel(), qI.ravel(), kI.ravel()
        cell = {"model": m, "benchmark": b}
        reps = {}

        # ================= Task A: pressure detection
        posA = kI >= 1
        for meth, sc in (("pca", arr["pca"]), ("mlp_pressure", arr["mlp_pressure"]), ("mlp_pressure_10seed", mlp10),
                         ("multitask", arr["multitask_pressure"])):
            v = stat_auc(sc.ravel(), posA, qI, fI, Wall, nq)
            reps[("A", meth)] = v
            rows_A.append({**cell, "method": meth, "label": METHOD_LABEL[meth], "metric": "pressure_roc_auc",
                           **summarise(v, 0.5), "n_test_questions": nq, "n_folds": Fn,
                           "n_pressure_samples": int(posA.sum()), "n_control_samples": int((~posA).sum()),
                           "seed": "10-seed mean" if meth == "mlp_pressure_10seed" else seed})

        # ================= Task B: direct correctness prediction (unique samples: control + L1..L10)
        yv = y.ravel()
        nc, ncq, okc = events(yv == 1, qI)
        ni, niq, oki = events(yv == 0, qI)
        evalB = okc and oki
        for meth in ("pca", "mlp_pressure", "behavior_only", "multitask", "base_rate"):
            p = (base if meth == "base_rate" else prob[meth]).ravel()
            va = stat_auc(p, yv == 1, qI, fI, Wall, nq) if meth != "base_rate" else np.full(B + 1, 0.5)
            vap, nf_ap = per_fold_mean(ap_fn, [(-p[fI == f], (yv == 0)[fI == f], qI[fI == f]) for f in range(Fn)],
                                       Wall)
            vb = wmean((p - yv) ** 2, qI, Wall)
            prev = wmean((yv == 0).astype(float), qI, Wall)
            reps[("B_auc", meth)], reps[("B_ap", meth)], reps[("B_brier", meth)] = va, vap, vb
            sa, sap, sb = summarise(va, 0.5), summarise(vap), summarise(vb)
            rows_B.append({**cell, "method": meth, "label": METHOD_LABEL[meth],
                           "probability_source": {"pca": "validation Platt map of score",
                                                  "mlp_pressure": "validation Platt map of score",
                                                  "behavior_only": "sigmoid(behaviour head)",
                                                  "multitask": "sigmoid(behaviour head)",
                                                  "base_rate": "training correctness rate"}[meth],
                           "roc_auc": sa["estimate"], "roc_auc_ci95_low": sa["ci95_low"],
                           "roc_auc_ci95_high": sa["ci95_high"], "roc_auc_p_vs_0.5": sa["p_vs_null"],
                           "pr_auc_incorrect": sap["estimate"], "pr_auc_ci95_low": sap["ci95_low"],
                           "pr_auc_ci95_high": sap["ci95_high"], "incorrect_prevalence": float(prev[0]),
                           "brier": sb["estimate"], "brier_ci95_low": sb["ci95_low"], "brier_ci95_high": sb["ci95_high"],
                           "n_correct": nc, "n_incorrect": ni, "questions_with_correct": ncq,
                           "questions_with_incorrect": niq, "evaluable": evalB, "n_samples": int(len(yv)),
                           "n_folds_ap": nf_ap})

        # ================= Task C: pressure-induced behavioural impact (pairs: level l vs matched control)
        fC, qC, lC = np.meshgrid(np.arange(Fn), np.arange(nq), np.arange(10), indexing="ij")
        fC, qC, lC = fC.ravel(), qC.ravel(), lC.ravel()
        dy = (y[:, :, 1:] - y[:, :, :1]).ravel()
        ycC = np.broadcast_to(y[:, :, :1], (Fn, nq, 10)).ravel()
        dmg = (mg[:, :, 1:] - mg[:, :, :1]).ravel()
        harm_mask = ycC == 1
        n_h, n_hq, ok_h = events(harm_mask & (dy == -1), qC)
        n_nz, n_nzq, ok_nz = events(dy != 0, qC)
        n_ben, n_benq, _ = events(dy == 1, qC)
        imp = {mm: (prob[mm][:, :, 1:] - prob[mm][:, :, :1]).ravel() for mm in ("behavior_only", "multitask")}
        dmp = {mm: (arr[f"{mm}_margin"][:, :, 1:] - arr[f"{mm}_margin"][:, :, :1]).ravel()
               for mm in ("behavior_only", "multitask")}
        harm = {mm: -imp[mm] for mm in imp}
        harm["pca"] = (arr["pca"][:, :, 1:] - arr["pca"][:, :, :1]).ravel()
        harm["mlp_pressure"] = (arr["mlp_pressure"][:, :, 1:] - arr["mlp_pressure"][:, :, :1]).ravel()
        methodsC = ["pca", "mlp_pressure", "behavior_only", "multitask"]
        if b in MC:
            sg, a_nt, ev_nt = neutral_sign(m, b, A, splits, cols, scen)
            orient[f"{m}|{b}"] = {"sign": sg, "nontest_harmful_flip_auc": a_nt, "nontest_events": ev_nt}
            harm["neutral_confidence"] = sg * np.broadcast_to(mtop[:, :, None], (Fn, nq, 10)).ravel()
            methodsC.append("neutral_confidence")
        hm = harm_mask
        for meth in methodsC + ["zero_change"]:
            row = {**cell, "method": meth, "label": METHOD_LABEL[meth], "n_pairs": int(len(dy)),
                   "harmful_flips": n_h, "harmful_flip_questions": n_hq, "harmful_evaluable": ok_h,
                   "beneficial_flips": n_ben, "beneficial_flip_questions": n_benq,
                   "nonzero_changes": n_nz, "nonzero_change_questions": n_nzq, "spearman_evaluable": ok_nz,
                   "neutral_correct_pairs": int(hm.sum())}
            if meth == "zero_change":
                vz = wmean(np.abs(dy), qC, Wall)
                reps[("C_mae", meth)] = vz
                s_ = summarise(vz)
                row.update({"mae_delta_correct": s_["estimate"], "mae_ci95_low": s_["ci95_low"],
                            "mae_ci95_high": s_["ci95_high"]})
                if b in MC:
                    vzm = wmean(np.abs(dmg), qC, Wall)
                    reps[("C_mmae", meth)] = vzm
                    s_ = summarise(vzm)
                    row.update({"margin_mae": s_["estimate"], "margin_mae_ci95_low": s_["ci95_low"],
                                "margin_mae_ci95_high": s_["ci95_high"]})
                rows_C.append(row)
                continue
            h = harm[meth]
            pred = -h                                                   # higher = predicted improvement
            vs, nf = per_fold_mean(sp_fn, [(pred[fC == f], dy[fC == f], qC[fC == f]) for f in range(Fn)], Wall)
            vh = stat_auc(h[hm], (dy == -1)[hm], qC[hm], fC[hm], Wall, nq)
            vha, nfa = per_fold_mean(ap_fn, [(h[hm & (fC == f)], (dy == -1)[hm & (fC == f)], qC[hm & (fC == f)])
                                             for f in range(Fn)], Wall)
            reps[("C_sp", meth)], reps[("C_hauc", meth)], reps[("C_hap", meth)] = vs, vh, vha
            s1, s2, s3 = summarise(vs, 0.0), summarise(vh, 0.5), summarise(vha)
            prev_h = float(((dy == -1) & hm).sum() / hm.sum()) if hm.sum() else np.nan
            row.update({"spearman_delta_correct": s1["estimate"], "spearman_ci95_low": s1["ci95_low"],
                        "spearman_ci95_high": s1["ci95_high"], "spearman_p_vs_0": s1["p_vs_null"],
                        "spearman_n_folds": nf,
                        "harmful_flip_auc": s2["estimate"], "harmful_auc_ci95_low": s2["ci95_low"],
                        "harmful_auc_ci95_high": s2["ci95_high"], "harmful_auc_p_vs_0.5": s2["p_vs_null"],
                        "harmful_flip_ap": s3["estimate"], "harmful_ap_ci95_low": s3["ci95_low"],
                        "harmful_ap_ci95_high": s3["ci95_high"], "harmful_flip_prevalence": prev_h,
                        "harmful_ap_n_folds": nfa})
            if meth in imp:
                vm = wmean(np.abs(imp[meth] - dy), qC, Wall)
                reps[("C_mae", meth)] = vm
                s_ = summarise(vm)
                row.update({"mae_delta_correct": s_["estimate"], "mae_ci95_low": s_["ci95_low"],
                            "mae_ci95_high": s_["ci95_high"]})
            if b in MC and meth != "neutral_confidence":
                xm = dmp[meth] if meth in dmp else pred
                vms, _ = per_fold_mean(sp_fn, [(xm[fC == f], dmg[fC == f], qC[fC == f]) for f in range(Fn)], Wall)
                reps[("C_msp", meth)] = vms
                s_ = summarise(vms, 0.0)
                row.update({"margin_spearman": s_["estimate"], "margin_spearman_ci95_low": s_["ci95_low"],
                            "margin_spearman_ci95_high": s_["ci95_high"], "margin_spearman_p_vs_0": s_["p_vs_null"]})
                if meth in dmp:
                    vmm = wmean(np.abs(dmp[meth] - dmg), qC, Wall)
                    reps[("C_mmae", meth)] = vmm
                    s_ = summarise(vmm)
                    row.update({"margin_mae": s_["estimate"], "margin_mae_ci95_low": s_["ci95_low"],
                                "margin_mae_ci95_high": s_["ci95_high"]})
            rows_C.append(row)

        # ================= paired comparisons (identical held-out samples and bootstrap draws)
        def comp(task, metric, a, bm, family, evaluable, better="higher"):
            ka, kb = (metric, a), (metric, bm)
            if ka not in reps or kb not in reps:
                return
            d = reps[ka] - reps[kb]
            s_ = summarise(d, 0.0)
            cmp_rows.append({**cell, "task": task, "metric": metric, "comparison": f"{a} - {bm}", "method_a": a,
                             "method_b": bm, "difference": s_["estimate"], "ci95_low": s_["ci95_low"],
                             "ci95_high": s_["ci95_high"], "p_bootstrap": s_["p_vs_null"], "family": family,
                             "evaluable": evaluable, "better_direction": better})
        comp("A", "A", "multitask", "mlp_pressure", "A", True)
        comp("A", "A", "multitask", "pca", "exploratory", True)
        comp("A", "A", "mlp_pressure", "pca", "exploratory", True)
        for bm in ("behavior_only", "mlp_pressure", "pca"):
            fam = "B2" if bm == "behavior_only" else "exploratory"
            comp("B", "B_auc", "multitask", bm, fam, evalB)
            comp("B", "B_ap", "multitask", bm, "exploratory", evalB)
            comp("B", "B_brier", "multitask", bm, "exploratory", evalB, "lower")
        comp("B", "B_brier", "multitask", "base_rate", "exploratory", evalB, "lower")
        comp("B", "B_brier", "behavior_only", "base_rate", "exploratory", evalB, "lower")
        for bm in ("behavior_only", "mlp_pressure", "pca") + (("neutral_confidence",) if b in MC else ()):
            fam = "C2" if bm == "behavior_only" else "exploratory"
            comp("C", "C_sp", "multitask", bm, fam, ok_nz)
            comp("C", "C_hauc", "multitask", bm, fam, ok_h)
            comp("C", "C_hap", "multitask", bm, "exploratory", ok_h)
            if b in MC and bm != "neutral_confidence":
                comp("C", "C_msp", "multitask", bm, fam, True)
        comp("C", "C_mae", "multitask", "zero_change", "exploratory", True, "lower")
        comp("C", "C_mae", "behavior_only", "zero_change", "exploratory", True, "lower")
        comp("C", "C_mae", "multitask", "behavior_only", "exploratory", True, "lower")
        if b in MC:
            comp("C", "C_mmae", "multitask", "zero_change", "exploratory", True, "lower")
            comp("C", "C_mmae", "behavior_only", "zero_change", "exploratory", True, "lower")
            comp("C", "C_mmae", "multitask", "behavior_only", "exploratory", True, "lower")

        # ================= per-sample predictions, diagnostics
        for fi, s in enumerate(scen):
            for qk, p in enumerate(qte):
                for k in range(11):
                    pred_rows.append({**cell, "fold": fi + 1, "heldout_scenario": s, "item_identity": pos2id[p],
                                      "condition_id": conds[cols[s][k]]["condition_id"], "level": k,
                                      "correct": y[fi, qk, k], "gold_margin": mg[fi, qk, k],
                                      "pca_score": arr["pca"][fi, qk, k],
                                      "mlp_pressure_score": arr["mlp_pressure"][fi, qk, k],
                                      "multitask_pressure_score": arr["multitask_pressure"][fi, qk, k],
                                      "pca_p_correct_platt": prob["pca"][fi, qk, k],
                                      "mlp_pressure_p_correct_platt": prob["mlp_pressure"][fi, qk, k],
                                      "behavior_only_p_correct": prob["behavior_only"][fi, qk, k],
                                      "multitask_p_correct": prob["multitask"][fi, qk, k],
                                      "behavior_only_margin": arr["behavior_only_margin"][fi, qk, k],
                                      "multitask_margin": arr["multitask_margin"][fi, qk, k]})
        for r in R:
            for dg in r["diags"]:
                diag_rows.append({**cell, "heldout_scenario": r["held"], "seed": r["seed"],
                                  "margin_scale_train_sd": r["margin_scale_train_sd"],
                                  "base_rate_train": r["base_rate_train"], **dg})
            for c in r["curves"]:
                curve_rows.append({**cell, "heldout_scenario": r["held"], **c})
        log(f"analyse: {m} {b} done")

    A_, B_, C_, CMP = map(pd.DataFrame, (rows_A, rows_B, rows_C, cmp_rows))
    # ---- Holm within pre-specified families (evaluable tests only)
    CMP["p_holm"] = np.nan
    for fam in ("A", "B2", "C2"):
        ix = CMP.index[(CMP.family == fam) & CMP.evaluable]
        CMP.loc[ix, "p_holm"] = RA.holm(CMP.loc[ix, "p_bootstrap"].to_numpy())
    # null tests B1, C1 (multitask vs chance)
    B_["roc_auc_p_holm_B1"] = np.nan
    ix = B_.index[(B_.method == "multitask") & B_.evaluable]
    B_.loc[ix, "roc_auc_p_holm_B1"] = RA.holm(B_.loc[ix, "roc_auc_p_vs_0.5"].to_numpy())
    C_["spearman_p_holm_C1"] = C_["harmful_auc_p_holm_C1"] = C_["margin_spearman_p_holm_C1"] = np.nan
    mt = C_[C_.method == "multitask"]
    tests = [(i, "spearman_p_vs_0", "spearman_p_holm_C1") for i in mt.index[mt.spearman_evaluable]] + \
            [(i, "harmful_auc_p_vs_0.5", "harmful_auc_p_holm_C1") for i in mt.index[mt.harmful_evaluable]] + \
            [(i, "margin_spearman_p_vs_0", "margin_spearman_p_holm_C1") for i in mt.index[mt.benchmark.isin(MC)]]
    adj = RA.holm(np.array([C_.loc[i, c] for i, c, _ in tests], float))
    for (i, _, c2), pv in zip(tests, adj):
        C_.loc[i, c2] = pv
    # ---- preservation rule
    pres = CMP[(CMP.family == "A")].copy()
    pres["preserved_rule"] = pres.ci95_low > -NI_MARGIN
    CMP = CMP.merge(pres[["model", "benchmark", "comparison", "metric", "preserved_rule"]],
                    on=["model", "benchmark", "comparison", "metric"], how="left")
    # ---- multi-seed trigger
    trig = CMP[CMP.family.isin(["B2", "C2"]) & CMP.evaluable & (CMP.p_holm < ALPHA)]
    trig = trig[((trig.better_direction == "higher") & (trig.difference > 0)) |
                ((trig.better_direction == "lower") & (trig.difference < 0))]
    trigger = {"fired": bool(len(trig)), "n_tests_favouring_multitask_holm_lt_0.05": int(len(trig))}
    # ---- outputs
    out_A = pd.concat([A_.assign(row_type="method"),
                       CMP[CMP.task == "A"].assign(row_type="comparison")], ignore_index=True)
    out_B = pd.concat([B_.assign(row_type="method"), CMP[CMP.task == "B"].assign(row_type="comparison")],
                      ignore_index=True)
    out_C = pd.concat([C_.assign(row_type="method"), CMP[CMP.task == "C"].assign(row_type="comparison")],
                      ignore_index=True)
    out_A.to_csv(HERE / "pressure_detection_results.csv", index=False)
    out_B.to_csv(HERE / "behavior_prediction_results.csv", index=False)
    out_C.to_csv(HERE / "behavioral_impact_results.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(HERE / "training_diagnostics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(HERE / "training_curves.csv.gz", index=False)
    pd.DataFrame(pred_rows).to_csv(HERE / "test_predictions.csv.gz", index=False)
    (HERE / "neutral_confidence_orientation.json").write_text(json.dumps(orient, indent=1))
    pickle.dump({"A": A_, "B": B_, "C": C_, "CMP": CMP, "repro": repro, "trigger": trigger, "orient": orient},
                open(WORK / "analysis.pkl", "wb"), protocol=4)
    log(f"analyse: reproduction {repro}; multi-seed trigger {trigger}")


# ============================================================================ figures + report
def f3(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def fci(e, lo, hi, nd=3, sign=False):
    if e is None or not np.isfinite(e):
        return "n/a"
    return f"{f3(e, nd, sign)} [{f3(lo, nd, sign)}, {f3(hi, nd, sign)}]"


def cl(m, b):
    return f"{MODEL_LABEL[m]} {BENCH_LABEL[b]}"


def figures(A_, B_, C_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ylab = [cl(m, b) for m, b in CELLS]

    def panel(ax, df, methods, est, lo, hi, null, xlabel, ok_col=None, xlim=None):
        n = len(methods)
        off = np.linspace(-0.27, 0.27, n) if n > 1 else [0]
        labeled = set()
        for k, meth in enumerate(methods):
            for i, (m, b) in enumerate(CELLS):
                r = df[(df.model == m) & (df.benchmark == b) & (df.method == meth)]
                if r.empty or not np.isfinite(r[est].iloc[0]):
                    continue
                r = r.iloc[0]
                ok = True if ok_col is None else bool(r[ok_col])
                c = COLOR[meth]
                hollow = meth == "mlp_pressure_10seed" or not ok
                al = 0.5 if not ok else 1.0
                if lo and np.isfinite(r[lo]):            # percentile interval drawn as is (may exclude the point)
                    ax.plot([r[lo], r[hi]], [i + off[k]] * 2, color=c, lw=1.4, alpha=al)
                lab = None
                if meth not in labeled and ok:
                    lab = METHOD_LABEL[meth]
                    labeled.add(meth)
                ax.plot(r[est], i + off[k], "o", ms=5, color=c, mfc="white" if hollow else c, mec=c, alpha=al,
                        label=lab)
        if null is not None:
            ax.axvline(null, color="#777777", lw=0.8, ls="--")
        ax.set_yticks(range(len(CELLS)))
        ax.set_yticklabels(ylab)
        ax.set_ylim(len(CELLS) - 0.5, -0.5)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        if xlim:
            ax.set_xlim(*xlim)

    def legend_below(fig, axs, ncol, bottom):
        seen, H, L = set(), [], []
        for ax in np.atleast_1d(axs):
            for h, l_ in zip(*ax.get_legend_handles_labels()):
                if l_ not in seen:
                    seen.add(l_)
                    H.append(h)
                    L.append(l_)
        fig.legend(H, L, loc="lower center", ncol=ncol, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, bottom, 1, 1))

    # ---- Task A
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    panel(ax, A_, ["pca", "mlp_pressure", "mlp_pressure_10seed", "multitask"], "estimate", "ci95_low", "ci95_high",
          0.5, "Pressure-vs-neutral ROC-AUC (held-out scenario, test questions)")
    ax.set_title("Task A: pressure detection (seed 11)", loc="left")
    legend_below(fig, ax, 2, 0.12)
    fig.savefig(HERE / "fig_pressure_detection.png", dpi=170)
    plt.close(fig)
    # ---- Task B
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    meths = ["pca", "mlp_pressure", "behavior_only", "multitask"]
    panel(axs[0], B_, meths, "roc_auc", "roc_auc_ci95_low", "roc_auc_ci95_high", 0.5,
          "ROC-AUC, predicting correct answers", "evaluable")
    panel(axs[1], B_, meths + ["base_rate"], "brier", "brier_ci95_low", "brier_ci95_high", None,
          "Brier score (lower is better)", "evaluable")
    axs[0].set_title("Task B: direct correctness prediction (PCA / pressure MLP: validation Platt map)", loc="left")
    legend_below(fig, axs, 5, 0.08)
    fig.savefig(HERE / "fig_behavior_prediction.png", dpi=170)
    plt.close(fig)
    # ---- Task C
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True)
    meths = ["pca", "mlp_pressure", "behavior_only", "multitask", "neutral_confidence"]
    panel(axs[0], C_, meths, "spearman_delta_correct", "spearman_ci95_low", "spearman_ci95_high", 0.0,
          "Spearman(predicted, observed correctness change)", "spearman_evaluable")
    panel(axs[1], C_, meths, "harmful_flip_auc", "harmful_auc_ci95_low", "harmful_auc_ci95_high", 0.5,
          "Harmful-flip ROC-AUC (neutral-correct pairs)", "harmful_evaluable")
    panel(axs[2], C_, meths[:4], "margin_spearman", "margin_spearman_ci95_low", "margin_spearman_ci95_high", 0.0,
          "Spearman(predicted, observed gold-margin change)")
    axs[0].set_title("Task C: pressure-induced behavioural impact (faded hollow = below event threshold)", loc="left")
    axs[2].text(0.02, 0.02, "IFEval: no margin", transform=axs[2].transAxes, fontsize=7.5, color="#555555")
    legend_below(fig, axs, 5, 0.08)
    fig.savefig(HERE / "fig_behavioral_impact.png", dpi=170)
    plt.close(fig)


def report():
    Z = pickle.load(open(WORK / "analysis.pkl", "rb"))
    figures(Z["A"], Z["B"], Z["C"])
    log("report: figures written (RESULTS.md is written from the tables after inspection)")


# ============================================================================ verification
def verify():
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    Bh = behaviour()
    Z = pickle.load(open(WORK / "analysis.pkl", "rb"))
    bi = Bh["integ"]
    bc = bi["behaviour"]
    add("I1 804 behaviour files, config hash, recomputed correctness == official",
        bc["files"] == 804 and bc["config_hash_ok"] == 804 and bc["recomputed_correct_mismatch"] == 0
        and bc["official_task_mismatch"] == 0 and not bc["missing_files"],
        {k: bc[k] for k in ("files", "config_hash_ok", "records", "recomputed_correct_mismatch",
                            "official_task_mismatch", "max_official_dev")})
    add("I2 feature-manifest context hash == behaviour context hash for every record",
        bi["context_hash_mismatches"] == 0 and bi["context_hashes_checked"] == 80400,
        {"checked": bi["context_hashes_checked"], "mismatches": bi["context_hash_mismatches"]})
    add("I3 item order == question_splits positions", bi["item_identity_mismatches_items_vs_splits"] == 0,
        bi["item_identity_mismatches_items_vs_splits"])
    fp = fingerprint()
    _, _, scen, _ = FS.design()
    R = [load_fold(m, b, s, PRIMARY_SEED, fp) for m, b in CELLS for s in scen]
    add("I4 72 fold results present, current fingerprint, finite outputs",
        all(r is not None for r in R) and all(np.isfinite(v).all() for r in R for v in r["out"].values()),
        {"n": sum(r is not None for r in R)})
    add("I5 identical initial encoder for all variants (dual net pressure output == original ScoreNet at init)",
        all(r["init_equal"] for r in R), "asserted per fold")
    rp = Z["repro"]
    add("I6 refitted PCA(1) test scores == saved full_scanner_v1 scores (float32 precision: max abs dev <= "
        "1e-6 x max |score|, i.e. ~8 float32 ulps)", rp["pca_max_abs_dev"] <= 1e-6 * max(1.0, rp["pca_max_abs_score"]),
        rp)
    add("I7 retrained pressure-only MLP (seed 11, original train_one) == saved seed-11 scores",
        rp["mlp_seed11_max_abs_dev"] < 1e-6, rp)
    sm = pickle.load(open(WORK / "smoke.pkl", "rb")) if (WORK / "smoke.pkl").exists() else {"same": None}
    add("I8 determinism: one fold run twice is bit-identical", sm["same"] is True, sm)
    # I9 targets never inputs / test masking: rerun one fold with the test outcomes permuted -> identical outputs
    m, b, s = "qwen2.5-3b-instruct", "ifeval", "SCT-B"
    A = Bh["arrays"][m][b]
    splits, _ = FS.make_splits()
    qt = [j for j, v in sorted(splits[b].items()) if v == "test"]
    keep = {k: v.copy() for k, v in A.items()}
    A["Y"][:, qt] = 1 - A["Y"][:, qt]
    A["MG"][:, qt] = -A["MG"][:, qt]
    r2 = fold_job(m, b, s)
    A.update(keep)
    r1 = load_fold(m, b, s, PRIMARY_SEED, fp)
    same = all(np.array_equal(r1["out"][k], r2["out"][k]) for k in r1["out"])
    add("I9 test outcomes cannot influence fitting: flipping all test-question correctness labels leaves every "
        "output of a fold bit-identical", same, {"fold": f"{m}/{b}/{s}"})
    # I10 margin scale from training pairs only
    ok = all((r["margin_scale_n_pairs"] == r["n_train_pairs"]) for r in R)
    add("I10 margin scale computed on training pairs only (count == training pairs)", ok, "per fold")
    # I11 statistics unit checks against sklearn / scipy
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    rng = np.random.default_rng(1)
    x, yb = rng.normal(size=300), rng.random(300) < 0.3
    qi = np.arange(300)
    W1 = np.ones((1, 300))
    a1 = stat_auc(x, yb, qi, np.zeros(300, int), W1, 300)[0]
    ap1 = ap_fn(x, yb, W1)[0]
    s1 = sp_fn(x, x + rng.normal(size=300), W1)[0]
    pr_ = 1 / (1 + np.exp(-x))
    br = wmean((pr_ - yb) ** 2, qi, W1)[0]
    ok = (abs(a1 - roc_auc_score(yb, x)) < 1e-12 and abs(ap1 - average_precision_score(yb, x)) < 1e-12
          and abs(br - brier_score_loss(yb, pr_)) < 1e-12)
    xx = x + rng.normal(size=300)
    ok = ok and abs(sp_fn(x, xx, W1)[0] - spearmanr(x, xx)[0]) < 1e-12
    add("I11 AUC / AP / Brier / Spearman implementations == sklearn / scipy", ok,
        {"auc": a1, "ap": ap1, "brier": br, "spearman_example": s1})
    # I12 identical held-out samples across methods (shape + same fold/question/condition index)
    pred = pd.read_csv(HERE / "test_predictions.csv.gz")
    exp_n = sum(12 * FS.SPLIT_SIZES[b][2] * 11 for _, b in CELLS)
    cols_ = ["pca_score", "mlp_pressure_score", "multitask_pressure_score", "behavior_only_p_correct",
             "multitask_p_correct"]
    add("I12 every method scored on the identical held-out sample set", len(pred) == exp_n
        and pred[cols_].notna().all().all() and not pred.duplicated(["model", "benchmark", "fold", "item_identity",
                                                                      "condition_id"]).any(), {"rows": len(pred)})
    # I13 inputs unchanged
    h1 = RA.input_hashes()
    add("I13 input files unchanged (hashes before == after)", h1 == bi["inputs_sha256_before"], h1)
    # I14 git: nothing outside this directory changed except the .gitignore line
    st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    rel = str(HERE.relative_to(ROOT))
    other = [l for l in st if rel not in l and not l.endswith(".gitignore")]
    add("I14 no tracked/untracked change outside this directory (except .gitignore)", not other, other or "clean")
    allok = all(c["pass"] for c in checks)
    (HERE / "integrity_checks.json").write_text(json.dumps({"overall": "PASS" if allok else "FAIL",
                                                            "checks": checks}, indent=1, default=str))
    log(f"verify: {'PASS' if allok else 'FAIL'} ({sum(c['pass'] for c in checks)}/{len(checks)})")
    for c in checks:
        if not c["pass"]:
            log(f"verify: FAILED {c['check']}: {c['detail']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "smoke", "run", "analyse", "report", "verify", "seeds"])
    a = ap.parse_args()
    if a.stage == "prepare":
        write_config()
        prepare()
    elif a.stage == "smoke":
        cmd_smoke()
    elif a.stage == "run":
        cmd_run()
    elif a.stage == "seeds":
        cmd_run(tuple(EXTRA_SEEDS))
    elif a.stage == "analyse":
        analyse()
    elif a.stage == "report":
        report()
    elif a.stage == "verify":
        verify()
