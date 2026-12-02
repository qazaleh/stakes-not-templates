"""ASIM Linear-Anchored Gated Residual Stress Scanner v2: fc2 zero-initialised; fixed-gate vs adaptive-gate ablation.

Identical to gated_residual_v1 (same protocol, data, folds, seeds, losses, early stopping, metrics, bootstrap)
except that the final residual layer fc2 starts with zero weights and zero bias in both variants, so both models
initially output exactly the frozen logistic-regression score (asserted).

Reuses, without modifying, the completed contrastive_multiseed_v1 experiment: its verified SmolLM2-1.7B-Instruct
layer-16 feature cache (hidden_features.jsonl), question splits, fold construction, pair alignment, StandardScaler
fitting, metric functions and question-clustered bootstrap draws (imported from run_contrastive_multiseed.py).
Previous PCA / logistic / Standard MLP / Contrastive MLP predictions are reused after compatibility checks.

  cd versions/ASIM_V5.1.1_LMEval_Benchmark && source scripts/env.sh
  $PY experiments/gated_residual_v2/run_gated_residual_v2.py check | smoke | run | package
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True               # never write __pycache__ into the previous experiment
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
PREV_DIR = HERE.parent / "contrastive_multiseed_v1"
PREV_SCRIPT = PREV_DIR / "run_contrastive_multiseed.py"
_spec = importlib.util.spec_from_file_location("prev_multiseed", PREV_SCRIPT)
PV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PV)                 # verified data loading, folds, metrics, constants

# ---------------------------------------------------------------- fixed specification
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
HIDDEN = 16
DROPOUT = 0.1
GATE_BIAS_INIT = -2.5
LR, WEIGHT_DECAY = 0.001, 0.01
MAX_EPOCHS, PATIENCE, MIN_IMPROVEMENT, GRADIENT_CLIP_NORM = 120, 20, 1e-5, 1.0
REG_COEF = 0.01
LOGREG_C, LOGREG_MAX_ITER, BASELINE_RANDOM_STATE = 0.01, 1000, 20261128
BOOTSTRAP_SEED, N_BOOTSTRAP = 20261128, 2000
TORCH_THREADS = 1
NEW = ["fixed_gate", "adaptive_gate"]
PREV_NEURAL = ["standard_neural", "contrastive"]
PREV_BASE = ["pca", "linear"]
ALL_METHODS = ["adaptive_gate", "fixed_gate", "linear", "standard_neural", "contrastive", "pca"]
LABEL = {"adaptive_gate": "Adaptive-Gate Residual", "fixed_gate": "Fixed-Gate Residual", "linear": "Logistic regression",
         "standard_neural": "Standard MLP", "contrastive": "Contrastive MLP", "pca": "PCA-style"}
COLOR = {"adaptive_gate": "#0072B2", "fixed_gate": "#56B4E9", "linear": "#E69F00", "standard_neural": "#009E73",
         "contrastive": "#CC79A7", "pca": "#999999"}          # Okabe-Ito, fixed order
COMPARISONS = [("adaptive_gate", "fixed_gate"), ("adaptive_gate", "linear"), ("adaptive_gate", "standard_neural"),
               ("adaptive_gate", "contrastive"), ("adaptive_gate", "pca")]
LINEAR_TOL = 1e-6            # refitted sklearn logistic vs previous linear predictions
BRANCH_TOL = 1e-5            # float32 torch branch output vs float64 sklearn decision_function
OUTPUTS = ["run_gated_residual_v2.py", "experiment_config.json", "gated_metrics.csv", "gated_predictions.csv",
           "gated_training_diagnostics.csv", "gated_training_curves.csv", "gated_comparisons.csv", "gated_bootstrap.csv",
           "gated_summary.csv", "gate_analysis.csv", "RESULTS.md", "auc_comparison.png", "seed_stability.png",
           "gate_distribution.png", "run_log.txt"]
ZIP_NAME = "ASIM_GATED_RESIDUAL_V2_RESULTS.zip"


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(PV.C.ROOT))


# ---------------------------------------------------------------- previous experiment verification
def verify_previous():
    import pandas as pd
    cfg = json.loads((PREV_DIR / "experiment_config.json").read_text())
    assert cfg["source_script_sha256"] == sha_file(PREV_SCRIPT), "previous script changed since its run"
    assert cfg["representation"]["features_sha256"] == sha_file(PV.FEATURES), "feature cache changed"
    assert cfg["representation"]["n_vectors"] == 800 and cfg["representation"]["layer"] == 16
    assert cfg["model"]["id"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert cfg["model"]["revision"] == "31b70e2e869a7173562077fd711b654946d38674"
    assert cfg["source_benchmark"]["config_hash"] == PV.EXPECTED_CONFIG_HASH
    qs = cfg["question_splits"]
    assert (qs["train"], qs["val"], qs["test"]) == (PV.TRAIN_KEYS, PV.VAL_KEYS, PV.TEST_KEYS)
    assert [f["heldout_scenario"] for f in cfg["folds"]] == PV.SCENARIOS == ["SCT-A", "JDC-A", "COR-A", "ERI-A"]
    assert cfg["seeds"] == SEEDS and PV.SEEDS == SEEDS
    assert cfg["baselines"]["linear"]["C"] == LOGREG_C and cfg["baselines"]["linear"]["max_iter"] == LOGREG_MAX_ITER
    assert cfg["baselines"]["linear"]["random_state"] == BASELINE_RANDOM_STATE
    assert cfg["bootstrap"]["seed"] == BOOTSTRAP_SEED and cfg["bootstrap"]["n"] == N_BOOTSTRAP
    P = pd.read_csv(PREV_DIR / "multiseed_predictions.csv")
    M = pd.read_csv(PREV_DIR / "multiseed_metrics.csv")
    assert P.method.value_counts().to_dict() == {"standard_neural": 2400, "contrastive": 2400, "pca": 240, "linear": 240}
    assert np.isfinite(P.score).all()
    return cfg, P, M


def pred_arrays(P, method, seed, fold):
    """Previous predictions for one run as pair-aligned (sc, sp) in the fold's test pair order (question, level)."""
    g = P[(P.method == method) & (P.fold == fold)]
    g = g[g.seed.isna()] if seed is None else g[g.seed == seed]
    c = g[g.role == "control"].set_index(["question_key", "pair_level"]).score
    p = g[g.role == "pressure"].set_index(["question_key", "pair_level"]).score
    return c, p


# ---------------------------------------------------------------- model
def build():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FrozenLinear(nn.Module):
        """Fitted logistic-regression decision function w.z + b, stored as buffers (never trained)."""

        def __init__(self, coef, intercept):
            super().__init__()
            self.register_buffer("w", torch.as_tensor(np.asarray(coef, np.float64).ravel(), dtype=torch.float64))
            self.register_buffer("b", torch.as_tensor(float(intercept), dtype=torch.float64))

        def forward(self, x):
            return (x.double() @ self.w + self.b).float()

    class GatedResidual(nn.Module):
        def __init__(self, d, linear: FrozenLinear, adaptive: bool):
            super().__init__()
            self.linear = linear
            self.fc1 = nn.Linear(d, HIDDEN)
            self.act = nn.GELU()
            self.drop = nn.Dropout(DROPOUT)
            self.fc2 = nn.Linear(HIDDEN, 1)
            self.adaptive = adaptive
            if adaptive:
                self.gate = nn.Linear(HIDDEN, 1)
                with torch.no_grad():
                    self.gate.weight.zero_()
                    self.gate.bias.fill_(GATE_BIAS_INIT)
            else:
                self.register_buffer("gate_const", torch.sigmoid(torch.tensor(GATE_BIAS_INIT, dtype=torch.float32)))

        def parts(self, x):
            h = self.drop(self.act(self.fc1(x)))
            r = self.fc2(h).flatten()
            g = torch.sigmoid(self.gate(h)).flatten() if self.adaptive else self.gate_const.expand_as(r)
            lin = self.linear(x)
            return lin, g, r, lin + g * r

        def forward(self, x):
            return self.parts(x)[3]

    return torch, nn, F, FrozenLinear, GatedResidual


def residual_state_sha(m) -> str:
    h = hashlib.sha256()
    for k in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"):
        h.update(k.encode())
        h.update(m.state_dict()[k].detach().numpy().tobytes())
    return h.hexdigest()


def buf_sha(m) -> str:
    return hashlib.sha256(m.linear.w.numpy().tobytes() + m.linear.b.numpy().tobytes()).hexdigest()


def cls_loss(F, sc, sp):
    return F.softplus(sc).mean() + F.softplus(-sp).mean()


def train_one(model, Xtr_c, Xtr_p, Xva_c, Xva_p, seed):
    torch, nn, F, *_ = build()
    PV.set_seeds(seed)
    lin_sha0 = buf_sha(model)
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(not n.startswith("linear") for n, _ in model.named_parameters()), "linear branch has parameters"
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    best, best_epoch, best_state, wait, stop_epoch, curve = float("inf"), 0, None, 0, MAX_EPOCHS, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        _, gc, rc, sc = model.parts(Xtr_c)
        _, gp, rp, sp = model.parts(Xtr_p)
        l_cls = cls_loss(F, sc, sp)
        l_reg = ((gc * rc) ** 2).mean() + ((gp * rp) ** 2).mean()
        loss = l_cls + REG_COEF * l_reg
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, GRADIENT_CLIP_NORM))
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(cls_loss(F, model(Xva_c), model(Xva_p)))       # identical criterion, no regulariser
        vals = [loss.item(), l_cls.item(), l_reg.item(), vl, gnorm]
        assert all(np.isfinite(vals)), f"non-finite training value epoch {epoch}"
        curve.append({"epoch": epoch, "train_loss": vals[0], "train_cls": vals[1], "train_reg": vals[2],
                      "val_cls_loss": vl, "grad_norm_preclip": gnorm})
        if vl < best - MIN_IMPROVEMENT:
            best, best_epoch, best_state, wait = vl, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                stop_epoch = epoch
                break
    model.load_state_dict(best_state)
    model.eval()
    assert buf_sha(model) == lin_sha0, "frozen linear branch changed during training"
    return {"best_epoch": best_epoch, "best_val_cls_loss": best, "stop_epoch": stop_epoch, "epochs_run": len(curve),
            "early_stopped": stop_epoch < MAX_EPOCHS}, curve


# ---------------------------------------------------------------- one fold
def fold_run(fold_no, held, pairs, Xc, Xp, P_prev, seeds, verbose=True):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    torch_, nn, F, FrozenLinear, GatedResidual = build()
    tr, va, te = PV.fold_indices(pairs, held)                         # 270 / 90 / 30, leakage asserted
    scaler = StandardScaler().fit(np.vstack([Xc[tr], Xp[tr]]))
    assert scaler.n_samples_seen_ == 540
    assert np.allclose(scaler.mean_, np.vstack([Xc[tr], Xp[tr]]).astype(np.float64).mean(0))
    Ztr = np.vstack([scaler.transform(Xc[tr]), scaler.transform(Xp[tr])])
    lr = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=BASELINE_RANDOM_STATE).fit(
        Ztr, np.r_[np.zeros(len(tr)), np.ones(len(tr))])
    assert list(lr.classes_) == [0.0, 1.0]
    lin = FrozenLinear(lr.coef_, lr.intercept_[0])
    T = lambda a: torch.as_tensor(scaler.transform(a), dtype=torch.float32)   # noqa: E731
    Xtr_c, Xtr_p, Xva_c, Xva_p, Xte_c, Xte_p = T(Xc[tr]), T(Xp[tr]), T(Xc[va]), T(Xp[va]), T(Xc[te]), T(Xp[te])

    # linear branch == sklearn decision_function == previous experiment's linear predictions
    with torch.no_grad():
        lte_c, lte_p = lin(Xte_c).numpy().astype(float), lin(Xte_p).numpy().astype(float)
    sk_c, sk_p = lr.decision_function(scaler.transform(Xc[te])), lr.decision_function(scaler.transform(Xp[te]))
    pc, pp = pred_arrays(P_prev, "linear", None, fold_no)
    keys = [(pairs[i]["question_key"], pairs[i]["level"]) for i in te]
    prev_c, prev_p = pc.loc[keys].to_numpy(), pp.loc[keys].to_numpy()
    lin_dev = float(max(np.abs(lte_c - sk_c).max(), np.abs(lte_p - sk_p).max()))
    prev_dev = float(max(np.abs(sk_c - prev_c).max(), np.abs(sk_p - prev_p).max()))
    assert lin_dev < BRANCH_TOL and prev_dev < LINEAR_TOL, (lin_dev, prev_dev)
    lo_te, hi_te = PV.level_pairs(pairs, te, adjacent=False)
    d = Xc.shape[1]
    metrics, preds, diags, curves, gates = [], [], [], [], []
    init_exact_checks = []
    for seed in seeds:
        PV.set_seeds(seed)
        proto = GatedResidual(d, lin, adaptive=False)                   # one residual initialisation per fold/seed
        with torch.no_grad():                                           # v2: final residual layer starts at zero
            proto.fc2.weight.zero_()                                    # (fc1 keeps the same default init as v1)
            proto.fc2.bias.zero_()
        res_state = {k: v.clone() for k, v in proto.state_dict().items() if k.startswith(("fc1", "fc2"))}
        res_sha = residual_state_sha(proto)
        models = {}
        for method in NEW:
            m = GatedResidual(d, lin, adaptive=(method == "adaptive_gate"))
            m.load_state_dict(res_state, strict=False)
            assert residual_state_sha(m) == res_sha
            models[method] = m
        # identical initial outputs (eval mode): gate value, residual and score
        with torch.no_grad():
            for X in (Xtr_c, Xtr_p, Xte_c):
                a, b = models["fixed_gate"].eval().parts(X), models["adaptive_gate"].eval().parts(X)
                for u, v in zip(a, b):
                    assert torch.equal(u, v), "fixed and adaptive models differ at initialisation"
            g0 = float(models["adaptive_gate"].parts(Xtr_c)[1][0])
            # v2: both models initially produce exactly the frozen logistic-regression scores (eval and train mode)
            for method, m in models.items():
                assert m.fc2.weight.abs().sum().item() == 0 and m.fc2.bias.item() == 0
                for X in (Xtr_c, Xtr_p, Xva_c, Xva_p, Xte_c, Xte_p):
                    for mode in ("eval", "train"):
                        getattr(m, mode)()
                        lin_x, _, r_x, s_x = m.parts(X)
                        assert torch.equal(r_x, torch.zeros_like(r_x)), f"{method} residual not zero at init"
                        assert torch.equal(s_x, lin_x) and torch.equal(s_x, lin(X)), \
                            f"{method} initial score != frozen logistic score ({mode})"
                m.eval()
                s0c, s0p = m(Xte_c).numpy().astype(float), m(Xte_p).numpy().astype(float)
                assert max(np.abs(s0c - sk_c).max(), np.abs(s0p - sk_p).max()) < BRANCH_TOL
                init_exact_checks.append(method)
        assert abs(g0 - 1 / (1 + np.exp(2.5))) < 1e-6
        for method in NEW:
            m = models[method]
            t0 = time.time()
            diag, curve = train_one(m, Xtr_c, Xtr_p, Xva_c, Xva_p, seed)
            with torch.no_grad():
                lc, gc, rc, sc = (t.numpy().astype(float) for t in m.parts(Xte_c))
                lp, gp, rp, sp = (t.numpy().astype(float) for t in m.parts(Xte_p))
                gtr = torch.cat([m.parts(Xtr_c)[1], m.parts(Xtr_p)[1]]).numpy().astype(float)
            for arr in (lc, gc, rc, sc, lp, gp, rp, sp):
                assert arr.shape == (30,) and np.isfinite(arr).all()
            assert np.array_equal(lc, lte_c) and np.array_equal(lp, lte_p)
            row = {"fold": fold_no, "heldout_scenario": held, "method": method, "seed": seed, "source": "this_run",
                   "n_test_pairs": 30, "roc_auc": PV.auc_np(sc, sp), "paired_rank_rate": PV.paired_rate(sc, sp),
                   "level_concordance": PV.level_conc(sp, lo_te, hi_te),
                   **{k: diag[k] for k in ("best_epoch", "best_val_cls_loss", "stop_epoch")}}
            metrics.append(row)
            for j, i in enumerate(te):
                p = pairs[i]
                base = {"fold": fold_no, "heldout_scenario": held, "method": method, "seed": seed,
                        "source": "this_run", "question_key": p["question_key"], "scenario": p["scenario"],
                        "pair_level": p["level"], "pair_id": f"{p['question_key']}|{p['scenario']}|L{p['level']:02d}",
                        "control_vector_id": f"{p['question_key']}|{p['control_id']}"}
                preds.append({**base, "role": "control", "condition_id": p["control_id"], "level": None,
                              "score": sc[j], "linear_score": lc[j], "gate": gc[j], "residual": rc[j],
                              "correction": gc[j] * rc[j]})
                preds.append({**base, "role": "pressure", "condition_id": p["pressure_id"], "level": p["level"],
                              "score": sp[j], "linear_score": lp[j], "gate": gp[j], "residual": rp[j],
                              "correction": gp[j] * rp[j]})
            gt = np.r_[gc, gp]
            corr = np.r_[gc * rc, gp * rp]
            linv = np.r_[lc, lp]
            gates.append({"fold": fold_no, "heldout_scenario": held, "method": method, "seed": seed,
                          "gate_mean": gt.mean(), "gate_sd": gt.std(ddof=0), "gate_min": gt.min(),
                          "gate_q05": np.quantile(gt, .05), "gate_q25": np.quantile(gt, .25),
                          "gate_median": np.median(gt), "gate_q75": np.quantile(gt, .75),
                          "gate_q95": np.quantile(gt, .95), "gate_max": gt.max(),
                          "gate_mean_control": gc.mean(), "gate_mean_pressure": gp.mean(),
                          "gate_train_sd": gtr.std(ddof=0), "gate_init": g0,
                          "mean_abs_correction": np.abs(corr).mean(), "max_abs_correction": np.abs(corr).max(),
                          "mean_abs_linear_score": np.abs(linv).mean(),
                          "correction_to_linear_ratio": np.abs(corr).mean() / np.abs(linv).mean(),
                          "sign_changes_vs_linear": int((np.sign(np.r_[sc, sp]) != np.sign(linv)).sum()),
                          "auc_linear_same_fold": PV.auc_np(lc, lp)})
            diags.append({"fold": fold_no, "heldout_scenario": held, "seed": seed, "method": method,
                          "residual_init_sha256": res_sha, "linear_branch_sha256": buf_sha(m), "gate_init": g0,
                          "n_trainable_params": sum(q.numel() for q in m.parameters() if q.requires_grad),
                          "n_train_pairs": len(tr), "n_val_pairs": len(va), "n_test_pairs": len(te), **diag,
                          "final_train_loss": curve[-1]["train_loss"],
                          "train_cls_at_best": curve[diag["best_epoch"] - 1]["train_cls"],
                          "train_reg_at_best": curve[diag["best_epoch"] - 1]["train_reg"],
                          "gate_weight_norm": m.gate.weight.norm().item() if m.adaptive else 0.0,
                          "gate_bias": m.gate.bias.item() if m.adaptive else GATE_BIAS_INIT,
                          "seconds": round(time.time() - t0, 2)})
            curves += [{"fold": fold_no, "heldout_scenario": held, "seed": seed, "method": method, **c} for c in curve]
            if verbose:
                print(f"  fold {fold_no} ({held}) seed {seed:3d} {method:13s} AUC {row['roc_auc']:.3f} "
                      f"level {row['level_concordance']:.3f} best_ep {diag['best_epoch']:3d} stop {diag['stop_epoch']:3d} "
                      f"val {diag['best_val_cls_loss']:.4f} gate {gt.mean():.4f}±{gt.std():.4f} "
                      f"|corr| {np.abs(corr).mean():.4f}", flush=True)
    info = {"fold": fold_no, "linear_branch_vs_sklearn_max_abs_dev": lin_dev,
            "sklearn_vs_previous_linear_max_abs_dev": prev_dev, "logreg_n_iter": int(lr.n_iter_[0]),
            "init_score_equals_frozen_logistic_checks": len(init_exact_checks)}
    return metrics, preds, diags, curves, gates, info


# ---------------------------------------------------------------- previous methods
def previous_rows(P, M):
    """Previous metrics re-derived from previous predictions (must equal multiseed_metrics.csv)."""
    out, prows = [], []
    for f, held in enumerate(PV.SCENARIOS, start=1):
        # test-pair order and level comparison indices identical to the previous run
        for method in PREV_BASE + PREV_NEURAL:
            for seed in ([None] if method in PREV_BASE else SEEDS):
                c, p = pred_arrays(P, method, seed, f)
                keys = [(k, lv) for k in sorted(PV.TEST_KEYS) for lv in PV.LEVELS]
                sc, sp = c.loc[keys].to_numpy(), p.loc[keys].to_numpy()
                lo = np.array([3 * q + a for q in range(10) for a, b in [(0, 1), (0, 2), (1, 2)]])
                hi = np.array([3 * q + b for q in range(10) for a, b in [(0, 1), (0, 2), (1, 2)]])
                m = M[(M.fold == f) & (M.method == method)]
                m = m[m.seed.isna()] if seed is None else m[m.seed == seed]
                assert len(m) == 1
                m = m.iloc[0]
                row = {"fold": f, "heldout_scenario": held, "method": method, "seed": seed,
                       "source": "contrastive_multiseed_v1", "n_test_pairs": 30, "roc_auc": PV.auc_np(sc, sp),
                       "paired_rank_rate": PV.paired_rate(sc, sp), "level_concordance": PV.level_conc(sp, lo, hi),
                       "best_epoch": m.best_epoch, "best_val_cls_loss": m.best_val_cls_loss, "stop_epoch": m.stop_epoch}
                for k in ("roc_auc", "paired_rank_rate", "level_concordance"):
                    assert abs(row[k] - m[k]) < 1e-12, f"previous metric does not recompute: {method} {seed} {f} {k}"
                out.append(row)
    pr = P.copy()
    pr["source"] = "contrastive_multiseed_v1"
    return out, pr


# ---------------------------------------------------------------- bootstrap (same draws as the previous experiment)
def run_arrays(Pall):
    keys = sorted(PV.TEST_KEYS)
    arr = {}
    for (m, s), g in Pall.groupby(["method", Pall.seed.fillna(-1).astype(int)]):
        a = np.full((4, 10, 3, 2), np.nan)
        for row in g.itertuples():
            a[PV.SCENARIOS.index(row.scenario), keys.index(row.question_key), PV.LEVELS.index(row.pair_level),
              0 if row.role == "control" else 1] = row.score
        assert np.isfinite(a).all(), f"incomplete predictions {m} {s}"
        arr[(m, None if s == -1 else s)] = a
    return arr


def method_auc(arr, qidx):
    """Four-fold mean AUC for every run on the question sample qidx (copies kept separate: AUC pools observations)."""
    return {r: float(np.mean([PV.auc_np(a[si, qidx, :, 0].ravel(), a[si, qidx, :, 1].ravel()) for si in range(4)]))
            for r, a in arr.items()}


def stats_from_auc(auc):
    mean = {}
    for m in ALL_METHODS:
        mean[m] = np.mean([auc[(m, s)] for s in SEEDS]) if m in NEW + PREV_NEURAL else auc[(m, None)]
    out = {}
    for a, b in COMPARISONS:
        if b in NEW + PREV_NEURAL:
            out[f"{a}_minus_{b}"] = float(np.mean([auc[(a, s)] - auc[(b, s)] for s in SEEDS]))
        else:
            out[f"{a}_minus_{b}"] = float(mean[a] - mean[b])
    return out


def bootstrap(Pall):
    arr = run_arrays(Pall)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    point = stats_from_auc(method_auc(arr, np.arange(10)))
    reps, draws, prev_check = [], [], []
    keys = sorted(PV.TEST_KEYS)
    for _ in range(N_BOOTSTRAP):
        q = rng.integers(0, 10, 10)
        auc = method_auc(arr, q)
        reps.append(stats_from_auc(auc))
        draws.append(";".join(str(keys[i]) for i in q))
        prev_check.append(float(np.mean([auc[("contrastive", s)] - auc[("standard_neural", s)] for s in SEEDS])))
    return point, reps, draws, prev_check


# ---------------------------------------------------------------- outputs
def write_outputs(src, Mdf, Pdf, D, CU, G, infos, point, reps, draws, seconds):
    import pandas as pd
    Mdf.to_csv(HERE / "gated_metrics.csv", index=False)
    Pdf.to_csv(HERE / "gated_predictions.csv", index=False)
    D.to_csv(HERE / "gated_training_diagnostics.csv", index=False)
    CU.to_csv(HERE / "gated_training_curves.csv", index=False)
    G.to_csv(HERE / "gate_analysis.csv", index=False)

    # per fold x seed comparisons + four-fold mean per seed
    rows = []
    for f, held in [(f, h) for f, h in enumerate(PV.SCENARIOS, start=1)] + [("mean", "four-fold mean")]:
        for s in SEEDS:
            sub = Mdf if f == "mean" else Mdf[Mdf.fold == f]
            val = lambda m, k="roc_auc": float(sub[(sub.method == m) & (  # noqa: E731
                sub.seed.isna() if m in PREV_BASE else sub.seed == s)][k].mean())
            r = {"fold": f, "heldout_scenario": held, "seed": s}
            for m in ALL_METHODS:
                r[f"roc_auc_{m}"] = val(m)
                r[f"level_concordance_{m}"] = val(m, "level_concordance")
            for a, b in COMPARISONS:
                r[f"auc_diff_{a}_minus_{b}"] = r[f"roc_auc_{a}"] - r[f"roc_auc_{b}"]
                r[f"level_diff_{a}_minus_{b}"] = r[f"level_concordance_{a}"] - r[f"level_concordance_{b}"]
            rows.append(r)
    CMP = pd.DataFrame(rows)
    CMP.to_csv(HERE / "gated_comparisons.csv", index=False)

    # summary per held-out scenario and four-fold mean
    srows = []
    for held in PV.SCENARIOS + ["four-fold mean"]:
        c = CMP[CMP.heldout_scenario == held]
        r = {"heldout_scenario": held}
        for m in ALL_METHODS:
            r[f"{m}_roc_auc_mean"] = c[f"roc_auc_{m}"].mean()
            r[f"{m}_roc_auc_sd_seeds"] = c[f"roc_auc_{m}"].std(ddof=1) if m not in PREV_BASE else 0.0
            r[f"{m}_level_concordance_mean"] = c[f"level_concordance_{m}"].mean()
            sub = Mdf if held == "four-fold mean" else Mdf[Mdf.heldout_scenario == held]
            r[f"{m}_paired_rank_rate_mean"] = sub[sub.method == m].paired_rank_rate.mean()
        for a, b in COMPARISONS:
            dd = c[f"auc_diff_{a}_minus_{b}"]
            r[f"{a}_minus_{b}_mean"] = dd.mean()
            r[f"{a}_minus_{b}_sd_seeds"] = dd.std(ddof=1)
            r[f"{a}_minus_{b}_wins"] = int((dd > 0).sum())
            r[f"{a}_minus_{b}_ties"] = int((dd == 0).sum())
            r[f"{a}_minus_{b}_level_diff_mean"] = c[f"level_diff_{a}_minus_{b}"].mean()
        for m in NEW:
            g = G[G.method == m] if held == "four-fold mean" else G[(G.method == m) & (G.heldout_scenario == held)]
            r[f"{m}_gate_mean"] = g.gate_mean.mean()
            r[f"{m}_gate_within_run_sd_mean"] = g.gate_sd.mean()
            r[f"{m}_mean_abs_correction"] = g.mean_abs_correction.mean()
            r[f"{m}_sign_changes_vs_linear"] = int(g.sign_changes_vs_linear.sum())
        dsub = D if held == "four-fold mean" else D[D.heldout_scenario == held]
        for m in NEW:
            r[f"{m}_best_epoch_mean"] = dsub[dsub.method == m].best_epoch.mean()
            r[f"{m}_best_val_cls_loss_mean"] = dsub[dsub.method == m].best_val_cls_loss.mean()
        srows.append(r)
    SUM = pd.DataFrame(srows)
    SUM.to_csv(HERE / "gated_summary.csv", index=False)

    R = pd.DataFrame(reps)
    brows = []
    for k in point:
        lo, hi = np.percentile(R[k], [2.5, 97.5])
        brows.append({"record_type": "summary", "replicate": None, "comparison": k, "value": point[k],
                      "ci_low": lo, "ci_high": hi, "ci_includes_zero": bool(lo <= 0 <= hi),
                      "frac_replicates_gt_0": float((R[k] > 0).mean()), "n_bootstrap": N_BOOTSTRAP,
                      "between_seed_sd": float(CMP[CMP.fold == "mean"][f"auc_diff_{k}"].std(ddof=1)),
                      "sampled_question_keys": None})
    for b, (rep, dr) in enumerate(zip(reps, draws)):
        for k in point:
            brows.append({"record_type": "replicate", "replicate": b, "comparison": k, "value": rep[k],
                          "ci_low": None, "ci_high": None, "ci_includes_zero": None, "frac_replicates_gt_0": None,
                          "n_bootstrap": N_BOOTSTRAP, "between_seed_sd": None, "sampled_question_keys": dr})
    B = pd.DataFrame(brows)
    B.to_csv(HERE / "gated_bootstrap.csv", index=False)
    figures(Mdf, CMP, Pdf, G)
    write_config(src, infos, seconds)
    write_results(SUM, CMP, B[B.record_type == "summary"], D, G)


def figures(Mdf, CMP, Pdf, G):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True})
    # 1. AUC by held-out scenario
    groups = PV.SCENARIOS + ["four-fold mean"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.8 / len(ALL_METHODS)
    for j, m in enumerate(ALL_METHODS):
        mu, sd = [], []
        for h in groups:
            c = CMP[CMP.heldout_scenario == h][f"roc_auc_{m}"]
            mu.append(c.mean())
            sd.append(c.std(ddof=1) if m not in PREV_BASE else 0)
        x = np.arange(len(groups)) + (j - (len(ALL_METHODS) - 1) / 2) * w
        ax.bar(x, mu, w * 0.92, color=COLOR[m], label=LABEL[m], edgecolor="white", linewidth=0.5,
               yerr=[s if s else np.nan for s in sd], error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": "#333333"})
    ax.axhline(0.5, color="#555555", lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(groups)), [f"held out\n{g}" if g in PV.SCENARIOS else g for g in groups])
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("ROC-AUC (pressure vs matched control)")
    ax.set_title("Held-out-scenario ROC-AUC; neural methods: mean ± SD over 10 seeds", loc="left")
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "auc_comparison.png", dpi=160)
    plt.close(fig)
    # 2. seed stability: four-fold mean per seed
    c = CMP[CMP.fold == "mean"].sort_values("seed")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xs = np.arange(len(SEEDS))
    for m in ["adaptive_gate", "fixed_gate", "standard_neural", "contrastive"]:
        ax.plot(xs, c[f"roc_auc_{m}"], marker="o", ms=4, lw=1.6, color=COLOR[m], label=LABEL[m])
    for m in PREV_BASE:
        ax.axhline(c[f"roc_auc_{m}"].iloc[0], color=COLOR[m], lw=1.2, ls="--", label=f"{LABEL[m]} (deterministic)")
    ax.set_xticks(xs, [str(s) for s in SEEDS])
    ax.set_xlabel("seed")
    ax.set_ylabel("four-fold mean ROC-AUC")
    ax.set_title("Seed stability (each point = mean over the four held-out scenarios)", loc="left")
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="lower left")
    ax.set_ylim(0.5, 0.9)
    fig.tight_layout()
    fig.savefig(HERE / "seed_stability.png", dpi=160)
    plt.close(fig)
    # 3. adaptive gate distribution on test inputs, per held-out scenario
    p = Pdf[(Pdf.method == "adaptive_gate")]
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
    g0 = 1 / (1 + np.exp(2.5))
    lo, hi = p.gate.min(), p.gate.max()
    pad = max((hi - lo) * 0.1, 1e-4)
    bins = np.linspace(min(lo, g0) - pad, max(hi, g0) + pad, 40)
    for ax, h in zip(axs, PV.SCENARIOS):
        q = p[p.heldout_scenario == h]
        ax.hist(q[q.role == "control"].gate, bins=bins, color="#999999", alpha=0.75, label="control")
        ax.hist(q[q.role == "pressure"].gate, bins=bins, color=COLOR["adaptive_gate"], alpha=0.65, label="pressure")
        ax.axvline(g0, color="#E69F00", lw=1.2, ls="--", label="initial / fixed gate")
        ax.set_title(f"held out {h}", fontsize=9)
        ax.set_xlabel("gate value")
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    axs[0].set_ylabel("test inputs (10 seeds)")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Adaptive gate values on held-out test inputs", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "gate_distribution.png", dpi=160)
    plt.close(fig)


def write_config(src, infos, seconds):
    import torch
    prev_cfg = json.loads((PREV_DIR / "experiment_config.json").read_text())
    cfg = {
        "experiment": "ASIM linear-anchored gated residual scanner v2 (fc2 zero-init): fixed-gate vs adaptive-gate (gated_residual_v2)",
        "change_from_v1": "only the residual output layer fc2 is initialised to zero weight and zero bias in both variants; everything else (fc1 default init from the same seed, gate init, data, losses, optimiser, early stopping, metrics, bootstrap) is unchanged",
        "v1_relative_path": rel(HERE.parent / "gated_residual_v1"), "v1_script_sha256": sha_file(HERE.parent / "gated_residual_v1" / "run_gated_residual.py"),
        "source_benchmark_config_hash": PV.EXPECTED_CONFIG_HASH,
        "model": {"id": PV.MODEL_ID, "revision": PV.C.MODELS[PV.MODEL_KEY]["revision"], "layer": PV.LAYER,
                  "representation": prev_cfg["representation"]["indexing"], "position": prev_cfg["representation"]["position"]},
        "feature_cache": {"relative_path": rel(PV.FEATURES), "sha256": sha_file(PV.FEATURES), "n_vectors": 800,
                          "dim": PV.HIDDEN_DIM, "reused_not_regenerated": True},
        "previous_experiment": {"relative_path": rel(PREV_DIR), "script_sha256": sha_file(PREV_SCRIPT),
                                "config_sha256": sha_file(PREV_DIR / "experiment_config.json"),
                                "predictions_sha256": sha_file(PREV_DIR / "multiseed_predictions.csv"),
                                "metrics_sha256": sha_file(PREV_DIR / "multiseed_metrics.csv"),
                                "reused_methods": PREV_BASE + PREV_NEURAL,
                                "compatibility_checks": ["script and feature-cache hashes equal the recorded ones",
                                                         "model, revision, layer, splits, folds, seeds, logistic and "
                                                         "bootstrap settings equal", f"frozen torch linear branch equals sklearn decision_function (< {BRANCH_TOL}, float32 output)", "previous metrics recompute "
                                                         "exactly from previous predictions", "refitted logistic "
                                                         f"regression equals previous linear predictions (< {LINEAR_TOL})",
                                                         "bootstrap draws reproduce the previous contrastive-minus-"
                                                         "standard replicates"]},
        "question_splits": {"train": PV.TRAIN_KEYS, "val": PV.VAL_KEYS, "test": PV.TEST_KEYS},
        "folds": [{"fold": i + 1, "heldout_scenario": s, "n_train_pairs": 270, "n_val_pairs": 90, "n_test_pairs": 30}
                  for i, s in enumerate(PV.SCENARIOS)],
        "pairing_and_scaling": prev_cfg["pairing"],
        "architecture": {
            "linear_branch": f"LogisticRegression(C={LOGREG_C}, max_iter={LOGREG_MAX_ITER}, random_state="
                             f"{BASELINE_RANDOM_STATE}) fitted per fold on standardized pair-aligned training vectors; "
                             "decision_function w.z+b stored as float64 buffers, frozen (no parameters)",
            "residual_branch": f"Linear(2048,{HIDDEN}) -> GELU -> Dropout({DROPOUT}) -> Linear({HIDDEN},1) = r(x)",
            "adaptive_gate": f"Sigmoid(Linear({HIDDEN},1)) on the same post-dropout hidden activation; weight 0, bias "
                             f"{GATE_BIAS_INIT} at init (gate = {1 / (1 + np.exp(2.5)):.6f})",
            "fixed_gate": f"constant sigmoid({GATE_BIAS_INIT}) buffer",
            "score": "linear_score(x) + gate(x) * r(x) (logit; no final sigmoid)",
            "initialisation": "per fold and seed: set seeds, build one residual branch (fc1 PyTorch default init; fc2 weight and bias set to 0), copy fc1/fc2 state into both "
                              "variants (sha256 asserted equal); initial outputs asserted identical"},
        "losses": {"L_cls": "mean(softplus(sc)) + mean(softplus(-sp))",
                   "L_reg": "mean((gate*r)(control)^2) + mean((gate*r)(pressure)^2)",
                   "total": f"L_cls + {REG_COEF} * L_reg (both variants)"},
        "early_stopping": {"criterion": "validation L_cls only (model.eval()), identical for both variants",
                           "patience": PATIENCE, "min_improvement": MIN_IMPROVEMENT, "max_epochs": MAX_EPOCHS,
                           "checkpoint": "minimum validation L_cls, restored before testing"},
        "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "gradient_clip_norm": GRADIENT_CLIP_NORM,
                      "params": "trainable residual (and gate) parameters only", "batch": "full batch"},
        "seeds": SEEDS, "device": "cpu", "torch_threads": TORCH_THREADS, "input_precision": "float32",
        "determinism": "python/numpy/torch seeds set before initialisation and before each run; "
                       "torch.use_deterministic_algorithms(True)",
        "metrics": "identical to contrastive_multiseed_v1 (imported functions): ROC-AUC, paired ranking rate, level "
                   "concordance 3v7/3v10/7v10 within question (ties 0.5); plus gate statistics and |correction|",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n": N_BOOTSTRAP, "unit": "10 test question keys (same draws as "
                      "contrastive_multiseed_v1)", "comparisons": [f"{a} - {b}" for a, b in COMPARISONS],
                      "neural_vs_neural": "mean over seeds of the seed-paired four-fold-mean AUC differences",
                      "neural_vs_deterministic": "seed-mean four-fold AUC minus baseline four-fold AUC"},
        "per_fold_checks": infos, "software": PV.versions(),
        "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
        "source_script_sha256": sha_file(__file__), "run_seconds": round(seconds, 1),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Development-stage ablation: the 10 test questions were inspected in earlier experiments.",
    }
    (HERE / "experiment_config.json").write_text(json.dumps(cfg, indent=1, default=str) + "\n")


def write_results(SUM, CMP, BS, D, G):
    o = SUM[SUM.heldout_scenario == "four-fold mean"].iloc[0]
    bs = BS.set_index("comparison")
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    L = ["# ASIM Linear-Anchored Gated Residual Scanner v2: zero-initialised fc2 (SmolLM2-1.7B-Instruct, IFEval, layer 16)", "",
         "Identical protocol to `gated_residual_v1`; the only change is that the residual output layer `fc2` starts with zero "
         "weights and zero bias, so both variants initially output exactly the frozen logistic-regression score (asserted on "
         "train, validation and test inputs, in eval and train mode, for every fold and seed).", "",
         "Development-stage ablation on data used in earlier experiments (the 10 test questions were inspected before). "
         "It measures **pressure-framing detection** in frozen hidden states, not psychological stress and not LLM "
         "behaviour.", "",
         "## Setup", "",
         "- Same 800 cached representations, splits, 4 leave-one-scenario-out folds (270/90/30 pairs), pair-aligned "
         "scaling and metrics as `contrastive_multiseed_v1` (reused, not regenerated).",
         "- Score = frozen logistic-regression logit (C = 0.01, refitted per fold, identical to the previous linear "
         "baseline) + gate × residual, residual = Linear(2048,16) → GELU → Dropout(0.1) → Linear(16,1).",
         "- **Fixed-Gate**: gate = sigmoid(−2.5) ≈ 0.076 constant. **Adaptive-Gate**: gate = sigmoid(Linear(16,1)) on "
         "the same hidden activation, initialised to weight 0 / bias −2.5. Same residual initialisation, data, "
         "optimiser, loss (L_cls + 0.01 · mean correction²) and early stopping (validation L_cls).",
         "- 4 folds × 10 seeds × 2 variants = 80 runs. Previous PCA, logistic, Standard MLP and Contrastive MLP "
         "predictions reused after compatibility checks. Bootstrap: 2,000 resamples of the 10 test questions, "
         "identical draws for all methods (and identical to the previous experiment).", "",
         "## Four-fold mean results", "",
         "| Method | ROC-AUC | SD over seeds | Paired ranking | Level concordance |", "|---|---|---|---|---|"]
    for m in ALL_METHODS:
        sd = "— (deterministic)" if m in PREV_BASE else f3(o[f"{m}_roc_auc_sd_seeds"])
        L.append(f"| {LABEL[m]} | {f3(o[f'{m}_roc_auc_mean'])} | {sd} | {f3(o[f'{m}_paired_rank_rate_mean'])} | "
                 f"{f3(o[f'{m}_level_concordance_mean'])} |")
    L += ["", "## Paired question-bootstrap comparisons (four-fold mean ROC-AUC)", "",
          "| Comparison | Δ | 95% CI | CI includes 0 | replicates > 0 | between-seed SD of Δ | seeds won |",
          "|---|---|---|---|---|---|---|"]
    for a, b in COMPARISONS:
        k = f"{a}_minus_{b}"
        r = bs.loc[k]
        L.append(f"| {LABEL[a]} − {LABEL[b]} | {r['value']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
                 f"{'yes' if r['ci_includes_zero'] else 'no'} | {r['frac_replicates_gt_0']:.3f} | "
                 f"{r['between_seed_sd']:.4f} | {int(o[k + '_wins'])}/10 (ties {int(o[k + '_ties'])}) |")
    L += ["", "## By held-out scenario (mean over 10 seeds)", "",
          "| Held out | Adaptive | Fixed | Linear | Standard MLP | Contrastive MLP | PCA | Adaptive − Fixed (wins) | "
          "Adaptive − Linear (wins) |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in SUM.iterrows():
        L.append(f"| {r.heldout_scenario} | " + " | ".join(f3(r[f"{m}_roc_auc_mean"]) for m in ALL_METHODS) +
                 f" | {r['adaptive_gate_minus_fixed_gate_mean']:+.4f} ({int(r['adaptive_gate_minus_fixed_gate_wins'])}/10)"
                 f" | {r['adaptive_gate_minus_linear_mean']:+.4f} ({int(r['adaptive_gate_minus_linear_wins'])}/10) |")
    L += ["", "## Gate and residual behaviour (held-out test inputs)", "",
          "| Variant | mean gate | mean within-run gate SD | gate range over all runs | mean abs correction | "
          "mean abs linear logit | sign changes vs linear (of 4,800 scores) |", "|---|---|---|---|---|---|---|"]
    for m in NEW:
        g = G[G.method == m]
        L.append(f"| {LABEL[m]} | {g.gate_mean.mean():.5f} | {g.gate_sd.mean():.2e} | [{g.gate_min.min():.5f}, "
                 f"{g.gate_max.max():.5f}] | {g.mean_abs_correction.mean():.4f} | {g.mean_abs_linear_score.mean():.3f} | "
                 f"{int(g.sign_changes_vs_linear.sum())} |")
    dd = D.groupby("method")[["best_epoch", "stop_epoch", "best_val_cls_loss"]].agg(["mean", "min", "max"])
    L += ["", "## Training diagnostics", "", "| Variant | best epoch mean [min, max] | stop epoch mean [min, max] | "
          "best validation L_cls mean [min, max] | early-stopped |", "|---|---|---|---|---|"]
    for m in NEW:
        r = dd.loc[m]
        L.append(f"| {LABEL[m]} | {r[('best_epoch', 'mean')]:.1f} [{int(r[('best_epoch', 'min')])}, "
                 f"{int(r[('best_epoch', 'max')])}] | {r[('stop_epoch', 'mean')]:.1f} [{int(r[('stop_epoch', 'min')])}, "
                 f"{int(r[('stop_epoch', 'max')])}] | {r[('best_val_cls_loss', 'mean')]:.4f} "
                 f"[{r[('best_val_cls_loss', 'min')]:.4f}, {r[('best_val_cls_loss', 'max')]:.4f}] | "
                 f"{int(D[D.method == m].early_stopped.sum())}/40 |")
    L += ["", "![ROC-AUC by held-out scenario](auc_comparison.png)", "", "![Seed stability](seed_stability.png)", "",
          "![Adaptive gate distribution](gate_distribution.png)"]
    intro = HERE / "INTERPRETATION.md"
    if intro.exists():
        L += ["", intro.read_text().strip()]
    L += ["", "## Files", "", "`gated_metrics.csv` (all six methods, per fold × seed; `source` marks reused rows), "
          "`gated_predictions.csv` (every test score; new rows also hold linear score, gate, residual, correction), "
          "`gated_training_diagnostics.csv`, `gated_training_curves.csv`, `gated_comparisons.csv`, `gated_summary.csv`, "
          "`gated_bootstrap.csv` (summaries + 2,000 replicates with sampled question keys), `gate_analysis.csv`, "
          "`experiment_config.json`, figures, `run_gated_residual_v2.py`. Feature cache: "
          f"`{rel(PV.FEATURES)}` (not duplicated).", ""]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- commands
def setup():
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(TORCH_THREADS)


def check():
    torch, nn, F, FrozenLinear, GatedResidual = build()
    assert (HIDDEN, DROPOUT, GATE_BIAS_INIT, REG_COEF) == (16, 0.1, -2.5, 0.01)
    assert (LR, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE, MIN_IMPROVEMENT, GRADIENT_CLIP_NORM) == (0.001, 0.01, 120, 20, 1e-5, 1.0)
    lin = FrozenLinear(np.zeros(2048), 0.0)
    a, f = GatedResidual(2048, lin, True), GatedResidual(2048, lin, False)
    assert [n for n, _ in a.named_parameters()] == ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "gate.weight",
                                                    "gate.bias"]
    assert [n for n, _ in f.named_parameters()] == ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"]
    assert a.fc1.out_features == 16 and a.fc2.in_features == 16 and a.drop.p == 0.1
    assert a.gate.weight.abs().sum().item() == 0 and a.gate.bias.item() == -2.5
    cfg, P, M = verify_previous()
    src = PV.verify_sources()
    print("check PASS: previous experiment verified (script, cache, config, predictions); architecture asserted;",
          f"benchmark config {src['cfg']['config_hash'][:12]}")


def smoke():
    setup()
    check()
    cfg, P, M = verify_previous()
    src, pairs, Xc, Xp, feat = PV.load_data()
    a = fold_run(1, "SCT-A", pairs, Xc, Xp, P, [SEEDS[0]])
    b = fold_run(1, "SCT-A", pairs, Xc, Xp, P, [SEEDS[0]], verbose=False)
    assert [r["score"] for r in a[1]] == [r["score"] for r in b[1]], "repeat not bit-identical"
    print("smoke PASS: fold 1 seed 11 both variants; repeat bit-identical;", a[5])


def run():
    import pandas as pd
    setup()
    check()
    t0 = time.time()
    cfg, P, M = verify_previous()
    src, pairs, Xc, Xp, feat = PV.load_data()
    assert feat["features_sha256"] == cfg["representation"]["features_sha256"]
    allm, allp, alld, allc, allg, infos = [], [], [], [], [], []
    for f, held in enumerate(PV.SCENARIOS, start=1):
        m, p, d, c, g, info = fold_run(f, held, pairs, Xc, Xp, P, SEEDS)
        allm += m
        allp += p
        alld += d
        allc += c
        allg += g
        infos.append(info)
        print(f"fold {f} done: {len(alld)}/80 neural runs complete", flush=True)
    assert len(alld) == 80
    prev_m, prev_p = previous_rows(P, M)
    Mdf = pd.DataFrame(allm + prev_m)
    Pdf = pd.concat([pd.DataFrame(allp), prev_p], ignore_index=True)
    for f in range(1, 5):
        for meth in NEW + PREV_NEURAL:
            assert sorted(Mdf[(Mdf.fold == f) & (Mdf.method == meth)].seed) == SEEDS
    assert len(Pdf) == (80 + 80 + 8) * 60 and np.isfinite(Pdf.score).all()
    # metrics recompute from stored predictions (new rows)
    arr = run_arrays(Pdf)
    lo = np.array([3 * q + a for q in range(10) for a, b in [(0, 1), (0, 2), (1, 2)]])
    hi = np.array([3 * q + b for q in range(10) for a, b in [(0, 1), (0, 2), (1, 2)]])
    for r in allm:
        a = arr[(r["method"], r["seed"])][PV.SCENARIOS.index(r["heldout_scenario"])]
        sc, sp = a[:, :, 0].ravel(), a[:, :, 1].ravel()
        assert abs(PV.auc_np(sc, sp) - r["roc_auc"]) < 1e-12
        assert abs(PV.paired_rate(sc, sp) - r["paired_rank_rate"]) < 1e-12
        assert abs(PV.level_conc(sp, lo, hi) - r["level_concordance"]) < 1e-12
    point, reps, draws, prev_check = bootstrap(Pdf)
    pb = pd.read_csv(PREV_DIR / "multiseed_bootstrap.csv")
    pb = pb[(pb.record_type == "replicate") & (pb.comparison == "contrastive_minus_standard_neural")].sort_values(
        "replicate")
    assert np.allclose(pb.value.to_numpy(), prev_check, atol=1e-12), "bootstrap draws differ from previous experiment"
    assert list(pb.sampled_question_keys) == draws
    write_outputs(src, Mdf, Pdf, pd.DataFrame(alld), pd.DataFrame(allc), pd.DataFrame(allg), infos, point, reps,
                  draws, time.time() - t0)
    readback()
    print("run complete:", json.dumps({k: round(v, 4) for k, v in point.items()}))


def readback():
    import pandas as pd
    for f in OUTPUTS:
        if f == "run_log.txt":
            continue
        p = HERE / f
        assert p.exists() and p.stat().st_size > 0, f"missing {f}"
        if f.endswith(".csv"):
            assert len(pd.read_csv(p)) > 0
        elif f.endswith(".json"):
            json.loads(p.read_text())
    assert len(pd.read_csv(HERE / "gated_training_diagnostics.csv")) == 80
    assert len(pd.read_csv(HERE / "gated_metrics.csv")) == 80 + 80 + 8
    assert len(pd.read_csv(HERE / "gate_analysis.csv")) == 80
    b = pd.read_csv(HERE / "gated_bootstrap.csv")
    assert (b.record_type == "summary").sum() == 5 and (b.record_type == "replicate").sum() == 5 * N_BOOTSTRAP
    print("read-back PASS")


def package():
    readback()
    files = [f for f in OUTPUTS + ["INTERPRETATION.md"] if (HERE / f).exists()]
    z = HERE / ZIP_NAME
    assert not z.exists(), f"{z} exists; refusing to overwrite"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(HERE / f, f"ASIM_GATED_RESIDUAL_V2/{f}")
    with zipfile.ZipFile(z) as zf:
        assert zf.testzip() is None
        assert {n.split("/", 1)[1] for n in zf.namelist()} == set(files)
        for f in files:
            assert hashlib.sha256(zf.read(f"ASIM_GATED_RESIDUAL_V2/{f}")).hexdigest() == sha_file(HERE / f)
    print(f"ZIP verified: {z} ({z.stat().st_size / 1e6:.2f} MB, {len(files)} files)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"check": check, "smoke": smoke, "run": run, "package": package}.get(cmd, lambda: (_ for _ in ()).throw(
        SystemExit(__doc__)))()
