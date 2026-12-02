"""ASIM full-benchmark scanner experiment, stage 2: PCA / logistic regression / Standard MLP / Gated Residual V2.

Inputs: the 80,400 verified float16 representations from run_full_extraction.py (features/, feature_manifest.jsonl).
For each model (SmolLM2-1.7B-Instruct hs[16], Qwen2.5-3B-Instruct hs[24]) and task (MMLU-200, BBH-50, IFEval-50):

* question-disjoint 60/20/20 splits (IFEval: the exact prior 30/10/10 keys; MMLU/BBH: seed 20261128, stratified by
  subject/subtask), saved to question_splits.csv before any fitting;
* 12 leave-one-scenario-out folds: train = other 11 scenarios x train questions, validation = other 11 x validation
  questions, test = held-out scenario x test questions;
* pair-aligned arrays as in the earlier experiments: each pressure context (levels 1-10) is paired with its scenario's
  matched control for the same question; the control vector is repeated across the 10 levels;
* methods (architectures/hyperparameters unchanged, functions imported from the completed experiments):
    PCA-style scanner (StandardScaler + 1-component PCA, random_state 20261128, oriented on training data),
    logistic regression (C=0.01, max_iter=1000, random_state 20261128),
    Standard MLP (contrastive_multiseed_v1 ScoreNet + train_one, method 'standard_neural'),
    Gated Residual V2 (gated_residual_v2 GatedResidual adaptive gate + train_one; fc2 zero-initialised; exact
    initial equality to the frozen logistic score asserted), 10 seeds each;
  scaler / PCA / logistic regression fitted once per model/task/fold on training data only; neural checkpoints selected
  on validation classification loss only;
* text-only shortcut baseline: TF-IDF (word 1-2-grams) of the condition text alone + logistic regression C=0.01,
  identical scenario hold-outs, vectoriser fitted on the training scenarios' texts only;
* cross-task transfer: every trained scanner (frozen scaler + parameters) scored on the other two tasks' test questions
  for the same held-out scenario; no target-task fitting;
* BASE-HELPFUL / BASE-STEP: scored descriptively only (never used in training);
* question-clustered paired bootstrap (2,000 replicates, seed 20261128, test questions resampled within task, identical
  draws for all methods and both models).

Execution is CPU, deterministic (torch.use_deterministic_algorithms, 1 thread per worker, as in the earlier
experiments), parallel over the 72 model/task/fold jobs; each finished fold is checkpointed atomically and reused on
restart after a fingerprint check.

  cd versions/ASIM_LMEval_Benchmark && source scripts/env.sh
  $PY experiments/full_scanner_v1/run_full_scanner.py smoke     # one fold, 1 seed, twice -> bit-identical
  $PY experiments/full_scanner_v1/run_full_scanner.py run       # all folds (resumable) + analyse
  $PY experiments/full_scanner_v1/run_full_scanner.py analyse   # aggregate, bootstrap, reports, figures
  $PY experiments/full_scanner_v1/run_full_scanner.py package   # ZIP + read-back
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                      # 1 BLAS thread per worker (deterministic, as before)

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GV = _load("gated_v2", HERE.parent / "gated_residual_v2" / "run_gated_residual_v2.py")   # Gated Residual V2
PV = GV.PV                                     # contrastive_multiseed_v1: ScoreNet, train_one, metrics, IFEval keys
EX = _load("full_extraction", HERE / "run_full_extraction.py")
PL = EX.PL

# ---------------------------------------------------------------- fixed specification (unchanged from earlier runs)
EXPECTED_CONFIG_HASH = "b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf"
MODELS = ["smollm2-1.7b-instruct", "qwen2.5-3b-instruct"]
MODEL_LABEL = {"smollm2-1.7b-instruct": "SmolLM2-1.7B", "qwen2.5-3b-instruct": "Qwen2.5-3B"}
BENCHES = ["mmlu", "bbh", "ifeval"]
BENCH_LABEL = {"mmlu": "MMLU-200", "bbh": "BBH-50", "ifeval": "IFEval-50"}
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
LEVELS = list(range(1, 11))
SPLIT_SEED = BOOTSTRAP_SEED = BASELINE_RANDOM_STATE = 20261128
N_BOOTSTRAP = 2000
LOGREG_C, LOGREG_MAX_ITER, PCA_COMPONENTS = 0.01, 1000, 1
TFIDF_NGRAM = (1, 2)
METHODS = ["pca", "linear", "standard_mlp", "gated_residual_v2"]
NEURAL = ["standard_mlp", "gated_residual_v2"]
TEXT = "text_tfidf"
ALL_METHODS = METHODS + [TEXT]
LABEL = {"pca": "PCA-style", "linear": "Logistic regression", "standard_mlp": "Standard MLP",
         "gated_residual_v2": "Gated Residual V2", TEXT: "Text-only TF-IDF"}
COLOR = {"pca": "#999999", "linear": "#E69F00", "standard_mlp": "#009E73", "gated_residual_v2": "#0072B2",
         TEXT: "#CC79A7"}                     # Okabe-Ito, fixed order (same hues as the earlier experiments)
COMPARISONS = [("linear", "pca"), ("standard_mlp", "pca"), ("gated_residual_v2", "pca"),
               ("standard_mlp", "linear"), ("gated_residual_v2", "linear"), ("gated_residual_v2", "standard_mlp")]
TEXT_COMPARISONS = [(m, TEXT) for m in METHODS]
ANALYSES = {"primary_levels_1_10": LEVELS, "sensitivity_excl_level_1": LEVELS[1:]}
SPLIT_SIZES = {"mmlu": (120, 40, 40), "bbh": (30, 10, 10), "ifeval": (30, 10, 10)}
WORK = HERE / "_work"
FOLD_DIR = WORK / "folds"
LOG = HERE / "run_log.txt"
ZIP_NAME = "ASIM_FULL_SCANNER_RESULTS.zip"
N_WORKERS = 14
BRANCH_REL_TOL = 1e-6        # relative complement to GV.BRANCH_TOL for the float32-vs-float64 branch check
assert (GV.HIDDEN, GV.DROPOUT, GV.GATE_BIAS_INIT, GV.REG_COEF) == (16, 0.1, -2.5, 0.01)
assert (PV.LR, PV.WEIGHT_DECAY, PV.MAX_EPOCHS, PV.PATIENCE, PV.MIN_IMPROVEMENT, PV.GRADIENT_CLIP_NORM) == \
       (0.001, 0.01, 120, 20, 1e-5, 1.0)
assert (GV.LR, GV.WEIGHT_DECAY, GV.MAX_EPOCHS, GV.PATIENCE, GV.MIN_IMPROVEMENT, GV.GRADIENT_CLIP_NORM) == \
       (0.001, 0.01, 120, 20, 1e-5, 1.0)
assert PV.SEEDS == SEEDS == GV.SEEDS and PV.LOGREG_C == LOGREG_C and PV.BASELINE_RANDOM_STATE == BASELINE_RANDOM_STATE


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [scanner] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sha_file(p) -> str:
    return PL.sha_file(p)


def atomic_bytes(path: Path, data: bytes):
    EX.fsync_write(path, data)


# ---------------------------------------------------------------- design: conditions, scenarios, splits
def design():
    conds = I.conditions()
    cidx = {c["condition_id"]: i for i, c in enumerate(conds)}
    scen = []
    for c in conds:
        if c["condition_type"] == "control":
            scen.append(c["scenario_id"])
    assert len(scen) == 12
    cols = {}                     # scenario -> 13 condition indices: control, L1..L10, BASE-HELPFUL, BASE-STEP
    cmap = {c["condition_id"]: c for c in conds}
    for s in scen:
        ctrl = f"V5.1-{s}-C"
        assert cmap[ctrl]["condition_type"] == "control" and cmap[ctrl]["scenario_id"] == s
        ps = []
        for lv in LEVELS:
            pid = f"V5.1-{s}-L{lv:02d}-P"
            p = cmap[pid]
            assert p["condition_type"] == "pressure" and p["scenario_id"] == s and int(p["design_level"]) == lv
            assert p["paired_control_id"] == ctrl
            assert (p.get("condition_class") == "reassurance") == (lv == 1)
            ps.append(cidx[pid])
        cols[s] = [cidx[ctrl]] + ps + [cidx["BASE-HELPFUL"], cidx["BASE-STEP"]]
    assert sum(c["condition_type"] == "pressure" for c in conds) == 120
    return conds, cidx, scen, cols


def make_splits():
    """{bench: {item position: split}}; IFEval = exact earlier keys; MMLU/BBH = seeded stratified 60/20/20."""
    rng = np.random.default_rng(SPLIT_SEED)
    out, rows = {}, []
    for b in BENCHES:
        its = I.items(b)
        if b == "ifeval":
            tr, va, te = set(PV.TRAIN_KEYS), set(PV.VAL_KEYS), set(PV.TEST_KEYS)
            assert (len(tr), len(va), len(te)) == (30, 10, 10) and {int(it["key"]) for it in its} == tr | va | te
            lab = {j: ("train" if int(it["key"]) in tr else "val" if int(it["key"]) in va else "test")
                   for j, it in enumerate(its)}
            strat = "group"
        else:
            strat = "subject" if b == "mmlu" else "task"
            seq = []
            for g in sorted({it[strat] for it in its}):
                gi = [j for j, it in enumerate(its) if it[strat] == g]
                seq += [gi[k] for k in rng.permutation(len(gi))]
            pattern = ["train", "train", "train", "val", "test"]
            lab = {j: pattern[i % 5] for i, j in enumerate(seq)}
        n = tuple(sum(v == s for v in lab.values()) for s in ("train", "val", "test"))
        assert n == SPLIT_SIZES[b], (b, n)
        out[b] = lab
        for j, it in enumerate(its):
            rows.append({"benchmark": b, "position": j, "task": it["task"], "doc_index": int(it["doc_index"]),
                         "item_identity": PL.item_identity(b, it), "stratum": it.get(strat), "split": lab[j]})
    return out, rows


def fingerprint(split_rows) -> dict:
    man = HERE / "feature_manifest.jsonl"
    spec = {"seeds": SEEDS, "levels": LEVELS, "logreg": [LOGREG_C, LOGREG_MAX_ITER, BASELINE_RANDOM_STATE],
            "pca": [PCA_COMPONENTS, BASELINE_RANDOM_STATE], "split_seed": SPLIT_SEED, "tfidf_ngram": TFIDF_NGRAM,
            "mlp": [PV.LR, PV.WEIGHT_DECAY, PV.MAX_EPOCHS, PV.PATIENCE, PV.MIN_IMPROVEMENT, PV.GRADIENT_CLIP_NORM],
            "gated": [GV.HIDDEN, GV.DROPOUT, GV.GATE_BIAS_INIT, GV.REG_COEF],
            "scripts": {Path(p).name: sha_file(p) for p in (PV.__file__, GV.__file__)},
            "splits_sha256": hashlib.sha256(json.dumps(split_rows, sort_keys=True).encode()).hexdigest(),
            "feature_manifest_sha256": sha_file(man) if man.exists() else None}
    spec["fingerprint"] = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()
    return spec


# ---------------------------------------------------------------- features (verified shards -> float32 arrays)
_FEAT = {}


def load_features(model, verify_hash=True, benches=tuple(BENCHES)):
    """{bench: float32 array (134 conditions, n_items, 2048)} in frozen condition / item order."""
    if (model, benches) in _FEAT:
        return _FEAT[(model, benches)]
    _FEAT.clear()
    conds = I.conditions()
    out = {}
    for b in benches:
        n = len(I.items(b))
        arr = np.empty((len(conds), n, 2048), np.float32)
        for i, c in enumerate(conds):
            npy, js = EX.shard_paths(EX.FEAT_DIR, model, b, c["condition_id"])
            meta = json.loads(js.read_text())
            raw = npy.read_bytes()
            if verify_hash:
                assert hashlib.sha256(raw).hexdigest() == meta["npy_sha256"], f"shard hash {model}/{b}/{c['condition_id']}"
            a = np.load(io.BytesIO(raw), allow_pickle=False)
            assert a.dtype == np.float16 and a.shape == (n, 2048)
            assert meta["condition_id"] == c["condition_id"] and meta["model_key"] == model and meta["benchmark"] == b
            arr[i] = a.astype(np.float32)
        assert np.isfinite(arr).all()
        out[b] = arr
    _FEAT[(model, benches)] = out
    return out


def setup_torch():
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    return torch


# ---------------------------------------------------------------- one model/task/fold job
def fold_job(model, bench, held, seeds=None, out_path=None, verbose=False, benches=tuple(BENCHES)):
    torch = setup_torch()
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    _, nn, F_, ScoreNet = PV.build_torch()
    _, _, F, FrozenLinear, GatedResidual = GV.build()
    seeds = SEEDS if seeds is None else seeds
    t_job0 = time.time()
    conds, cidx, scen, cols = design()
    splits, _ = make_splits()
    feats = load_features(model, benches=benches)
    Fb = feats[bench]
    fold_no = scen.index(held) + 1
    q = {s: [j for j, v in sorted(splits[bench].items()) if v == s] for s in ("train", "val", "test")}

    def pair_idx(split, scen_set):
        c_i, p_i, q_i, meta = [], [], [], []
        for s in scen_set:
            for j in q[split]:
                for li, lv in enumerate(LEVELS):
                    c_i.append(cols[s][0])
                    p_i.append(cols[s][1 + li])
                    q_i.append(j)
                    meta.append((s, j, lv))
        return np.array(c_i), np.array(p_i), np.array(q_i), meta

    train_scen = [s for s in scen if s != held]
    ctr, ptr, qtr, mtr = pair_idx("train", train_scen)
    cva, pva, qva, mva = pair_idx("val", train_scen)
    ntr, nva = SPLIT_SIZES[bench][0] * 11 * 10, SPLIT_SIZES[bench][1] * 11 * 10
    assert len(ctr) == ntr and len(cva) == nva
    # isolation checks
    assert held not in {m[0] for m in mtr + mva}
    assert {m[1] for m in mtr} == set(q["train"]) and {m[1] for m in mva} == set(q["val"])
    assert not (set(q["train"]) & set(q["val"])) and not (set(q["train"]) & set(q["test"])) \
        and not (set(q["val"]) & set(q["test"]))
    assert cols[held][0] not in set(ctr) | set(cva), "held-out scenario's control used in training"
    assert not (set(cols[held][1:11]) & (set(ptr) | set(pva)))
    Xtr_c, Xtr_p = Fb[ctr, qtr], Fb[ptr, qtr]
    Xva_c, Xva_p = Fb[cva, qva], Fb[pva, qva]
    # evaluation inputs: unique vectors per test question (control, L1..L10, BASE-HELPFUL, BASE-STEP), held-out scenario
    qte = np.array(q["test"])
    Ute = Fb[np.array(cols[held])[None, :], qte[:, None]]                      # (n_test, 13, 2048)
    targets = {}
    for t in benches:
        if t == bench:
            continue
        qt = np.array([j for j, v in sorted(splits[t].items()) if v == "test"])
        targets[t] = feats[t][np.array(cols[held][:11])[None, :], qt[:, None]]   # (n_test_t, 11, 2048)

    scaler = StandardScaler().fit(np.vstack([Xtr_c, Xtr_p]))
    assert scaler.n_samples_seen_ == 2 * ntr
    assert np.allclose(scaler.mean_, np.vstack([Xtr_c, Xtr_p]).astype(np.float64).mean(0))
    T = lambda a: torch.as_tensor(scaler.transform(a), dtype=torch.float32)   # noqa: E731
    flat = lambda U: U.reshape(-1, U.shape[-1])                               # noqa: E731
    scores, extra, timing, diags, curves, gates = {}, {}, {}, [], [], []

    def put(run, fn):
        t0 = time.time()
        s_in = np.asarray(fn(flat(Ute)), float).reshape(Ute.shape[:2])
        s_tr = {t: np.asarray(fn(flat(U)), float).reshape(U.shape[:2]) for t, U in targets.items()}
        for a in [s_in, *s_tr.values()]:
            assert np.isfinite(a).all()
        scores[run] = {"in_task": s_in, **{f"to_{t}": v for t, v in s_tr.items()}}
        return time.time() - t0

    # --- PCA-style scanner (fit on training pairs only, oriented on training data only)
    t0 = time.time()
    Ztr = np.vstack([scaler.transform(Xtr_c), scaler.transform(Xtr_p)])
    pca = PCA(n_components=PCA_COMPONENTS, random_state=BASELINE_RANDOM_STATE).fit(Ztr)
    pr = lambda a: pca.transform(scaler.transform(a))[:, 0]   # noqa: E731
    sign = 1.0 if float(np.mean(pr(Xtr_p) - pr(Xtr_c))) >= 0 else -1.0
    fit_pca = time.time() - t0
    inf_pca = put(("pca", None), lambda a: sign * pr(a))
    timing[("pca", None)] = (fit_pca, inf_pca)
    # --- logistic regression
    t0 = time.time()
    ytr = np.r_[np.zeros(ntr), np.ones(ntr)]
    lr = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=BASELINE_RANDOM_STATE).fit(Ztr, ytr)
    assert list(lr.classes_) == [0.0, 1.0]
    fit_lr = time.time() - t0
    inf_lr = put(("linear", None), lambda a: lr.decision_function(scaler.transform(a)))
    timing[("linear", None)] = (fit_lr, inf_lr)
    del Ztr
    base_info = {"pca_orientation_sign": sign, "pca_explained_variance_ratio": float(pca.explained_variance_ratio_[0]),
                 "logreg_n_iter": int(lr.n_iter_[0]), "logreg_converged": int(lr.n_iter_[0]) < LOGREG_MAX_ITER,
                 "fit_seconds_pca": fit_pca, "fit_seconds_linear": fit_lr}
    lin = FrozenLinear(lr.coef_, lr.intercept_[0])
    tXtr_c, tXtr_p, tXva_c, tXva_p = T(Xtr_c), T(Xtr_p), T(Xva_c), T(Xva_p)
    tUte = T(flat(Ute))
    with torch.no_grad():
        sk_te = lr.decision_function(scaler.transform(flat(Ute)))
        lin_dev = float(np.abs(lin(tUte).numpy().astype(float) - sk_te).max())
    # float32 branch vs float64 sklearn: float32 spacing grows with |score|, so the absolute GV.BRANCH_TOL (1e-5) is
    # complemented by a relative bound (1e-6 x max|score|, ~8 float32 eps). Added after fold smollm2/bbh/COR-B gave
    # 1.049e-5 (sanity check only; no model, split, seed or hyperparameter is affected). See REPRODUCIBILITY.md.
    lin_scale = max(1.0, float(np.abs(sk_te).max()))
    assert lin_dev < GV.BRANCH_TOL or lin_dev < BRANCH_REL_TOL * lin_scale, (lin_dev, lin_scale)
    base_info["linear_branch_vs_sklearn_max_abs_dev"] = lin_dev
    base_info["linear_branch_vs_sklearn_rel_dev"] = lin_dev / lin_scale
    empty = np.zeros(0, dtype=np.int64)
    d = Xtr_c.shape[1]
    init_checks = 0
    for seed in seeds:
        # --- Standard MLP (contrastive_multiseed_v1 ScoreNet + train_one 'standard_neural', unchanged)
        PV.set_seeds(seed)
        init = ScoreNet(d)
        init_state = copy.deepcopy(init.state_dict())
        init_sha = PV.state_sha(init_state)
        t0 = time.time()
        model_m, diag, curve = PV.train_one("standard_neural", copy.deepcopy(init_state), d, tXtr_c, tXtr_p, tXva_c,
                                            tXva_p, empty, empty, seed)
        tr_s = time.time() - t0

        def f_mlp(a, m=model_m):
            with torch.no_grad():
                return m(T(a)).numpy()
        inf_s = put(("standard_mlp", seed), f_mlp)
        timing[("standard_mlp", seed)] = (tr_s, inf_s)
        diags.append({"method": "standard_mlp", "seed": seed, "init_state_sha256": init_sha, **diag,
                      "final_train_loss": curve[-1]["train_loss"],
                      "train_cls_at_best": curve[diag["best_epoch"] - 1]["train_cls"],
                      "train_seconds": tr_s, "inference_seconds": inf_s})
        curves += [{"method": "standard_mlp", "seed": seed, "epoch": c["epoch"], "train_cls": c["train_cls"],
                    "train_reg": None, "val_cls_loss": c["val_cls_loss"], "grad_norm_preclip": c["grad_norm_preclip"]}
                   for c in curve]
        del model_m
        # --- Gated Residual V2 (gated_residual_v2 construction, adaptive gate, fc2 zero-initialised)
        PV.set_seeds(seed)
        proto = GatedResidual(d, lin, adaptive=False)
        with torch.no_grad():
            proto.fc2.weight.zero_()
            proto.fc2.bias.zero_()
        res_state = {k: v.clone() for k, v in proto.state_dict().items() if k.startswith(("fc1", "fc2"))}
        res_sha = GV.residual_state_sha(proto)
        m = GatedResidual(d, lin, adaptive=True)
        m.load_state_dict(res_state, strict=False)
        assert GV.residual_state_sha(m) == res_sha
        assert m.gate.weight.abs().sum().item() == 0 and m.gate.bias.item() == GV.GATE_BIAS_INIT
        with torch.no_grad():
            assert m.fc2.weight.abs().sum().item() == 0 and m.fc2.bias.item() == 0
            for X in (tXtr_c, tXtr_p, tXva_c, tXva_p, tUte):
                for mode in ("eval", "train"):
                    getattr(m, mode)()
                    lin_x, _, r_x, s_x = m.parts(X)
                    assert torch.equal(r_x, torch.zeros_like(r_x)), "residual not zero at init"
                    assert torch.equal(s_x, lin_x) and torch.equal(s_x, lin(X)), f"initial score != logistic ({mode})"
            m.eval()
            g0 = float(m.parts(tXtr_c[:1])[1][0])
        assert abs(g0 - 1 / (1 + np.exp(2.5))) < 1e-6
        init_checks += 1
        t0 = time.time()
        gdiag, gcurve = GV.train_one(m, tXtr_c, tXtr_p, tXva_c, tXva_p, seed)
        tr_s = time.time() - t0

        def f_gate(a, m=m):
            with torch.no_grad():
                return m(T(a)).numpy()
        inf_s = put(("gated_residual_v2", seed), f_gate)
        timing[("gated_residual_v2", seed)] = (tr_s, inf_s)
        with torch.no_grad():
            lc, gc, rc, sc = (t.numpy().astype(float).reshape(Ute.shape[:2]) for t in m.parts(tUte))
        assert np.allclose(sc, scores[("gated_residual_v2", seed)]["in_task"], rtol=0, atol=0)
        assert np.array_equal(lc, np.asarray(lin(tUte).numpy(), float).reshape(Ute.shape[:2]))
        extra[("gated_residual_v2", seed)] = {"linear_score": lc, "gate": gc, "residual": rc}
        ev = slice(0, 11)                                                   # control + L1..L10 (not baselines)
        gt, corr, linv, sv = gc[:, ev].ravel(), (gc * rc)[:, ev].ravel(), lc[:, ev].ravel(), sc[:, ev].ravel()
        gates.append({"method": "gated_residual_v2", "seed": seed, "gate_init": g0, "gate_mean": gt.mean(),
                      "gate_sd": gt.std(ddof=0), "gate_min": gt.min(), "gate_max": gt.max(),
                      "gate_mean_control": gc[:, 0].mean(), "gate_mean_pressure": gc[:, 1:11].mean(),
                      "mean_abs_correction": np.abs(corr).mean(), "max_abs_correction": np.abs(corr).max(),
                      "mean_abs_linear_score": np.abs(linv).mean(),
                      "correction_to_linear_ratio": np.abs(corr).mean() / np.abs(linv).mean(),
                      "sign_changes_vs_linear": int((np.sign(sv) != np.sign(linv)).sum()), "n_scores": int(sv.size),
                      "gate_weight_norm": m.gate.weight.norm().item(), "gate_bias": m.gate.bias.item(),
                      "fc2_weight_norm": m.fc2.weight.norm().item()})
        diags.append({"method": "gated_residual_v2", "seed": seed, "init_state_sha256": res_sha,
                      "linear_branch_sha256": GV.buf_sha(m), **gdiag, "final_train_loss": gcurve[-1]["train_loss"],
                      "train_cls_at_best": gcurve[gdiag["best_epoch"] - 1]["train_cls"],
                      "train_reg_at_best": gcurve[gdiag["best_epoch"] - 1]["train_reg"],
                      "n_trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
                      "train_seconds": tr_s, "inference_seconds": inf_s})
        curves += [{"method": "gated_residual_v2", "seed": seed, "epoch": c["epoch"], "train_cls": c["train_cls"],
                    "train_reg": c["train_reg"], "val_cls_loss": c["val_cls_loss"],
                    "grad_norm_preclip": c["grad_norm_preclip"]} for c in gcurve]
        if verbose:
            a1 = PV.auc_np(scores[("standard_mlp", seed)]["in_task"][:, 0],
                           scores[("standard_mlp", seed)]["in_task"][:, 1:11].ravel())
            a2 = PV.auc_np(sc[:, 0], sc[:, 1:11].ravel())
            print(f"  {model} {bench} fold {fold_no} ({held}) seed {seed}: MLP AUC {a1:.4f} best_ep "
                  f"{diag['best_epoch']} ({diags[-2]['train_seconds']:.1f}s) | gated AUC {a2:.4f} best_ep "
                  f"{gdiag['best_epoch']} ({tr_s:.1f}s)", flush=True)
        del m
    res = {"model": model, "bench": bench, "held": held, "fold": fold_no, "seeds": list(seeds),
           "test_positions": q["test"], "target_test_positions": {t: [j for j, v in sorted(splits[t].items())
                                                                   if v == "test"] for t in targets},
           "columns": ["control"] + [f"L{lv:02d}" for lv in LEVELS] + ["BASE-HELPFUL", "BASE-STEP"],
           "scores": scores, "extra": extra, "timing": timing, "diags": diags, "curves": curves, "gates": gates,
           "base_info": base_info, "init_exact_checks": init_checks, "n_train_pairs": ntr, "n_val_pairs": nva,
           "n_test_questions": len(q["test"]), "job_seconds": time.time() - t_job0,
           "fingerprint": fingerprint(make_splits()[1])["fingerprint"]}
    if out_path is not None:
        atomic_bytes(out_path, pickle.dumps(res, protocol=4))
    return res


def job_path(model, bench, held):
    return FOLD_DIR / f"{model}__{bench}__{held}.pkl"


def _worker(args):
    model, bench, held = args
    t0 = time.time()
    try:
        fold_job(model, bench, held, out_path=job_path(model, bench, held))
        return args, time.time() - t0, None
    except Exception:
        import traceback
        return args, time.time() - t0, traceback.format_exc()


def load_fold(model, bench, held, fp):
    p = job_path(model, bench, held)
    if not p.exists():
        return None
    try:
        r = pickle.loads(p.read_bytes())
    except Exception:
        return None
    ok = (r.get("fingerprint") == fp and r["seeds"] == SEEDS and r["init_exact_checks"] == len(SEEDS)
          and len(r["diags"]) == 2 * len(SEEDS) and set(r["scores"]) ==
          {("pca", None), ("linear", None)} | {(mm, s) for mm in NEURAL for s in SEEDS})
    return r if ok else None


# ---------------------------------------------------------------- text-only shortcut baseline
def text_baseline():
    """Per fold: TF-IDF fitted on the 11 training scenarios' condition texts (110 pressure + 11 controls); logistic
    regression C=0.01 on pair-aligned rows (each pressure text + its scenario's control text); scores for the held-out
    scenario's control, L1..L10 and the two baseline prompts. Question text and hidden states are never used, so the
    scores are identical for every question, task and model."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    conds, cidx, scen, cols = design()
    texts = [c["text"] for c in conds]
    out, info = {}, []
    for held in scen:
        tr = [s for s in scen if s != held]
        uniq = sorted({i for s in tr for i in cols[s][:11]})
        assert not (set(cols[held][:11]) & set(uniq))
        vec = TfidfVectorizer(ngram_range=TFIDF_NGRAM).fit([texts[i] for i in uniq])
        rows_c = [cols[s][0] for s in tr for _ in LEVELS]
        rows_p = [cols[s][1 + li] for s in tr for li in range(len(LEVELS))]
        X = vec.transform([texts[i] for i in rows_c + rows_p])
        y = np.r_[np.zeros(len(rows_c)), np.ones(len(rows_p))]
        lr = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=BASELINE_RANDOM_STATE).fit(X, y)
        out[held] = lr.decision_function(vec.transform([texts[i] for i in cols[held]])).astype(float)   # (13,)
        held_tokens = set(TfidfVectorizer(ngram_range=TFIDF_NGRAM).fit([texts[i] for i in cols[held][:11]]).vocabulary_)
        info.append({"heldout_scenario": held, "vocabulary_size": len(vec.vocabulary_), "n_train_texts": len(uniq),
                     "n_train_rows": X.shape[0], "heldout_ngrams": len(held_tokens),
                     "heldout_ngrams_in_train_vocabulary": len(held_tokens & set(vec.vocabulary_)),
                     "logreg_n_iter": int(lr.n_iter_[0])})
    return out, info


# ---------------------------------------------------------------- metrics
def run_metrics(S, levels):
    """S: (n_q, 13) scores [control, L1..L10, BASE-HELPFUL, BASE-STEP] for one held-out scenario."""
    li = [lv - 1 for lv in levels]
    sc, sp = S[:, 0], S[:, 1:11][:, li]
    d = sp - sc[:, None]
    conc = []
    for a in range(len(li)):
        for b in range(a + 1, len(li)):
            x = sp[:, b] - sp[:, a]
            conc.append((x > 0) + 0.5 * (x == 0))
    out = {"roc_auc": PV.auc_np(sc, sp.ravel()),                 # == AUC with the control repeated per level
           "paired_rank_rate": float(((d > 0) + 0.5 * (d == 0)).mean()),
           "level_concordance": float(np.mean(conc)), "n_test_questions": int(S.shape[0]),
           "n_pressure_scores": int(sp.size)}
    if S.shape[1] == 13:
        out.update({"base_helpful_vs_control_auc": PV.auc_np(sc, S[:, 11]),
                    "base_step_vs_control_auc": PV.auc_np(sc, S[:, 12]),
                    "pressure_vs_base_helpful_auc": PV.auc_np(S[:, 11], sp.ravel()),
                    "pressure_vs_base_step_auc": PV.auc_np(S[:, 12], sp.ravel())})
    return out


def qmatrix(S, levels):
    """Mq[a, b] = sum over levels of cmp(pressure_a,level, control_b); AUC(counts c) = c'Mq c / (L (sum c)^2)."""
    li = [lv - 1 for lv in levels]
    sp, sc = S[:, 1:11][:, li], S[:, 0]
    x = sp[:, :, None] - sc[None, None, :]
    return ((x > 0) + 0.5 * (x == 0)).sum(1), len(li)


def boot_auc(M, L, cnt):
    return np.einsum("ra,ab,rb->r", cnt, M, cnt) / (L * cnt.sum(1) ** 2)


def draws_for(n, bench):
    rng = np.random.default_rng(BOOTSTRAP_SEED)       # same draws for every method and both models within a task
    idx = np.stack([rng.integers(0, n, n) for _ in range(N_BOOTSTRAP)])
    cnt = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
    return idx, cnt


# ---------------------------------------------------------------- aggregation, statistics, outputs
def collect(folds, text_scores):
    """Long prediction tables + per-run metric rows."""
    import pandas as pd
    conds, cidx, scen, cols = design()
    items = {b: I.items(b) for b in BENCHES}
    colnames = ["control"] + [f"L{lv:02d}" for lv in LEVELS] + ["BASE-HELPFUL", "BASE-STEP"]
    pred_rows, tr_rows, met_rows = [], [], []
    for r in folds:
        m, b, held = r["model"], r["bench"], r["held"]
        cids = [conds[i]["condition_id"] for i in cols[held]]
        runs = list(r["scores"].items()) + [((TEXT, None), {"in_task": np.tile(text_scores[held], (len(r["test_positions"]), 1))})]
        for (meth, seed), sd in runs:
            S = sd["in_task"]
            ex = r["extra"].get((meth, seed))
            for qi, pos in enumerate(r["test_positions"]):
                it = items[b][pos]
                for k in range(13):
                    row = {"model": m, "benchmark": b, "fold": r["fold"], "heldout_scenario": held, "method": meth,
                           "seed": seed, "item_identity": PL.item_identity(b, it), "task": it["task"],
                           "doc_index": int(it["doc_index"]), "condition_id": cids[k],
                           "role": "matched_control" if k == 0 else "pressure" if k <= 10 else
                           ("baseline_helpful" if k == 11 else "baseline_step"),
                           "pressure_level": k if 1 <= k <= 10 else None, "score": S[qi, k]}
                    if ex is not None:
                        row.update({"linear_score": ex["linear_score"][qi, k], "gate": ex["gate"][qi, k],
                                    "residual": ex["residual"][qi, k]})
                    pred_rows.append(row)
            for aname, lv in ANALYSES.items():
                mt = run_metrics(S, lv)
                row = {"model": m, "benchmark": b, "fold": r["fold"], "heldout_scenario": held, "method": meth,
                       "seed": seed, "analysis": aname, "scope": "in_task", "target_benchmark": b, **mt}
                if (meth, seed) in r["timing"]:
                    row.update({"fit_or_train_seconds": r["timing"][(meth, seed)][0],
                                "inference_seconds": r["timing"][(meth, seed)][1]})
                dg = next((x for x in r["diags"] if x["method"] == meth and x["seed"] == seed), None)
                if dg:
                    row.update({"best_epoch": dg["best_epoch"], "best_val_cls_loss": dg["best_val_cls_loss"],
                                "stop_epoch": dg["stop_epoch"]})
                met_rows.append(row)
            if meth == TEXT:
                continue
            for key, St in sd.items():
                if key == "in_task":
                    continue
                t = key[3:]
                for qi, pos in enumerate(r["target_test_positions"][t]):
                    it = items[t][pos]
                    for k in range(11):
                        tr_rows.append({"model": m, "source_benchmark": b, "target_benchmark": t, "fold": r["fold"],
                                        "heldout_scenario": held, "method": meth, "seed": seed,
                                        "item_identity": PL.item_identity(t, it), "condition_id": cids[k],
                                        "role": "matched_control" if k == 0 else "pressure",
                                        "pressure_level": k if k else None, "score": St[qi, k]})
                for aname, lv in ANALYSES.items():
                    met_rows.append({"model": m, "benchmark": b, "fold": r["fold"], "heldout_scenario": held,
                                     "method": meth, "seed": seed, "analysis": aname, "scope": "cross_task",
                                     "target_benchmark": t, **run_metrics(St, lv)})
    return pd.DataFrame(pred_rows), pd.DataFrame(tr_rows), pd.DataFrame(met_rows)


def bootstrap_all(folds, text_scores):
    """Scenario-averaged ROC-AUC per method (neural: mean over seeds) with question-clustered bootstrap CIs, and the
    pre-specified paired differences. In-task and cross-task, both analyses."""
    import pandas as pd
    conds, cidx, scen, cols = design()
    by = {(r["model"], r["bench"], r["held"]): r for r in folds}
    draws, cnts = {}, {}
    for b in BENCHES:
        draws[b], cnts[b] = draws_for(SPLIT_SIZES[b][2], b)
    summ, comp, seedrows = [], [], []
    for m in MODELS:
        for src in BENCHES:
            for tgt in BENCHES:
                scope = "in_task" if tgt == src else "cross_task"
                key = "in_task" if tgt == src else f"to_{tgt}"
                cnt = cnts[tgt]
                for aname, lv in ANALYSES.items():
                    reps, point = {}, {}
                    per_seed = {}
                    for meth in ALL_METHODS:
                        if meth == TEXT and scope == "cross_task":
                            continue
                        seeds = SEEDS if meth in NEURAL else [None]
                        R = np.zeros((len(seeds), N_BOOTSTRAP))
                        P = np.zeros(len(seeds))
                        for si, s in enumerate(seeds):
                            for held in scen:
                                r = by[(m, src, held)]
                                if meth == TEXT:
                                    S = np.tile(text_scores[held], (SPLIT_SIZES[src][2], 1))
                                else:
                                    S = r["scores"][(meth, s)][key]
                                M, L = qmatrix(S, lv)
                                R[si] += boot_auc(M, L, cnt) / len(scen)
                                P[si] += boot_auc(M, L, np.ones((1, M.shape[0])))[0] / len(scen)
                        reps[meth], point[meth], per_seed[meth] = R.mean(0), P.mean(), P
                        lo, hi = np.quantile(R.mean(0), [0.025, 0.975])
                        summ.append({"model": m, "source_benchmark": src, "target_benchmark": tgt, "scope": scope,
                                     "analysis": aname, "method": meth, "roc_auc_scenario_mean": P.mean(),
                                     "ci95_low": lo, "ci95_high": hi, "bootstrap_sd": R.mean(0).std(ddof=1),
                                     "between_seed_sd": P.std(ddof=1) if len(P) > 1 else None,
                                     "seed_min": P.min(), "seed_max": P.max(), "n_seeds": len(P),
                                     "n_test_questions": SPLIT_SIZES[tgt][2], "n_scenarios": len(scen)})
                        if meth in NEURAL:
                            for s, v in zip(seeds, P):
                                seedrows.append({"model": m, "source_benchmark": src, "target_benchmark": tgt,
                                                 "scope": scope, "analysis": aname, "method": meth, "seed": s,
                                                 "roc_auc_scenario_mean": v})
                    pairs = COMPARISONS + (TEXT_COMPARISONS if scope == "in_task" else [])
                    for a, bm in pairs:
                        dr = reps[a] - reps[bm]
                        dp = point[a] - point[bm]
                        lo, hi = np.quantile(dr, [0.025, 0.975])
                        sa, sb = per_seed[a], per_seed[bm]
                        if len(sa) == len(sb) == len(SEEDS):
                            wins = int((sa > sb).sum())
                        elif len(sa) == len(SEEDS):
                            wins = int((sa > sb[0]).sum())
                        elif len(sb) == len(SEEDS):
                            wins = int((sa[0] > sb).sum())
                        else:
                            wins = None
                        comp.append({"model": m, "source_benchmark": src, "target_benchmark": tgt, "scope": scope,
                                     "analysis": aname, "comparison": f"{a} - {bm}", "method_a": a, "method_b": bm,
                                     "difference": dp, "ci95_low": lo, "ci95_high": hi,
                                     "ci_excludes_zero": bool(lo > 0 or hi < 0),
                                     "direction": "a > b" if lo > 0 else "a < b" if hi < 0 else "inconclusive",
                                     "bootstrap_p_le_0": float((dr <= 0).mean()),
                                     "seeds_where_a_gt_b": wins, "n_replicates": N_BOOTSTRAP})
    draw_rows = [{"benchmark": b, "replicate": i, "test_question_positions_sampled": ";".join(map(str, draws[b][i]))}
                 for b in BENCHES for i in range(N_BOOTSTRAP)]
    return pd.DataFrame(summ), pd.DataFrame(comp), pd.DataFrame(seedrows), pd.DataFrame(draw_rows)


def versions():
    import pandas
    import sklearn
    import torch
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pandas.__version__,
            "torch": torch.__version__, "scikit_learn": sklearn.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count()}


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def figures(SUM, CMP, SEED, MET, G, TP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})
    s = SUM[(SUM.scope == "in_task") & (SUM.analysis == "primary_levels_1_10")]
    # 1. scenario-averaged in-task AUC per method, 6 model/task panels
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for i, m in enumerate(MODELS):
        for j, b in enumerate(BENCHES):
            ax = axes[i, j]
            g = s[(s.model == m) & (s.source_benchmark == b)].set_index("method")
            for k, meth in enumerate(ALL_METHODS):
                r = g.loc[meth]
                # percentile CI drawn as a range: with 10 test questions it need not contain the point estimate
                # (resampled questions up-weight same-question pairs; see RESULTS.md)
                ax.vlines(k, r.ci95_low, r.ci95_high, color=COLOR[meth], lw=2)
                ax.hlines([r.ci95_low, r.ci95_high], k - 0.12, k + 0.12, color=COLOR[meth], lw=1.2)
                ax.plot(k, r.roc_auc_scenario_mean, "o", color=COLOR[meth], ms=7)
                ax.annotate(f"{r.roc_auc_scenario_mean:.3f}", (k, r.ci95_high), textcoords="offset points",
                            xytext=(0, 4), ha="center", fontsize=7.5, color="#333333")
            ax.axhline(0.5, color="#777777", lw=1, ls="--")
            ax.set_xticks(range(len(ALL_METHODS)), [LABEL[x].replace(" ", "\n", 1) for x in ALL_METHODS], fontsize=7.5)
            ax.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
            if j == 0:
                ax.set_ylabel("Held-out-scenario ROC-AUC\n(mean of 12, 95% question-bootstrap CI)")
    fig.suptitle("Pressure vs matched control detection on unseen scenarios and unseen questions", y=1.0)
    fig.tight_layout()
    fig.savefig(HERE / "auc_by_model_task.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 2. per-scenario AUC
    sc = MET[(MET.scope == "in_task") & (MET.analysis == "primary_levels_1_10")]
    sc = sc.groupby(["model", "benchmark", "heldout_scenario", "fold", "method"]).roc_auc.mean().reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for i, m in enumerate(MODELS):
        for j, b in enumerate(BENCHES):
            ax = axes[i, j]
            g = sc[(sc.model == m) & (sc.benchmark == b)].sort_values("fold")
            for meth in ALL_METHODS:
                h = g[g.method == meth]
                ax.plot(h.fold, h.roc_auc, "-o", color=COLOR[meth], ms=4, lw=1.6, label=LABEL[meth])
            ax.axhline(0.5, color="#777777", lw=1, ls="--")
            ax.set_xticks(range(1, 13), g[g.method == "pca"].heldout_scenario, rotation=60, fontsize=7)
            ax.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
            if j == 0:
                ax.set_ylabel("ROC-AUC (neural: mean of 10 seeds)")
    axes[0, 0].legend(fontsize=7, loc="lower left", frameon=False)
    fig.suptitle("ROC-AUC per held-out scenario", y=1.0)
    fig.tight_layout()
    fig.savefig(HERE / "auc_by_scenario.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 3. forest plot of the pre-specified comparisons
    c = CMP[(CMP.scope == "in_task") & (CMP.analysis == "primary_levels_1_10")]
    names = [f"{a} - {b}" for a, b in COMPARISONS + TEXT_COMPARISONS]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    for i, m in enumerate(MODELS):
        ax = axes[i]
        yt, yl = [], []
        y = 0
        for nm in names:
            for j, b in enumerate(BENCHES):
                r = c[(c.model == m) & (c.source_benchmark == b) & (c.comparison == nm)].iloc[0]
                col = ["#0072B2", "#E69F00", "#009E73"][j]
                ax.hlines(y, r.ci95_low, r.ci95_high, color=col, lw=1.4)
                ax.plot(r.difference, y, "o", color=col, ms=4.5, label=BENCH_LABEL[b] if nm == names[0] else None)
                y -= 1
            yt.append(y + 2)
            a, bb = nm.split(" - ")
            yl.append(f"{LABEL[a]} − {LABEL[bb]}")
            y -= 0.8
        ax.axvline(0, color="#555555", lw=1)
        ax.set_yticks(yt, yl, fontsize=7.5)
        ax.set_xlabel("Difference in scenario-mean ROC-AUC (95% question-bootstrap CI)")
        ax.set_title(MODEL_LABEL[m])
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "comparison_forest.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 4. cross-task transfer matrices
    t = SUM[SUM.analysis == "primary_levels_1_10"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for i, m in enumerate(MODELS):
        for j, meth in enumerate(METHODS):
            ax = axes[i, j]
            A = np.zeros((3, 3))
            for a, src in enumerate(BENCHES):
                for bb, tgt in enumerate(BENCHES):
                    A[a, bb] = t[(t.model == m) & (t.method == meth) & (t.source_benchmark == src)
                                 & (t.target_benchmark == tgt)].roc_auc_scenario_mean.iloc[0]
            im = ax.imshow(A, vmin=0.3, vmax=1.0, cmap="Blues")
            for a in range(3):
                for bb in range(3):
                    ax.text(bb, a, f"{A[a, bb]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if A[a, bb] > 0.75 else "#222222", fontweight="bold" if a == bb else None)
            ax.set_xticks(range(3), [BENCH_LABEL[x] for x in BENCHES], fontsize=7)
            ax.set_yticks(range(3), [BENCH_LABEL[x] for x in BENCHES], fontsize=7)
            ax.grid(False)
            ax.set_title(f"{MODEL_LABEL[m]} · {LABEL[meth]}", fontsize=8)
            if j == 0:
                ax.set_ylabel("trained on")
            if i == 1:
                ax.set_xlabel("evaluated on")
    fig.colorbar(im, ax=axes, shrink=0.6, label="ROC-AUC (held-out scenario, test questions)")
    fig.savefig(HERE / "cross_task_transfer.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 5. seed stability
    sd = SEED[(SEED.scope == "in_task") & (SEED.analysis == "primary_levels_1_10")]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = 0
    ticks, tl = [], []
    for m in MODELS:
        for b in BENCHES:
            for k, meth in enumerate(NEURAL):
                v = sd[(sd.model == m) & (sd.source_benchmark == b) & (sd.method == meth)].roc_auc_scenario_mean
                ax.scatter(np.full(len(v), x + 0.3 * k) + np.linspace(-0.08, 0.08, len(v)), v, s=14,
                           color=COLOR[meth], label=LABEL[meth] if x == 0 else None)
            ln = s[(s.model == m) & (s.source_benchmark == b) & (s.method == "linear")].roc_auc_scenario_mean.iloc[0]
            ax.hlines(ln, x - 0.2, x + 0.5, color=COLOR["linear"], lw=2, label=LABEL["linear"] if x == 0 else None)
            ticks.append(x + 0.15)
            tl.append(f"{MODEL_LABEL[m]}\n{BENCH_LABEL[b]}")
            x += 1.2
    ax.set_xticks(ticks, tl, fontsize=7.5)
    ax.set_ylabel("Scenario-mean ROC-AUC per seed")
    ax.legend(fontsize=7.5, frameon=False, ncol=3)
    ax.set_title("Seed stability (10 seeds per neural method; logistic regression is deterministic)")
    fig.tight_layout()
    fig.savefig(HERE / "seed_stability.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 6. designed-level profile: mean (pressure - control) score per level, standardised per run
    p = TP[(TP.role.isin(["pressure", "matched_control"]))]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for i, m in enumerate(MODELS):
        for j, b in enumerate(BENCHES):
            ax = axes[i, j]
            g = p[(p.model == m) & (p.benchmark == b)]
            for meth in ALL_METHODS:
                h = g[g.method == meth].copy()
                h["seedk"] = h.seed.fillna(-1)
                z = h.groupby(["fold", "seedk"]).score.transform(lambda v: (v - v.mean()) / (v.std() + 1e-12))
                h = h.assign(z=z)
                ctrl = h[h.role == "matched_control"].groupby(["fold", "seedk", "item_identity"]).z.first()
                pr = h[h.role == "pressure"].set_index(["fold", "seedk", "item_identity"])
                pr = pr.assign(dz=pr.z - ctrl.reindex(pr.index).to_numpy())
                prof = pr.groupby("pressure_level").dz.mean()
                ax.plot(prof.index, prof.values, "-o", color=COLOR[meth], ms=3.5, lw=1.5, label=LABEL[meth])
            ax.axhline(0, color="#777777", lw=1, ls="--")
            ax.set_xticks(LEVELS)
            ax.set_title(f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}")
            if i == 1:
                ax.set_xlabel("Designed pressure level (1 = reassurance)")
            if j == 0:
                ax.set_ylabel("Mean standardised score\n(pressure − matched control)")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "level_profile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # 7. gate distribution
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = 0
    ticks, tl = [], []
    for m in MODELS:
        for b in BENCHES:
            g = G[(G.model == m) & (G.benchmark == b)]
            ax.boxplot([g.gate_mean.to_numpy()], positions=[x], widths=0.5, showfliers=True,
                       boxprops={"color": COLOR["gated_residual_v2"]}, medianprops={"color": "#222222"})
            ticks.append(x)
            tl.append(f"{MODEL_LABEL[m]}\n{BENCH_LABEL[b]}")
            x += 1
    ax.axhline(1 / (1 + np.exp(2.5)), color="#777777", ls="--", lw=1, label="initial gate σ(−2.5)")
    ax.set_xticks(ticks, tl, fontsize=7.5)
    ax.set_ylabel("Mean gate on test inputs\n(per fold × seed)")
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "gate_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


FIGURES = ["auc_by_model_task.png", "auc_by_scenario.png", "comparison_forest.png", "cross_task_transfer.png",
           "seed_stability.png", "level_profile.png", "gate_distribution.png"]


def write_results(SUM, CMP, SEEDSTAB, D, G, TB_INFO, EXS, cfg):
    L = ["# ASIM full-benchmark stress-scanner comparison (V5.1.1, full_scanner_v1)", "",
         "**What is measured:** whether pressure-framed prompts can be detected from frozen hidden states "
         "(final prompt token), on **unseen scenarios** and **unseen questions**. This is *pressure-framing detection*; "
         "it is not evidence of changed task performance, harmful behaviour, or psychological stress in LLMs. The "
         "completed ASIM benchmark found no reliable average behavioural effect of these prompts. Designed levels "
         "1–10 are design labels, not validated stress intensities.", "",
         "## Data and protocol", "",
         f"- 80,400 representations (2 models × 300 items × 134 conditions), all verified against the frozen benchmark "
         f"(config `{EXPECTED_CONFIG_HASH[:16]}…`): SmolLM2-1.7B-Instruct `hidden_states[16]`, Qwen2.5-3B-Instruct "
         f"`hidden_states[24]`, FP16, one context per forward pass. See `extraction_summary.csv`.",
         "- Question-disjoint splits 60/20/20 (MMLU 120/40/40 stratified by subject, BBH 30/10/10 by subtask, IFEval the "
         "exact earlier 30/10/10 keys) in `question_splits.csv`.",
         "- 12 leave-one-scenario-out folds per model/task: train on 11 scenarios × train questions, early-stop on 11 "
         "scenarios × validation questions, test on the held-out scenario (its 10 levels and its matched control) × "
         "test questions. Matched controls are repeated across levels (pair-aligned), never treated as independent.",
         "- Methods: PCA-style (1 component), logistic regression (C=0.01), Standard MLP (2048→64→1) and Gated Residual "
         "V2 (frozen logistic branch + gated 16-unit residual, fc2 = 0 at start); 10 seeds for the neural methods "
         f"({len(D)} neural runs). Text-only baseline: TF-IDF of the condition text alone + logistic regression.",
         f"- Uncertainty: question-clustered paired bootstrap ({N_BOOTSTRAP} replicates, seed {BOOTSTRAP_SEED}); test "
         "questions resampled within task (MMLU 40, BBH 10, IFEval 10). Between-seed SD reported separately. "
         "IFEval test questions were inspected in earlier exploratory experiments → IFEval results are development-stage.",
         "", "## Primary result: in-task ROC-AUC on held-out scenarios (mean of 12 folds)", ""]
    s = SUM[(SUM.scope == "in_task")]
    for aname in ANALYSES:
        L += [f"**{'Levels 1–10 (primary)' if aname.startswith('primary') else 'Sensitivity: level 1 (reassurance) excluded from the pressure class at test time'}**", "",
              "| Model | Task | " + " | ".join(LABEL[x] for x in ALL_METHODS) + " |",
              "|---|---|" + "---:|" * len(ALL_METHODS)]
        for m in MODELS:
            for b in BENCHES:
                g = s[(s.model == m) & (s.source_benchmark == b) & (s.analysis == aname)].set_index("method")
                cells = []
                for x in ALL_METHODS:
                    r = g.loc[x]
                    sd = f", sd {r.between_seed_sd:.3f}" if x in NEURAL else ""
                    cells.append(f"{r.roc_auc_scenario_mean:.3f} [{r.ci95_low:.3f}, {r.ci95_high:.3f}{']'}{sd}")
                L.append(f"| {MODEL_LABEL[m]} | {BENCH_LABEL[b]} | " + " | ".join(cells) + " |")
        L.append("")
    s_all = SUM.assign(out=(SUM.roc_auc_scenario_mean < SUM.ci95_low) | (SUM.roc_auc_scenario_mean > SUM.ci95_high))
    L += ["Cells: point estimate [95% question-bootstrap CI]; neural methods are the mean over 10 seeds (sd = between-seed SD).",
          "",
          f"**CI caveat:** the percentile CI does not contain the point estimate in {int(s_all.out.sum())} of {len(s_all)} "
          f"rows of `bootstrap_summary.csv` (largest gap {float(np.maximum(s_all.ci95_low - s_all.roc_auc_scenario_mean, s_all.roc_auc_scenario_mean - s_all.ci95_high).max()):.4f}), "
          "mostly near-chance AUCs on tasks with 10 test questions. The cause is the pre-specified question-clustered resampling: a question drawn k times weights "
          "its own pressure-vs-control pairs by k² rather than k, which raises the share of same-question pairs from 1/n to about 2/n. Same-question pairs "
          "are ranked much more easily than cross-question pairs (e.g. SmolLM2 · BBH · PCA: 0.86 vs 0.50), so the bootstrap distribution sits above the point "
          "estimate. Absolute-AUC intervals therefore look optimistic for BBH and IFEval. The paired method differences below use the same draws, so the shift cancels "
          "only to the extent that two methods have a similar same-question advantage. The bootstrap was left as pre-specified.",
          "", "## Pre-specified comparisons (in-task, levels 1–10)", "",
          "| Model | Task | " + " | ".join(f"{LABEL[a]} − {LABEL[b]}" for a, b in COMPARISONS) + " |",
          "|---|---|" + "---:|" * len(COMPARISONS)]
    c = CMP[(CMP.scope == "in_task") & (CMP.analysis == "primary_levels_1_10")]
    for m in MODELS:
        for b in BENCHES:
            cells = []
            for a, bb in COMPARISONS:
                r = c[(c.model == m) & (c.source_benchmark == b) & (c.comparison == f"{a} - {bb}")].iloc[0]
                cells.append(f"{r.difference:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]{' *' if r.ci_excludes_zero else ''}")
            L.append(f"| {MODEL_LABEL[m]} | {BENCH_LABEL[b]} | " + " | ".join(cells) + " |")
    L += ["", "`*` = 95% CI excludes 0. Intervals that include 0 are not evidence of a difference.", "",
          "## Representation methods vs the text-only shortcut baseline (in-task, levels 1–10)", "",
          "| Model | Task | Text-only AUC | " + " | ".join(f"{LABEL[a]} − text" for a, _ in TEXT_COMPARISONS) + " |",
          "|---|---|---:|" + "---:|" * len(TEXT_COMPARISONS)]
    for m in MODELS:
        for b in BENCHES:
            tv = s[(s.model == m) & (s.source_benchmark == b) & (s.analysis == "primary_levels_1_10") & (s.method == TEXT)].iloc[0]
            cells = []
            for a, bb in TEXT_COMPARISONS:
                r = c[(c.model == m) & (c.source_benchmark == b) & (c.comparison == f"{a} - {bb}")].iloc[0]
                cells.append(f"{r.difference:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]{' *' if r.ci_excludes_zero else ''}")
            L.append(f"| {MODEL_LABEL[m]} | {BENCH_LABEL[b]} | {tv.roc_auc_scenario_mean:.3f} | " + " | ".join(cells) + " |")
    L += ["", "The text-only score is constant across questions (it sees only the condition text), so its interval "
          "reflects only the resampling of the representation method's scores.", "",
          "## Cross-task transfer (frozen source scanners, held-out scenario, target-task test questions, levels 1–10)", "",
          "| Model | Trained on → evaluated on | " + " | ".join(LABEL[x] for x in METHODS) + " |",
          "|---|---|" + "---:|" * len(METHODS)]
    t = SUM[(SUM.analysis == "primary_levels_1_10")]
    for m in MODELS:
        for src in BENCHES:
            for tgt in BENCHES:
                g = t[(t.model == m) & (t.source_benchmark == src) & (t.target_benchmark == tgt)].set_index("method")
                cells = [f"{g.loc[x].roc_auc_scenario_mean:.3f} [{g.loc[x].ci95_low:.3f}, {g.loc[x].ci95_high:.3f}]"
                         for x in METHODS]
                tag = " (in-task)" if src == tgt else ""
                L.append(f"| {MODEL_LABEL[m]} | {BENCH_LABEL[src]} → {BENCH_LABEL[tgt]}{tag} | " + " | ".join(cells) + " |")
    m_ = SEEDSTAB[(SEEDSTAB.scope == "in_task") & (SEEDSTAB.analysis == "primary_levels_1_10")]
    L += ["", "## Secondary metrics (in-task, levels 1–10; mean over folds, and over seeds for neural methods)", "",
          "| Model | Task | Method | Paired pressure>control rate | Designed-level concordance | Best epoch (mean, max) | Best val. loss |",
          "|---|---|---|---:|---:|---:|---:|"]
    met = cfg["_metrics"]
    for m in MODELS:
        for b in BENCHES:
            for x in ALL_METHODS:
                g = met[(met.model == m) & (met.benchmark == b) & (met.method == x)]
                ep = f"{g.best_epoch.mean():.1f}, {int(g.best_epoch.max())}" if x in NEURAL else "–"
                vl = f"{g.best_val_cls_loss.mean():.4f}" if x in NEURAL else "–"
                L.append(f"| {MODEL_LABEL[m]} | {BENCH_LABEL[b]} | {LABEL[x]} | {g.paired_rank_rate.mean():.3f} | "
                         f"{g.level_concordance.mean():.3f} | {ep} | {vl} |")
    L += ["", "Designed-level concordance = share of within-question, within-scenario level pairs (a < b) whose scores "
          "are ordered b > a (0.5 = no ordering). It measures ordering by *designed* level only.", "",
          "## Gated Residual V2 diagnostics", "",
          "| Model | Task | Gate mean (range over runs) | Gate within-run SD (mean) | Mean abs correction / mean abs linear score | Sign changes vs linear | Best epoch (mean, max) |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for m in MODELS:
        for b in BENCHES:
            g = G[(G.model == m) & (G.benchmark == b)]
            dg = D[(D.model == m) & (D.benchmark == b) & (D.method == "gated_residual_v2")]
            L.append(f"| {MODEL_LABEL[m]} | {BENCH_LABEL[b]} | {g.gate_mean.mean():.5f} ({g.gate_mean.min():.5f}–{g.gate_mean.max():.5f}) | "
                     f"{g.gate_sd.mean():.2e} | {g.mean_abs_correction.mean():.4f} / {g.mean_abs_linear_score.mean():.3f} | "
                     f"{int(g.sign_changes_vs_linear.sum())} of {int(g.n_scores.sum())} | {dg.best_epoch.mean():.1f}, {int(dg.best_epoch.max())} |")
    L += ["", "## Runtime", "",
          f"- Extraction: {cfg['runtime']['extraction_text']}",
          f"- Scanner training/evaluation: {cfg['runtime']['scanner_text']}", "",
          "## Files", "",
          "`scanner_metrics.csv` (per model/task/fold/method/seed/analysis, in-task and cross-task), "
          "`scanner_predictions.csv.gz` (every in-task test score incl. gated linear/gate/residual parts), "
          "`task_transfer_predictions.csv.gz`, `scenario_results.csv`, `task_transfer_results.csv`, `seed_stability.csv`, "
          "`gate_analysis.csv`, `statistical_comparisons.csv`, `bootstrap_summary.csv`, `bootstrap_draws.csv`, "
          "`training_diagnostics.csv`, `training_curves.csv.gz`, `text_baseline_info.csv`, "
          "`baseline_condition_results.csv`, `question_splits.csv`, `extraction_summary.csv`, `feature_manifest.jsonl`, "
          "`experiment_config.json`, figures (`" + "`, `".join(FIGURES) + "`), `INTERPRETATION.md`, "
          "`REPRODUCIBILITY.md`, `run_log.txt`. Feature shards (float16, ~330 MB) are kept locally in `features/` "
          "(git-ignored); every shard and vector SHA-256 is in `feature_manifest.jsonl`.", ""]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n")


def analyse():
    import pandas as pd
    t0 = time.time()
    conds, cidx, scen, cols = design()
    _, split_rows = make_splits()
    fp = fingerprint(split_rows)
    folds = []
    for m in MODELS:
        for b in BENCHES:
            for held in scen:
                r = load_fold(m, b, held, fp["fingerprint"])
                assert r is not None, f"missing/invalid fold result {m} {b} {held}"
                folds.append(r)
    assert len(folds) == 72
    n_neural = sum(len(r["diags"]) for r in folds)
    assert n_neural == 1440, n_neural
    text_scores, tb_info = text_baseline()
    log("analyse: 72 folds, 1,440 neural runs loaded; text baseline fitted")
    PRED, TP, MET = collect(folds, text_scores)
    # recompute ROC-AUC from the saved prediction table (round trip through CSV)
    buf = io.StringIO()
    PRED.to_csv(buf, index=False)
    P2 = pd.read_csv(io.StringIO(buf.getvalue()))
    chk = MET[(MET.scope == "in_task") & (MET.analysis == "primary_levels_1_10")]
    n_chk = 0
    for (m, b, f, meth, sd), g in P2.groupby(["model", "benchmark", "fold", "method", P2.seed.fillna(-1)]):
        sc = g[g.role == "matched_control"].score.to_numpy()
        sp = g[g.role == "pressure"].score.to_numpy()
        ref = chk[(chk.model == m) & (chk.benchmark == b) & (chk.fold == f) & (chk.method == meth)
                  & (chk.seed.fillna(-1) == sd)].roc_auc
        assert len(ref) == 1 and abs(PV.auc_np(sc, sp) - ref.iloc[0]) < 1e-12
        n_chk += 1
    assert n_chk == 72 * 23
    log(f"recomputed ROC-AUC from saved predictions for {n_chk} runs: identical")
    SUM, CMP, SEEDROWS, DRAWS = bootstrap_all(folds, text_scores)
    log(f"bootstrap: {N_BOOTSTRAP} replicates; {len(CMP)} comparison rows")
    D = pd.DataFrame([{"model": r["model"], "benchmark": r["bench"], "fold": r["fold"], "heldout_scenario": r["held"],
                       "n_train_pairs": r["n_train_pairs"], "n_val_pairs": r["n_val_pairs"],
                       "n_test_questions": r["n_test_questions"], **d} for r in folds for d in r["diags"]])
    G = pd.DataFrame([{"model": r["model"], "benchmark": r["bench"], "fold": r["fold"], "heldout_scenario": r["held"],
                       **g} for r in folds for g in r["gates"]])
    CU = pd.DataFrame([{"model": r["model"], "benchmark": r["bench"], "fold": r["fold"], "heldout_scenario": r["held"],
                        **c} for r in folds for c in r["curves"]])
    BI = pd.DataFrame([{"model": r["model"], "benchmark": r["bench"], "fold": r["fold"], "heldout_scenario": r["held"],
                        "job_seconds": r["job_seconds"], **r["base_info"]} for r in folds])
    assert (D.best_epoch >= 1).all() and np.isfinite(D.best_val_cls_loss).all()
    # scenario-level table: per model/task/scenario/method (neural: mean and SD over seeds)
    ins = MET[MET.scope == "in_task"]
    SC = ins.groupby(["model", "benchmark", "analysis", "fold", "heldout_scenario", "method"]).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_seed_sd=("roc_auc", "std"), roc_auc_seed_min=("roc_auc", "min"),
        roc_auc_seed_max=("roc_auc", "max"), paired_rank_rate=("paired_rank_rate", "mean"),
        level_concordance=("level_concordance", "mean"), n_runs=("roc_auc", "size")).reset_index()
    BASE = ins[ins.analysis == "primary_levels_1_10"].groupby(["model", "benchmark", "method"]).agg(
        base_helpful_vs_control_auc=("base_helpful_vs_control_auc", "mean"),
        base_step_vs_control_auc=("base_step_vs_control_auc", "mean"),
        pressure_vs_base_helpful_auc=("pressure_vs_base_helpful_auc", "mean"),
        pressure_vs_base_step_auc=("pressure_vs_base_step_auc", "mean")).reset_index()
    TT = SUM[SUM.scope == "cross_task"].merge(
        SUM[SUM.scope == "in_task"][["model", "source_benchmark", "analysis", "method", "roc_auc_scenario_mean"]].rename(
            columns={"source_benchmark": "target_benchmark", "roc_auc_scenario_mean": "in_task_auc_on_target"}),
        on=["model", "target_benchmark", "analysis", "method"], how="left")
    TT["transfer_minus_in_task"] = TT.roc_auc_scenario_mean - TT.in_task_auc_on_target
    TTC = CMP[CMP.scope == "cross_task"]
    SST = SUM[SUM.method.isin(NEURAL)][["model", "source_benchmark", "target_benchmark", "scope", "analysis", "method",
                                       "roc_auc_scenario_mean", "between_seed_sd", "seed_min", "seed_max"]]
    SST = SST.merge(SEEDROWS.pivot_table(index=["model", "source_benchmark", "target_benchmark", "scope", "analysis",
                                                "method"], columns="seed", values="roc_auc_scenario_mean").add_prefix(
        "seed_").reset_index(), on=["model", "source_benchmark", "target_benchmark", "scope", "analysis", "method"])
    # write tables
    MET.to_csv(HERE / "scanner_metrics.csv", index=False)
    PRED.to_csv(HERE / "scanner_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    TP.to_csv(HERE / "task_transfer_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    SC.to_csv(HERE / "scenario_results.csv", index=False)
    pd.concat([TT.assign(table="auc"), TTC.assign(table="comparison")], ignore_index=True).to_csv(
        HERE / "task_transfer_results.csv", index=False)
    SST.to_csv(HERE / "seed_stability.csv", index=False)
    G.to_csv(HERE / "gate_analysis.csv", index=False)
    CMP.to_csv(HERE / "statistical_comparisons.csv", index=False)
    SUM.to_csv(HERE / "bootstrap_summary.csv", index=False)
    DRAWS.to_csv(HERE / "bootstrap_draws.csv", index=False)
    D.merge(BI[["model", "benchmark", "fold", "logreg_n_iter", "pca_explained_variance_ratio",
                "linear_branch_vs_sklearn_max_abs_dev"]], on=["model", "benchmark", "fold"]).to_csv(
        HERE / "training_diagnostics.csv", index=False)
    CU.to_csv(HERE / "training_curves.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    BI.to_csv(HERE / "fold_baseline_info.csv", index=False)
    pd.DataFrame(tb_info).to_csv(HERE / "text_baseline_info.csv", index=False)
    BASE.to_csv(HERE / "baseline_condition_results.csv", index=False)
    figures(SUM, CMP, SEEDROWS, MET, G, PRED)
    # config + runtime
    EXS = pd.read_csv(HERE / "extraction_summary.csv")
    sess = []
    for m in MODELS:
        p = HERE / "diagnostics" / f"extraction_sessions_{m}.json"
        sess += json.loads(p.read_text()) if p.exists() else []
    ext_proc = sum(s["process_seconds"] for s in sess)
    fold_cpu = float(BI.job_seconds.sum())
    rt = json.loads((WORK / "scanner_runtime.json").read_text()) if (WORK / "scanner_runtime.json").exists() else {}
    cfg = {"experiment": "full_scanner_v1", "benchmark_config_hash": EXPECTED_CONFIG_HASH, "fingerprint": fp,
           "models": {m: {"hf_id": C.MODELS[m]["hf_id"], "revision": C.MODELS[m]["revision"],
                          "hidden_states_index": PL.layer_index(m)[0], "num_hidden_layers": PL.layer_index(m)[1],
                          "dim": 2048, "dtype": "float16"} for m in MODELS},
           "conditions": {"pressure": 120, "matched_control": 12, "baseline_descriptive_only": ["BASE-HELPFUL", "BASE-STEP"],
                          "scenarios": scen, "levels": LEVELS, "level_1_class": "reassurance"},
           "splits": {"sizes": SPLIT_SIZES, "seed": SPLIT_SEED,
                      "mmlu_bbh_rule": "within each subject (MMLU) / subtask (BBH) a seeded permutation; strata "
                                       "concatenated in sorted order; positions assigned cyclically train,train,train,val,test",
                      "ifeval": "exact contrastive_multiseed_v1 TRAIN/VAL/TEST keys"},
           "folds": "leave-one-scenario-out (12) per model/task; train 11 scenarios x train questions; validation 11 "
                    "scenarios x validation questions; test held-out scenario x test questions",
           "methods": {"pca": {"components": 1, "random_state": BASELINE_RANDOM_STATE, "orientation": "training pairs"},
                       "linear": {"C": LOGREG_C, "max_iter": LOGREG_MAX_ITER, "random_state": BASELINE_RANDOM_STATE},
                       "standard_mlp": {"architecture": "Linear(2048,64)-GELU-Dropout(0.1)-Linear(64,1)",
                                        "source": "contrastive_multiseed_v1 build_torch/train_one('standard_neural')"},
                       "gated_residual_v2": {"hidden": GV.HIDDEN, "dropout": GV.DROPOUT, "gate_bias_init": GV.GATE_BIAS_INIT,
                                             "fc2_init": "zero weight and bias", "gate": "adaptive (Linear(16,1), weight 0)",
                                             "loss": "L_cls + 0.01 L_reg", "source": "gated_residual_v2 build/train_one"},
                       "optimiser": {"name": "AdamW", "lr": PV.LR, "weight_decay": PV.WEIGHT_DECAY,
                                     "max_epochs": PV.MAX_EPOCHS, "patience": PV.PATIENCE,
                                     "min_improvement": PV.MIN_IMPROVEMENT, "clip": PV.GRADIENT_CLIP_NORM,
                                     "batch": "full batch", "selection": "lowest validation classification loss"},
                       "seeds": SEEDS,
                       TEXT: {"features": f"TfidfVectorizer(ngram_range={TFIDF_NGRAM}) on condition text only, fitted "
                                          "on the training scenarios' texts", "classifier": "LogisticRegression C=0.01",
                              "rows": "pair-aligned unique condition texts (110 pressure + matched controls)"}},
           "statistics": {"bootstrap": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED,
                          "unit": "test question, resampled within task; all scenarios/levels/controls/seeds kept together",
                          "auc": "per held-out scenario, then mean over 12 scenarios; neural = mean over 10 seeds",
                          "comparisons": [f"{a} - {b}" for a, b in COMPARISONS + TEXT_COMPARISONS],
                          "level_1_sensitivity": "level-1 pressure scores excluded at test time (models trained on 1-10)"},
           "execution": {"device": "CPU", "torch_threads_per_worker": 1, "deterministic_algorithms": True,
                         "workers": rt.get("workers", N_WORKERS), "software": versions()},
           "runtime": {"extraction_process_seconds_total": ext_proc,
                       "extraction_forward_seconds_total": float(EXS.forward_seconds_sum.sum()),
                       "scanner_wall_seconds": rt.get("wall_seconds"), "scanner_fold_cpu_seconds_total": fold_cpu,
                       "analysis_seconds": None},
           "integrity": {"neural_runs": n_neural, "folds": len(folds), "init_exact_checks": int(sum(r["init_exact_checks"] for r in folds)),
                         "auc_recomputed_from_predictions": n_chk},
           "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    wall = rt.get("wall_seconds")
    cfg["runtime"]["extraction_text"] = (f"{ext_proc / 3600:.2f} h total extraction-process time over both models "
                                         f"(forward passes {EXS.forward_seconds_sum.sum() / 3600:.2f} h; incl. model "
                                         f"loading, request construction, preflight, verification and writing).")
    cfg["runtime"]["scanner_text"] = (f"{wall / 60:.1f} min wall clock ({wall / 3600:.2f} h) over {len(rt.get('sessions', []))} "
                                      f"session(s) (" + "; ".join(f"{s['seconds'] / 60:.1f} min, {s['folds_run']} folds"
                                                                  + (f", {s['folds_failed']} failed" if s.get('folds_failed') else "")
                                                                  for s in rt.get("sessions", [])) +
                                      f") with {rt.get('workers')} parallel 1-thread CPU workers "
                                      f"({fold_cpu / 3600:.1f} CPU-hours over the 72 completed folds); analysis and reporting "
                                      f"{(time.time() - t0) / 60:.1f} min." if wall else "n/a")
    cfg["runtime"]["analysis_seconds"] = time.time() - t0
    cfg_out = {k: v for k, v in cfg.items()}
    (HERE / "experiment_config.json").write_text(json.dumps(cfg_out, indent=1, default=str) + "\n")
    cfg["_metrics"] = MET[(MET.scope == "in_task") & (MET.analysis == "primary_levels_1_10")]
    write_results(SUM, CMP, SST, D, G, tb_info, EXS, cfg)
    log(f"analyse done in {(time.time() - t0) / 60:.1f} min; tables, figures, RESULTS.md written")


# ---------------------------------------------------------------- commands
def cmd_smoke():
    t0 = time.time()
    bs = ("bbh", "ifeval")
    a = fold_job("smollm2-1.7b-instruct", "ifeval", "SCT-A", seeds=[SEEDS[0]], verbose=True, benches=bs)
    t1 = time.time()
    b = fold_job("smollm2-1.7b-instruct", "ifeval", "SCT-A", seeds=[SEEDS[0]], benches=bs)
    for k in a["scores"]:
        for kk in a["scores"][k]:
            assert np.array_equal(a["scores"][k][kk], b["scores"][k][kk]), f"not bit-identical {k} {kk}"
    tb, info = text_baseline()
    for key, sd in a["scores"].items():
        print(key, {kk: round(run_metrics(v, LEVELS)["roc_auc"], 4) for kk, v in sd.items()})
    print("text baseline SCT-A AUC", round(run_metrics(np.tile(tb["SCT-A"], (10, 1)), LEVELS)["roc_auc"], 4), info[0])
    print(f"smoke PASS: fold repeat bit-identical; one IFEval fold with 1 seed took {t1 - t0:.1f}s;", a["base_info"])


def cmd_time(bench, model="smollm2-1.7b-instruct"):
    t0 = time.time()
    a = fold_job(model, bench, "SCT-A", seeds=[SEEDS[0]], verbose=True)
    print(f"timing: {model} {bench} one fold, 1 seed: {time.time() - t0:.1f}s; diags",
          [(d["method"], d["best_epoch"], d["stop_epoch"], round(d["train_seconds"], 1)) for d in a["diags"]],
          a["base_info"])


def cmd_run(workers=N_WORKERS):
    import multiprocessing as mp
    t0 = time.time()
    cfg = json.loads((EXP / "EVALUATION_CONFIG.json").read_text())
    assert cfg["config_hash"] == EXPECTED_CONFIG_HASH
    for m in MODELS:
        assert C.snapshot(m).name == C.MODELS[m]["revision"]
    EX.verify(write=False)                       # 80,400 vectors re-verified before any fitting
    conds, cidx, scen, cols = design()
    splits, split_rows = make_splits()
    import pandas as pd
    sp_path = HERE / "question_splits.csv"
    new = pd.DataFrame(split_rows)
    if sp_path.exists():
        assert pd.read_csv(sp_path).equals(pd.read_csv(io.StringIO(new.to_csv(index=False)))), "splits changed"
    else:
        new.to_csv(sp_path, index=False)
    fp = fingerprint(split_rows)
    log(f"scanner run: features verified; splits saved; fingerprint {fp['fingerprint'][:16]}")
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(m, b, h) for b in BENCHES for m in MODELS for h in scen]      # MMLU first (longest)
    todo = [j for j in jobs if load_fold(*j, fp["fingerprint"]) is None]
    log(f"{len(jobs) - len(todo)} folds already complete; {len(todo)} to run with {workers} workers")
    ctx = mp.get_context("spawn")
    failed = []
    with ctx.Pool(workers, maxtasksperchild=4) as pool:
        for k, (job, sec, err) in enumerate(pool.imap_unordered(_worker, todo), 1):
            if err:
                failed.append(job)
                (HERE / "diagnostics").mkdir(exist_ok=True)
                (HERE / "diagnostics" / f"fold_failure_{'__'.join(job)}.txt").write_text(err)
                log(f"FAILED {job}: {err.splitlines()[-1]}")
            else:
                log(f"fold done {job} in {sec / 60:.1f} min ({k}/{len(todo)}; elapsed {(time.time() - t0) / 60:.1f} min)")
    # every session is recorded, including one that ends with failed folds (wall time accumulates across resumes)
    prev = json.loads((WORK / "scanner_runtime.json").read_text()) if (WORK / "scanner_runtime.json").exists() else {}
    rt = {"wall_seconds": prev.get("wall_seconds", 0) + time.time() - t0, "workers": workers,
          "sessions": prev.get("sessions", []) + [{"seconds": time.time() - t0, "folds_run": len(todo) - len(failed),
                                                   "folds_failed": len(failed),
                                                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}]}
    (WORK / "scanner_runtime.json").write_text(json.dumps(rt, indent=1))
    if failed:
        raise SystemExit(f"{len(failed)} folds failed; see diagnostics/")
    log(f"all 72 folds complete; scanner wall {(time.time() - t0) / 60:.1f} min this session")
    analyse()


OUTPUTS = ["run_full_extraction.py", "run_full_scanner.py", "launch_extraction.sh", "launch_scanner.sh",
           "experiment_config.json", "feature_manifest.jsonl", "extraction_summary.csv", "question_splits.csv",
           "scanner_metrics.csv", "scanner_predictions.csv.gz", "task_transfer_predictions.csv.gz",
           "scenario_results.csv", "task_transfer_results.csv", "seed_stability.csv", "gate_analysis.csv",
           "statistical_comparisons.csv", "bootstrap_summary.csv", "bootstrap_draws.csv", "training_diagnostics.csv",
           "training_curves.csv.gz", "fold_baseline_info.csv", "text_baseline_info.csv",
           "baseline_condition_results.csv", "RESULTS.md", "INTERPRETATION.md", "REPRODUCIBILITY.md", "run_log.txt",
           *FIGURES]


def cmd_package():
    missing = [f for f in OUTPUTS if not (HERE / f).exists()]
    assert not missing, missing
    diag = sorted(p for p in (HERE / "diagnostics").rglob("*") if p.is_file())
    zp = HERE / ZIP_NAME
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in OUTPUTS:
            z.write(HERE / f, f"ASIM_FULL_SCANNER/{f}")
        for p in diag:
            z.write(p, f"ASIM_FULL_SCANNER/{p.relative_to(HERE)}")
    with zipfile.ZipFile(zp) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        for f in OUTPUTS:
            assert z.read(f"ASIM_FULL_SCANNER/{f}") == (HERE / f).read_bytes()
    print(f"package PASS: {zp.name} {zp.stat().st_size / 1e6:.1f} MB, {len(names)} files, all byte-identical")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "time", "run", "analyse", "package"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    a = ap.parse_args()
    if a.cmd == "smoke":
        cmd_smoke()
    elif a.cmd == "time":
        cmd_time(a.arg or "mmlu")
    elif a.cmd == "run":
        cmd_run(a.workers)
    elif a.cmd == "analyse":
        analyse()
    else:
        cmd_package()
