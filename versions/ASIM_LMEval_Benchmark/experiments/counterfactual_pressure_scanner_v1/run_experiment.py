"""ASIM counterfactual pressure scanner: controlled removal of a learned pressure-associated activation component.

Benchmark: frozen ASIM lm-eval benchmark (MMLU-200 5-shot, BBH-50 3-shot; chat template; official acc /
acc_norm). Models: SmolLM2-1.7B-Instruct (hidden_states[16]) and Qwen2.5-3B-Instruct (hidden_states[24]), pinned
revisions, FP16. IFEval excluded (generation scoring).

Design (fixed before any GPU evaluation; see experiment_config.json):
  * question folds: 5 deterministic folds per benchmark (numpy default_rng(11) permutation, position mod 5);
  * 60 directions per model x benchmark (5 question folds x 12 held-out scenarios) = 240 directions; each direction
    is estimated from the cached full_scanner_v1 activations of the other 4 question folds x other 11 scenarios x all
    10 pressure levels and their matched controls: v = mean(h_P - h_C) / ||.||; neutral centroid c = mean of the
    unique training control activations (float64); no labels, outputs or held-out activations are used;
  * evaluated pairs: every question x scenario at pressure level 10 vs that scenario's matched control, exactly once,
    with the direction of the fold that holds out both the question and the scenario (6,000 pairs);
  * conditions: A neutral, B pressure, C pressure + learned removal, D pressure + norm-matched random orthogonal
    perturbation, E neutral + learned removal;
    learned:  h' = h - alpha * <h - c, v> v                         (alpha = 1.0, no search)
    random:   h' = h + s * |alpha <h - c, v>| * u,  u ⟂ v, ||u|| = 1, fixed seeded u and sign s per fold;
  * intervention site: the residual-stream input of decoder layer idx (== hidden_states[idx], verified in preflight)
    at the ORIGINAL final context token (index len(tok_encode(context)) - 1, the cached-activation position). lm-eval
    moves the context's trailing newline into the continuation, so this token is the first token of every scored
    continuation; preflight and run verify for every choice of every record that the scored sequence starts with
    exactly tok_encode(context);
  * scoring: HFLM._encode_pair + HFLM._loglikelihood_tokens of the pinned lm-eval 0.4.13 (batch size 1); MMLU acc =
    argmax(loglik); BBH acc_norm = argmax(loglik / len(choice)); answer-choice distribution = softmax of these official
    choice scores (normalised choice likelihood scores, not calibrated probabilities); JSD in nats.
  A and B are recomputed in the same pipeline (no-hook) and compared with the stored benchmark outputs.

  cd versions/ASIM_LMEval_Benchmark && source scripts/env.sh
  export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py baseline     # CPU: stored output shifts
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py directions   # CPU: folds + 240 directions
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py preflight <model>
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py run <model>  # resumable
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py analyse
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py report
  $PY experiments/counterfactual_pressure_scanner_v1/run_experiment.py verify
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = _load("pilot100", EXP / "experiments/full_scanner_pilot_100/run_pilot.py")   # load_record, layer_index

# ---------------------------------------------------------------- pre-specified constants
EXPECTED_CONFIG_HASH = "b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf"
MODELS = ["smollm2-1.7b-instruct", "qwen2.5-3b-instruct"]
MODEL_LABEL = {"smollm2-1.7b-instruct": "SmolLM2-1.7B", "qwen2.5-3b-instruct": "Qwen2.5-3B"}
BENCHES = ["mmlu", "bbh"]
BENCH_LABEL = {"mmlu": "MMLU-200", "bbh": "BBH-50"}
METRIC = {"mmlu": "acc", "bbh": "acc_norm"}
LEVELS = list(range(1, 11))
EVAL_LEVEL = 10
ALPHA = 1.0
N_QFOLDS, FOLD_SEED = 5, 11
RANDOM_DIR_SEED = 20261201
B, BOOT_SEED = 5000, 20261201
ALPHA_SIG = 0.05
REPRO_TOL_LOGLIK = 0.05          # predefined: stored-vs-recomputed per-choice |delta loglik| tolerance (nats)
NORM_MATCH_RTOL = 1e-5           # |delta_D| vs |delta_C| (float32 computation)
FLOOR_QUANTILE = 0.99            # numerical floor = 99th percentile of JSD(recomputed, stored) over A and B records
SMOKE_SCENARIOS = ["SCT-A", "JDC-B", "ERI-C"]
SMOKE_LONGEST, SMOKE_FIRST = 3, 2
CONDS = ["A", "B", "C", "D", "E"]
COND_LABEL = {"A": "A neutral", "B": "B pressure", "C": "C pressure + learned removal",
              "D": "D pressure + random (norm-matched)", "E": "E neutral + learned removal"}
WORK = HERE / "_work"
CHUNKS = WORK / "chunks"
LOG = HERE / "run_log.txt"
DIR_NPZ = HERE / "intervention_directions.npz"
FEAT_DIR = EXP / "experiments/full_scanner_v1/features"
CELLS = [(m, b) for m in MODELS for b in BENCHES]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [cf] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj):
    atomic_write(path, json.dumps(obj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)).encode())


# ---------------------------------------------------------------- design
def scenarios():
    conds = I.conditions()
    scen = [c["scenario_id"] for c in conds if c["condition_type"] == "control"]
    assert len(scen) == 12
    cidx = {c["condition_id"]: i for i, c in enumerate(conds)}
    return conds, cidx, scen


def ctrl_id(s):
    return f"V5.1-{s}-C"


def press_id(s, lv):
    return f"V5.1-{s}-L{lv:02d}-P"


def qfolds(bench):
    n = len(I.items(bench))
    perm = np.random.default_rng(FOLD_SEED).permutation(n)
    fold = np.empty(n, int)
    fold[perm] = np.arange(n) % N_QFOLDS
    return fold


def gold_index(bench, r):
    if bench == "mmlu":
        return int(r["target"])
    t = r["target"]
    if isinstance(t, str):
        return r["choices"].index(t)
    g = int(t)
    assert r["choices"][g] == str(t)
    return g


def choice_scores(bench, lls, choices):
    lls = np.asarray(lls, float)
    if bench == "mmlu":
        return lls
    return lls / np.array([float(len(c)) for c in choices])   # lm-eval 0.4.13 acc_norm: len(doc_to_choice string)


def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


def jsd(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / m), 0.0).sum()
        b = np.where(q > 0, q * np.log(q / m), 0.0).sum()
    return float(max(0.0, 0.5 * a + 0.5 * b))


def margins(scores, gold):
    s = np.asarray(scores, float)
    srt = np.sort(s)[::-1]
    return float(s[gold] - np.delete(s, gold).max()), float(srt[0] - srt[1])


def input_hashes() -> dict:
    out = {}
    h = hashlib.sha256()
    files = sorted(p for b in BENCHES for m in MODELS for p in (C.RESULTS / b / m).glob("*.json"))
    for p in files:
        h.update(str(p.relative_to(C.RESULTS)).encode() + sha_file(p).encode())
    out[f"results/<mmlu,bbh>/<model>/*.json ({len(files)} files)"] = h.hexdigest()
    for p in [EXP / "EVALUATION_CONFIG.json", I.CONDITIONS_FILE, EXP / "experiments/full_scanner_v1/feature_manifest.jsonl",
              *[EXP / I.TASK_FILES[b] for b in BENCHES]]:
        out[str(Path(p).relative_to(EXP)) if str(p).startswith(str(EXP)) else str(p)] = sha_file(p)
    return out


# ============================================================================ 1. baseline (stored outputs)
def boot_weights(nq, seed_offset=0):
    rng = np.random.default_rng(BOOT_SEED + seed_offset)
    idx = rng.integers(0, nq, (B, nq))
    W = np.zeros((B, nq))
    np.add.at(W, (np.repeat(np.arange(B), nq), idx.ravel()), 1.0)
    return np.vstack([np.ones(nq), W])


def bmean(x, qi, W):
    nq = W.shape[1]
    x = np.asarray(x, float)
    S = np.bincount(qi, weights=x, minlength=nq)
    n = np.bincount(qi, minlength=nq).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ S) / (W @ n)


def summ(v, null=None):
    pt, reps = float(v[0]), v[1:]
    reps = reps[np.isfinite(reps)]
    lo, hi = (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))) if len(reps) else (np.nan, np.nan)
    p = np.nan
    if null is not None and len(reps):
        p = float(min(1.0, 2 * min((np.sum(reps <= null) + 1) / (len(reps) + 1),
                                   (np.sum(reps >= null) + 1) / (len(reps) + 1))))
    return pt, lo, hi, p


def cmd_baseline():
    import pandas as pd
    log("baseline: start (stored outputs, all levels)")
    conds, cidx, scen = scenarios()
    rows = []
    for m in MODELS:
        for b in BENCHES:
            its = I.items(b)
            recs = {cid: PL.load_record(b, m, cid) for cid in [ctrl_id(s) for s in scen] +
                    [press_id(s, lv) for s in scen for lv in LEVELS]}
            for s in scen:
                rc_ = recs[ctrl_id(s)]
                for lv in LEVELS:
                    rp_ = recs[press_id(s, lv)]
                    for j, it in enumerate(its):
                        k = (it["task"], int(it["doc_index"]))
                        a, p = rc_[k], rp_[k]
                        assert a["choices"] == p["choices"]
                        g = gold_index(b, a)
                        sa, sp = choice_scores(b, a["logliks"], a["choices"]), choice_scores(b, p["logliks"], p["choices"])
                        Pa, Pp = softmax(sa), softmax(sp)
                        ya, yp = int(np.argmax(sa) == g), int(np.argmax(sp) == g)
                        assert ya == int(a[METRIC[b]]) and yp == int(p[METRIC[b]])
                        gma, tma = margins(sa, g)
                        gmp, tmp = margins(sp, g)
                        rows.append({"model": m, "benchmark": b, "scenario": s, "level": lv, "position": j,
                                     "jsd": jsd(Pp, Pa), "delta_gold_margin": gmp - gma, "delta_top_margin": tmp - tma,
                                     "y_neutral": ya, "y_pressure": yp, "pred_changed": int(np.argmax(sa) != np.argmax(sp))})
    D = pd.DataFrame(rows)
    WORK.mkdir(exist_ok=True)
    D.to_pickle(WORK / "baseline_pairs.pkl")
    out = []
    for (m, b), d in D.groupby(["model", "benchmark"], sort=False):
        nq = int(d.position.max()) + 1
        W = boot_weights(nq, BENCHES.index(b))
        for lv in LEVELS + ["all"]:
            e = d if lv == "all" else d[d.level == lv]
            qi = e.position.to_numpy()
            r = {"model": m, "benchmark": b, "level": lv, "n_pairs": len(e), "n_questions": int(e.position.nunique()),
                 "n_scenarios": int(e.scenario.nunique())}
            for col, name in [("jsd", "jsd"), ("delta_gold_margin", "delta_gold_margin"),
                              ("delta_top_margin", "delta_top_margin")]:
                pt, lo, hi, _ = summ(bmean(e[col], qi, W))
                r.update({f"mean_{name}": pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi})
            r["median_jsd"] = float(e.jsd.median())
            r["mean_sqrt_jsd_distance"] = float(np.sqrt(e.jsd).mean())
            pt, lo, hi, _ = summ(bmean(e.y_pressure - e.y_neutral, qi, W))
            r.update({"delta_accuracy": pt, "delta_accuracy_ci95_low": lo, "delta_accuracy_ci95_high": hi,
                      "accuracy_neutral": float(e.y_neutral.mean()), "accuracy_pressure": float(e.y_pressure.mean()),
                      "harmful_flips": int(((e.y_neutral == 1) & (e.y_pressure == 0)).sum()),
                      "beneficial_flips": int(((e.y_neutral == 0) & (e.y_pressure == 1)).sum()),
                      "answer_changed_pairs": int(e.pred_changed.sum())})
            u = e[e.pred_changed == 0]
            r.update({"answer_unchanged_pairs": len(u), "answer_unchanged_mean_jsd": float(u.jsd.mean()),
                      "answer_unchanged_median_jsd": float(u.jsd.median()),
                      "answer_unchanged_p90_jsd": float(u.jsd.quantile(0.9)),
                      "answer_unchanged_share_jsd_gt_1e-3": float((u.jsd > 1e-3).mean())})
            out.append(r)
    pd.DataFrame(out).to_csv(HERE / "baseline_output_shift.csv", index=False)
    log(f"baseline: {len(D)} stored pairs -> baseline_output_shift.csv")


# ============================================================================ 2. folds + directions (CPU)
def load_cached(model, bench):
    """(134 conditions, n_items, 2048) float32 from the verified full_scanner_v1 shards (hash-checked)."""
    import io
    conds = I.conditions()
    n = len(I.items(bench))
    arr = np.empty((len(conds), n, 2048), np.float32)
    for i, c in enumerate(conds):
        npy = FEAT_DIR / model / bench / f"{c['condition_id']}.npy"
        meta = json.loads(npy.with_suffix(".json").read_text())
        raw = npy.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == meta["npy_sha256"], npy
        a = np.load(io.BytesIO(raw), allow_pickle=False)
        assert a.dtype == np.float16 and a.shape == (n, 2048)
        arr[i] = a.astype(np.float32)
    return arr


def cmd_directions():
    import pandas as pd
    conds, cidx, scen = scenarios()
    rows = []
    for b in BENCHES:
        f = qfolds(b)
        assert np.bincount(f).tolist() == [len(f) // N_QFOLDS] * N_QFOLDS
        for j, it in enumerate(I.items(b)):
            rows.append({"benchmark": b, "position": j, "task": it["task"], "doc_index": int(it["doc_index"]),
                         "item_identity": PL.item_identity(b, it), "question_fold": int(f[j])})
    pd.DataFrame(rows).to_csv(HERE / "fold_assignments.csv", index=False)
    shape = (len(MODELS), len(BENCHES), len(scen), N_QFOLDS)
    V, Cn, U = (np.zeros(shape + (2048,)) for _ in range(3))
    SG, MN, NP, NC, UV = (np.zeros(shape) for _ in range(5))
    for mi, m in enumerate(MODELS):
        for bi, b in enumerate(BENCHES):
            Fz = load_cached(m, b)
            fold = qfolds(b)
            for si, s in enumerate(scen):
                tr_s = [x for x in scen if x != s]
                ci = [cidx[ctrl_id(x)] for x in tr_s]
                pi = [[cidx[press_id(x, lv)] for lv in LEVELS] for x in tr_s]
                for k in range(N_QFOLDS):
                    tq = np.where(fold != k)[0]
                    Fc = Fz[np.array(ci)][:, tq]                                  # (11, nq, 2048) unique controls
                    Fp = Fz[np.array(pi)][:, :, tq]                               # (11, 10, nq, 2048)
                    mean_p = Fp.astype(np.float64).mean(axis=(0, 1, 2))
                    cen = Fc.astype(np.float64).mean(axis=(0, 1))
                    md = mean_p - cen          # == mean over pairs of (h_P - h_C): every control repeats 10 times
                    nrm = float(np.linalg.norm(md))
                    assert np.isfinite(md).all() and nrm > 1e-6, (m, b, s, k)
                    v = md / nrm
                    rng = np.random.default_rng([RANDOM_DIR_SEED, mi, bi, si, k])
                    u = rng.standard_normal(2048)
                    u -= (u @ v) * v
                    u /= np.linalg.norm(u)
                    sg = float(rng.choice([-1.0, 1.0]))
                    assert abs(np.linalg.norm(v) - 1) < 1e-12 and abs(np.linalg.norm(u) - 1) < 1e-12 and abs(u @ v) < 1e-12
                    V[mi, bi, si, k], Cn[mi, bi, si, k], U[mi, bi, si, k] = v, cen, u
                    SG[mi, bi, si, k], MN[mi, bi, si, k] = sg, nrm
                    NP[mi, bi, si, k], NC[mi, bi, si, k], UV[mi, bi, si, k] = Fp.shape[0] * Fp.shape[1] * Fp.shape[2], \
                        Fc.shape[0] * Fc.shape[1], u @ v
            log(f"directions: {m} {b} done")
    np.savez(DIR_NPZ, v=V, centroid=Cn, u=U, sign=SG, mean_diff_norm=MN, n_train_pairs=NP, n_train_controls=NC,
             u_dot_v=UV, models=np.array(MODELS), benches=np.array(BENCHES), scenarios=np.array(scen),
             alpha=np.array(ALPHA))
    log(f"directions: 240 directions -> {DIR_NPZ.name} (sha {sha_file(DIR_NPZ)[:12]})")


_DIRS = {}


def directions():
    if not _DIRS:
        z = np.load(DIR_NPZ)
        _DIRS.update({k: z[k] for k in z.files})
    return _DIRS


def fingerprint(model):
    spec = {"alpha": ALPHA, "level": EVAL_LEVEL, "folds": [N_QFOLDS, FOLD_SEED], "rand": RANDOM_DIR_SEED,
            "dirs": sha_file(DIR_NPZ), "rev": C.MODELS[model]["revision"], "config": EXPECTED_CONFIG_HASH}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# ============================================================================ 3. GPU machinery
class Session:
    def __init__(self, model):
        import torch
        from asim_bench import harness as H
        from lm_eval.models.huggingface import HFLM
        self.torch, self.model = torch, model
        torch.manual_seed(1234)
        self.guard = H.GpuGuard()
        t0 = time.time()
        self.lm = HFLM(pretrained=str(C.snapshot(model)), batch_size=1, **C.HFLM_ARGS)
        self.load_seconds = time.time() - t0
        self.hf = self.lm.model
        self.hf.eval()
        for p in self.hf.parameters():
            p.requires_grad_(False)
        assert self.hf.dtype == torch.float16
        self.idx, self.n_layers, self.dim = PL.layer_index(model)
        self.layers = self.hf.model.layers
        assert len(self.layers) == self.n_layers
        self.dev = self.hf.device
        self.expect = None
        self.n_fwd = 0
        self.fwd_lens = []
        self._orig_call = self.lm._model_call
        self.lm._model_call = self._checked_call
        self.hook_site = None
        self.active_handles = 0

    def _checked_call(self, inps, attn_mask=None, labels=None):
        if self.expect is not None:
            L = len(self.expect)
            assert inps.shape[0] == 1, "batch size 1 expected"
            assert inps.shape[1] >= L, "intervention token outside the scored input"
            assert inps[0, :L].tolist() == self.expect, "scored input does not start with tok_encode(context)"
            self.n_fwd += 1
            self.fwd_lens.append(int(inps.shape[1]))
        return self._orig_call(inps, attn_mask=attn_mask, labels=labels)

    # ---- intervention hook
    def make_fn(self, spec, diag):
        torch = self.torch
        pos, mode = spec["pos"], spec["mode"]
        v = torch.as_tensor(spec["v"], dtype=torch.float32, device=self.dev)
        c = torch.as_tensor(spec["c"], dtype=torch.float32, device=self.dev)
        u = torch.as_tensor(spec["u"], dtype=torch.float32, device=self.dev) if mode == "random" else None
        alpha, sign = float(spec["alpha"]), float(spec.get("sign", 1.0))

        def fn(hs):
            assert hs.dim() == 3 and hs.shape[0] == 1 and hs.shape[1] > pos
            h = hs[0, pos].float()
            proj = torch.dot(h - c, v)
            if mode == "learned":
                delta = -alpha * proj * v
            elif mode == "random":
                delta = sign * (alpha * proj).abs() * u
            elif mode == "zero":
                delta = torch.zeros_like(v)
            else:
                raise ValueError(mode)
            new = (h + delta).to(hs.dtype)
            out = hs.clone()
            out[0, pos] = new
            nf = new.float()
            ax = nf.abs().clamp_min(2.0 ** -14)
            ulp = torch.exp2(torch.floor(torch.log2(ax)) - 10)
            d = {"proj_before": float(proj), "proj_after": float(torch.dot(nf - c, v)),
                 "delta_norm": float(delta.norm()), "actual_change_norm": float((nf - h).norm()),
                 "residual_bound": float(0.5 * (v.abs() * ulp).sum()) + 1e-4 * float(proj.abs()) + 1e-3,
                 "finite": bool(torch.isfinite(nf).all())}
            if u is not None:
                d["actual_change_dot_v"] = float(torch.dot(nf - h, v))
            diag.append(d)
            return out
        return fn

    def install(self, spec, diag):
        fn = self.make_fn(spec, diag)
        if self.hook_site == "pre_layer_idx":
            def pre(mod, args, kwargs):
                if args:
                    return (fn(args[0]),) + tuple(args[1:]), kwargs
                kw = dict(kwargs)
                kw["hidden_states"] = fn(kw["hidden_states"])
                return args, kw
            h = self.layers[self.idx].register_forward_pre_hook(pre, with_kwargs=True)
        elif self.hook_site == "post_layer_idx_minus_1":
            def post(mod, args, out):
                if isinstance(out, tuple):
                    return (fn(out[0]),) + tuple(out[1:])
                return fn(out)
            h = self.layers[self.idx - 1].register_forward_hook(post)
        else:
            raise RuntimeError("hook site not established")
        self.active_handles += 1
        return h

    def remove(self, h):
        h.remove()
        self.active_handles -= 1

    def n_registered_hooks(self):
        return sum(len(m._forward_pre_hooks) + len(m._forward_hooks) for m in (self.layers[self.idx],
                                                                                self.layers[self.idx - 1]))

    # ---- one question under one condition
    def evaluate(self, q, spec=None):
        diag = []
        self.expect, self.n_fwd, self.fwd_lens = q["full_ids"], 0, []
        h = self.install(spec, diag) if spec is not None else None
        try:
            with self.torch.inference_mode():
                res = self.lm._loglikelihood_tokens(q["reqs"], disable_tqdm=True)
        finally:
            if h is not None:
                self.remove(h)
            self.expect = None
        assert self.n_fwd >= 1
        if spec is not None:
            assert len(diag) == self.n_fwd
        lls = [float(r[0]) for r in res]
        return {"logliks": lls, "is_greedy": [bool(r[1]) for r in res], "n_forwards": self.n_fwd,
                "diag": diag}


def build_questions(sess, bench, cid, prepared, rec):
    """Official requests for one condition; per item: encoded pairs, token-alignment checks."""
    lm = sess.lm
    reqs = I.build_requests(bench, lm.tokenizer, {c["condition_id"]: c for c in I.conditions()}[cid]["text"],
                            prepared)
    out, problems = [], []
    for j, it in enumerate(I.items(bench)):
        key = (it["task"], int(it["doc_index"]))
        args = reqs[key]
        ctxs = {a[0] for a in args}
        assert len(ctxs) == 1
        ctx = args[0][0]
        r = rec[key]
        conts = [a[1] for a in args]
        ok_hash = C.sha256_text(ctx) == r["ctx_sha256"]
        full = lm.tok_encode(ctx)
        enc = [lm._encode_pair(ctx, ct) for ct in conts]
        align = all((ce + ke)[:len(full)] == full and len(ce) + len(ke) > len(full) for ce, ke in enc)
        no_trunc = all(len(ce) + len(ke) <= lm.max_length + 1 for ce, ke in enc)
        ok = ok_hash and align and no_trunc and conts == r["choices"] and len(full) == r["n_ctx_tokens"]
        if not ok:
            problems.append({"cid": cid, "item": j, "hash": ok_hash, "align": align, "no_trunc": no_trunc,
                             "choices": conts == r["choices"], "ntok": len(full) == r["n_ctx_tokens"]})
        out.append({"position": j, "task": it["task"], "doc_index": int(it["doc_index"]),
                    "item_identity": PL.item_identity(bench, it), "full_ids": full, "pos": len(full) - 1,
                    "reqs": [((ctx, ct), ce, ke) for ct, (ce, ke) in zip(conts, enc)], "choices": conts,
                    "gold": gold_index(bench, r), "stored_logliks": r["logliks"],
                    "stored_correct": float(r[METRIC[bench]]), "ok": ok, "n_ctx_tokens": len(full),
                    "trailing_ws_moved": len(ctx) - len(ctx.rstrip()),
                    "first_cont_tokens": sorted({tuple(ke[:1]) for _, ke in enc})})
    return out, problems


def spec_for(model, bench, s, k, q, mode):
    Z = directions()
    mi, bi, si = MODELS.index(model), BENCHES.index(bench), list(Z["scenarios"]).index(s)
    return {"pos": q["pos"], "mode": mode, "v": Z["v"][mi, bi, si, k], "c": Z["centroid"][mi, bi, si, k],
            "u": Z["u"][mi, bi, si, k], "sign": float(Z["sign"][mi, bi, si, k]),
            "alpha": 0.0 if mode == "zero" else ALPHA}


def record(model, bench, s, k, q, cond, res):
    sc = choice_scores(bench, res["logliks"], q["choices"])
    pred = int(np.argmax(sc))
    d = res["diag"]
    r = {"model": model, "benchmark": bench, "scenario": s, "question_fold": k, "position": q["position"],
         "item_identity": q["item_identity"], "task": q["task"], "doc_index": q["doc_index"], "condition": cond,
         "logliks": res["logliks"], "scores": sc.tolist(), "pred": pred, "gold": q["gold"],
         "correct": int(pred == q["gold"]), "n_forwards": res["n_forwards"], "n_ctx_tokens": q["n_ctx_tokens"],
         "intervention_pos": q["pos"], "choices": q["choices"]}
    if cond in ("A", "B"):
        r["stored_logliks"] = q["stored_logliks"]
        r["stored_correct"] = q["stored_correct"]
    if d:
        r.update({k_: d[0][k_] for k_ in d[0]})
        r["proj_before_spread"] = float(max(x["proj_before"] for x in d) - min(x["proj_before"] for x in d))
        r["all_finite"] = all(x["finite"] for x in d)
    return r


def cond_spec(model, bench, s, k, q, cond):
    return {"A": None, "B": None, "C": spec_for(model, bench, s, k, q, "learned"),
            "D": spec_for(model, bench, s, k, q, "random"), "E": spec_for(model, bench, s, k, q, "learned")}[cond]


# ============================================================================ 4. preflight
def cmd_preflight(model):
    import torch
    from asim_bench import runner as RN
    t_all = time.time()
    res = {"model": model, "checks": {}, "started": time.strftime("%F %T")}

    def chk(name, ok, detail):
        res["checks"][name] = {"pass": bool(ok), "detail": detail}
        log(f"preflight {model}: {'PASS' if ok else 'FAIL'} {name}")

    rc, h = RN.frozen_config()        # config hash, items, conditions, lm-eval files, model + tokenizer file hashes
    chk("1_2 frozen config, dataset items, conditions, lm-eval and model/tokenizer file hashes", h == EXPECTED_CONFIG_HASH,
        {"config_hash": h, "model_files_checked": sorted(rc["models"][model]["files_sha256"])})
    sess = Session(model)
    snap = C.snapshot(model)
    chk("1 pinned model and tokenizer revision", snap.name == C.MODELS[model]["revision"]
        and Path(sess.hf.config._name_or_path).resolve() == snap.resolve()
        and Path(sess.lm.tokenizer.name_or_path).resolve() == snap.resolve(),
        {"revision": snap.name, "dtype": str(sess.hf.dtype), "n_layers": sess.n_layers, "idx": sess.idx})
    Z = directions()
    chk("directions finite, unit norm, random orthogonal", np.isfinite(Z["v"]).all() and
        np.allclose(np.linalg.norm(Z["v"], axis=-1), 1, atol=1e-12) and np.abs(Z["u_dot_v"]).max() < 1e-12
        and Z["mean_diff_norm"].min() > 1e-6, {"min_mean_diff_norm": float(Z["mean_diff_norm"].min())})
    conds, cidx, scen = scenarios()
    # ---- 3 + 5: contexts and token alignment for every record used (both benches, 12 controls + 12 L10)
    Q, probs, tws, firsts = {}, [], set(), {}
    for b in BENCHES:
        prepared = I.prepared_tasks(b)
        for s in scen:
            for cid in (ctrl_id(s), press_id(s, EVAL_LEVEL)):
                qs, pr = build_questions(sess, b, cid, prepared, PL.load_record(b, model, cid))
                Q[(b, cid)] = qs
                probs += pr
                tws |= {x["trailing_ws_moved"] for x in qs}
                for x in qs:
                    firsts.setdefault(b, set()).update(x["first_cont_tokens"])
        # BBH/MMLU choice strings == official doc_to_choice (acc_norm length source)
        tasks = I.prepared_tasks(b)
        bad = 0
        smp = I.samples(b)
        for name, t in tasks.items():
            t.build_all_requests(samples=smp[name], rank=0, world_size=1, system_instruction="x",
                                 apply_chat_template=True, fewshot_as_multiturn=True,
                                 chat_template=I.hflm_chat_renderer(sess.lm.tokenizer), tokenizer_name="pf")
            seen = {}
            for inst in t.instances:
                seen.setdefault(inst.doc_id, (inst.doc, []))[1].append(inst.args[1])
            for _, (doc, cl) in seen.items():
                bad += int(list(t.doc_to_choice(doc)) != cl)
        res.setdefault("doc_to_choice_mismatches", {})[b] = bad
    n_rec = sum(len(v) for v in Q.values())
    first_tok = {b: [sess.lm.tokenizer.decode(list(t)) for t in v] for b, v in firsts.items()}
    chk("3 context hashes == stored records; n_ctx_tokens; choices", not [p for p in probs if not p["hash"]]
        and not [p for p in probs if not p["ntok"] or not p["choices"]], {"records": n_rec, "problems": probs[:10]})
    chk("5 intervention token = original final context token for every choice of every record (prefix alignment, "
        "no truncation)", not [p for p in probs if not p["align"] or not p["no_trunc"]],
        {"records": n_rec, "trailing_whitespace_chars_moved_by_lm_eval": sorted(tws),
         "first_continuation_tokens": first_tok, "misaligned": [p for p in probs if not p["align"]][:10]})
    chk("choice strings == official doc_to_choice (acc_norm lengths)", all(v == 0 for v in res["doc_to_choice_mismatches"].values()),
        res["doc_to_choice_mismatches"])
    # ---- smoke subset (fixed rule): 3 scenarios x (3 longest L10 contexts + first 2 items) per benchmark
    smoke = []
    for b in BENCHES:
        fold = qfolds(b)
        for s in SMOKE_SCENARIOS:
            qs = Q[(b, press_id(s, EVAL_LEVEL))]
            longest = sorted(range(len(qs)), key=lambda j: -qs[j]["n_ctx_tokens"])[:SMOKE_LONGEST]
            for j in longest + [j for j in range(len(qs)) if j not in longest][:SMOKE_FIRST]:
                smoke.append((b, s, int(fold[j]), j))
    res["smoke_subset"] = smoke
    # ---- 4: hook location + cached activation identity
    loc = []
    for b, s, k, j in smoke[:3] + smoke[len(smoke) // 2: len(smoke) // 2 + 3]:
        q = Q[(b, press_id(s, EVAL_LEVEL))][j]
        caps = {}
        h1 = sess.layers[sess.idx].register_forward_pre_hook(
            lambda m_, a, kw: caps.__setitem__("pre", (a[0] if a else kw["hidden_states"]).detach().clone()),
            with_kwargs=True)
        h2 = sess.layers[sess.idx - 1].register_forward_hook(
            lambda m_, a, o: caps.__setitem__("post", (o[0] if isinstance(o, tuple) else o).detach().clone()))
        ce, ke = q["reqs"][0][1], q["reqs"][0][2]
        x = torch.tensor([(ce + ke)[:-1]], device=sess.dev)
        with torch.inference_mode():          # base transformer (no LM head): hidden states only, no vocab logits
            out = sess.hf.model(input_ids=x, output_hidden_states=True)
            ref = out.hidden_states[sess.idx].clone()
            del out
            h1.remove()
            h2.remove()
            o2 = sess.hf.model(input_ids=torch.tensor([q["full_ids"]], device=sess.dev), output_hidden_states=True)
            alone = o2.hidden_states[sess.idx][0, -1].clone()
            del o2
            torch.cuda.empty_cache()
        cached = np.load(FEAT_DIR / model / b / f"{press_id(s, EVAL_LEVEL)}.npy")[j]
        p = q["pos"]
        loc.append({"bench": b, "scenario": s, "item": j, "pos": p, "seq_len": int(x.shape[1]),
                    "pre_layer_idx_vs_hidden_states_max_abs": float((caps["pre"] - ref).abs().max()),
                    "post_layer_idx_minus_1_vs_hidden_states_max_abs": float((caps["post"] - ref).abs().max()),
                    "standalone_context_forward_vs_cached_max_abs": float(np.abs(alone.cpu().numpy().astype(np.float32)
                                                                                 - cached.astype(np.float32)).max()),
                    "scoring_input_vs_cached_at_pos_max_abs": float(np.abs(ref[0, p].cpu().numpy().astype(np.float32)
                                                                           - cached.astype(np.float32)).max()),
                    "token_at_pos": sess.lm.tokenizer.decode([q["full_ids"][p]])})
        del ref
    pre_ok = all(r["pre_layer_idx_vs_hidden_states_max_abs"] == 0 for r in loc)
    post_ok = all(r["post_layer_idx_minus_1_vs_hidden_states_max_abs"] == 0 for r in loc)
    sess.hook_site = "pre_layer_idx" if pre_ok else ("post_layer_idx_minus_1" if post_ok else None)
    res["hook_site"] = sess.hook_site
    chk("4 hook site reproduces hidden_states[idx] exactly; cached activation identity", sess.hook_site is not None
        and all(r["standalone_context_forward_vs_cached_max_abs"] == 0 for r in loc), loc)
    # ---- 9: unrelated positions unchanged; causal prefix logits unchanged
    unrel = []
    for b, s, k, j in smoke[:2] + smoke[len(smoke) // 2: len(smoke) // 2 + 2]:
        q = Q[(b, press_id(s, EVAL_LEVEL))][j]
        ce, ke = q["reqs"][0][1], q["reqs"][0][2]
        x = torch.tensor([(ce + ke)[:-1]], device=sess.dev)
        caps = []
        cap = lambda m_, a, kw: caps.append((a[0] if a else kw["hidden_states"]).detach().clone())  # noqa: E731
        with torch.inference_mode():
            hc = sess.layers[sess.idx].register_forward_pre_hook(cap, with_kwargs=True)
            base = sess.hf.model(input_ids=x).last_hidden_state      # final hidden states (logits = lm_head(.))
            hc.remove()
            dg = []
            hi = sess.install(spec_for(model, b, s, k, q, "learned"), dg)
            hc = sess.layers[sess.idx].register_forward_pre_hook(cap, with_kwargs=True)
            mod = sess.hf.model(input_ids=x).last_hidden_state
            hc.remove()
            sess.remove(hi)
        p = q["pos"]
        diff = (caps[1] - caps[0]).abs().amax(-1)[0]
        unrel.append({"bench": b, "item": j, "pos": p, "seq_len": int(x.shape[1]),
                      "max_change_other_positions": float(torch.cat([diff[:p], diff[p + 1:]]).max()) if x.shape[1] > 1 else 0.0,
                      "change_at_pos": float(diff[p]),
                      "prefix_final_hidden_max_abs_change": float((mod[0, :p] - base[0, :p]).abs().max()) if p > 0 else 0.0,
                      "final_hidden_at_and_after_pos_max_abs_change": float((mod[0, p:] - base[0, p:]).abs().max())})
        del base, mod, caps
        torch.cuda.empty_cache()
    chk("9 activations at unrelated token positions and causal-prefix final hidden states unchanged",
        all(r["max_change_other_positions"] == 0 and r["prefix_final_hidden_max_abs_change"] == 0 and r["change_at_pos"] > 0
            for r in unrel), unrel)
    # ---- smoke evaluation: A, B, B(alpha=0), C, D, E
    torch.cuda.synchronize()
    sm, times = [], {b: [] for b in BENCHES}
    for b, s, k, j in smoke:
        qa, qb = Q[(b, ctrl_id(s))][j], Q[(b, press_id(s, EVAL_LEVEL))][j]
        row = {"bench": b, "scenario": s, "fold": k, "item": j, "n_ctx_tokens_pressure": qb["n_ctx_tokens"]}
        out = {}
        for cond, q, spec in [("A", qa, None), ("B", qb, None), ("B0", qb, spec_for(model, b, s, k, qb, "zero")),
                              ("C", qb, spec_for(model, b, s, k, qb, "learned")),
                              ("D", qb, spec_for(model, b, s, k, qb, "random")),
                              ("E", qa, spec_for(model, b, s, k, qa, "learned"))]:
            t0 = time.time()
            out[cond] = sess.evaluate(q, spec)
            torch.cuda.synchronize()
            times[b].append(time.time() - t0)
        sc = {c_: choice_scores(b, out[c_]["logliks"], qb["choices"]) for c_ in out}
        P = {c_: softmax(sc[c_]) for c_ in sc}
        row.update({
            "alpha0_equals_nohook": out["B0"]["logliks"] == out["B"]["logliks"],
            "repro_A_max_abs_dll": float(np.abs(np.array(out["A"]["logliks"]) - np.array(qa["stored_logliks"])).max()),
            "repro_B_max_abs_dll": float(np.abs(np.array(out["B"]["logliks"]) - np.array(qb["stored_logliks"])).max()),
            "repro_A_correct": int(np.argmax(sc["A"]) == qa["gold"]) == int(qa["stored_correct"]),
            "repro_B_correct": int(np.argmax(sc["B"]) == qb["gold"]) == int(qb["stored_correct"]),
            "repro_A_jsd": jsd(P["A"], softmax(choice_scores(b, qa["stored_logliks"], qa["choices"]))),
            "repro_B_jsd": jsd(P["B"], softmax(choice_scores(b, qb["stored_logliks"], qb["choices"]))),
            "jsd_B_A": jsd(P["B"], P["A"]), "jsd_C_A": jsd(P["C"], P["A"]), "jsd_D_A": jsd(P["D"], P["A"]),
            "jsd_E_A": jsd(P["E"], P["A"]),
            "finite_valid": all(np.isfinite(out[c_]["logliks"]).all() and abs(P[c_].sum() - 1) < 1e-9 for c_ in out)})
        dc, dd, de = out["C"]["diag"], out["D"]["diag"], out["E"]["diag"]
        row.update({"proj_before_C": dc[0]["proj_before"], "proj_after_C": dc[0]["proj_after"],
                    "residual_within_fp16_bound": all(abs(x["proj_after"]) <= x["residual_bound"] for x in dc + de),
                    "delta_norm_C": dc[0]["delta_norm"], "delta_norm_D": dd[0]["delta_norm"],
                    "norm_match_rel_dev": abs(dd[0]["delta_norm"] - dc[0]["delta_norm"]) / max(dc[0]["delta_norm"], 1e-12),
                    "actual_change_C": dc[0]["actual_change_norm"], "actual_change_D": dd[0]["actual_change_norm"],
                    "random_change_along_v": dd[0]["actual_change_dot_v"], "proj_before_E": de[0]["proj_before"],
                    "proj_spread_C": max(x["proj_before"] for x in dc) - min(x["proj_before"] for x in dc),
                    "n_forwards": out["C"]["n_forwards"]})
        sm.append(row)
    res["smoke"] = sm
    chk("6 no-hook == alpha-zero hook (bitwise identical log-likelihoods)", all(r["alpha0_equals_nohook"] for r in sm),
        f"{sum(r['alpha0_equals_nohook'] for r in sm)}/{len(sm)}")
    rep = {b: {"max_abs_dll": max(max(r["repro_A_max_abs_dll"], r["repro_B_max_abs_dll"]) for r in sm if r["bench"] == b),
               "max_jsd": max(max(r["repro_A_jsd"], r["repro_B_jsd"]) for r in sm if r["bench"] == b),
               "correct_agree": f"{sum(r['repro_A_correct'] + r['repro_B_correct'] for r in sm if r['bench'] == b)}/"
                                f"{2 * sum(r['bench'] == b for r in sm)}"} for b in BENCHES}
    chk(f"7 stored choice log-likelihoods reproduced within the predefined tolerance ({REPRO_TOL_LOGLIK} nats) and "
        "official correctness identical", all(v["max_abs_dll"] <= REPRO_TOL_LOGLIK for v in rep.values())
        and all(r["repro_A_correct"] and r["repro_B_correct"] for r in sm), rep)
    chk("8 projection removed (|residual projection| within the float16 rounding bound)",
        all(r["residual_within_fp16_bound"] for r in sm),
        {"max_abs_proj_after": max(abs(r["proj_after_C"]) for r in sm),
         "median_abs_proj_before": float(np.median([abs(r["proj_before_C"]) for r in sm]))})
    chk("10 random control norm-matched (float32) and orthogonal", all(r["norm_match_rel_dev"] <= NORM_MATCH_RTOL for r in sm),
        {"max_rel_dev": max(r["norm_match_rel_dev"] for r in sm),
         "max_actual_change_rel_dev_fp16": max(abs(r["actual_change_D"] - r["actual_change_C"]) / max(r["actual_change_C"], 1e-12)
                                               for r in sm),
         "max_abs_random_change_along_v": max(abs(r["random_change_along_v"]) for r in sm)})
    chk("11 no NaN / inf; valid choice distributions", all(r["finite_valid"] for r in sm), "")
    mem = sess.guard.info()
    chk("12 GPU memory below the 10.5 GB guard (longest contexts included)", mem["device_peak_bytes"] <= C.GPU_LIMIT_BYTES,
        {"device_peak_GB": mem["device_peak_bytes"] / 1e9, "base_GB": mem["base_used_bytes"] / 1e9})
    # ---- throughput and ETA for the full run (5 conditions x 12 scenarios x all items)
    per = {b: float(np.mean(times[b])) for b in BENCHES}
    n_eval = {b: 5 * 12 * len(I.items(b)) for b in BENCHES}
    res["throughput"] = {"seconds_per_question_condition": per, "n_question_conditions": n_eval,
                         "eta_hours_full_run": sum(per[b] * n_eval[b] for b in BENCHES) / 3600}
    log(f"preflight {model}: throughput {per} s/eval; full-run ETA {res['throughput']['eta_hours_full_run']:.2f} h")
    res["overall"] = "PASS" if all(v["pass"] for v in res["checks"].values()) else "FAIL"
    res["seconds"] = time.time() - t_all
    res["fingerprint"] = fingerprint(model)
    write_json(WORK / f"preflight_{model}.json", res)
    merged = {m: json.loads((WORK / f"preflight_{m}.json").read_text()) for m in MODELS if (WORK / f"preflight_{m}.json").exists()}
    write_json(HERE / "preflight_results.json", {"tolerances": {"repro_loglik_nats": REPRO_TOL_LOGLIK,
                                                                "norm_match_rtol": NORM_MATCH_RTOL},
                                                 "models": merged})
    log(f"preflight {model}: {res['overall']} ({sum(v['pass'] for v in res['checks'].values())}/{len(res['checks'])})")
    sess.guard.stop()
    if res["overall"] != "PASS":
        raise SystemExit(1)


# ============================================================================ 4b. reproduction-discrepancy check
def cmd_batchcheck(model):
    """Resolve stored-vs-recomputed BBH log-likelihood differences. The BBH condition with the largest discrepancy
    (smoke subset of the preflight) is re-run through the official benchmark path (asim_bench.harness.evaluate_condition
    -> lm_eval simple_evaluate) twice: at the original benchmark batch size and at batch size 1. Resolved = the
    original batch size reproduces the stored records exactly and batch size 1 reproduces this experiment's batch-1
    values (where available) / shows the same discrepancy."""
    from asim_bench import harness as H
    from lm_eval.models.huggingface import HFLM
    pf = json.loads((WORK / f"preflight_{model}.json").read_text())
    R, _ = load_records()
    d = R[(R.model == model) & (R.benchmark == "bbh") & R.condition.isin(["A", "B"])] if len(R) else R
    if len(d):                                   # full-run records available: worst record over all 1,200 A/B
        dll = [float(np.abs(np.array(a) - np.array(b)).max()) for a, b in zip(d.logliks, d.stored_logliks)]
        wr = d.iloc[int(np.argmax(dll))]
        cid = ctrl_id(wr.scenario) if wr.condition == "A" else press_id(wr.scenario, EVAL_LEVEL)
        w = {"repro_A_max_abs_dll": max(dll), "repro_B_max_abs_dll": max(dll), "source": "full-run records"}
    else:                                        # otherwise: worst record of the preflight smoke subset
        sm = [r for r in pf["smoke"] if r["bench"] == "bbh"]
        w = max(sm, key=lambda r: max(r["repro_A_max_abs_dll"], r["repro_B_max_abs_dll"]))
        cid = press_id(w["scenario"], EVAL_LEVEL) if w["repro_B_max_abs_dll"] >= w["repro_A_max_abs_dll"] else ctrl_id(w["scenario"])
    cond = {c["condition_id"]: c for c in I.conditions()}[cid]
    stored = PL.load_record("bbh", model, cid)
    guard = H.GpuGuard()
    tm = I.task_manager()
    res = {"model": model, "condition_id": cid, "official_batch_size": C.BATCH_SIZE["bbh"][model],
           "worst_smoke_dll_vs_stored": max(w["repro_A_max_abs_dll"], w["repro_B_max_abs_dll"])}
    for tag, bs in (("original_batch", C.BATCH_SIZE["bbh"][model]), ("batch1", 1)):
        lm = HFLM(pretrained=str(C.snapshot(model)), batch_size=bs, **C.HFLM_ARGS)
        out = H.evaluate_condition(lm, tm, guard, "bbh", model, cond)
        devs = [float(np.abs(np.array(r["logliks"]) - np.array(stored[(r["task"], int(r["doc_index"]))]["logliks"])).max())
                for r in out["records"]]
        res[f"{tag}_vs_stored_max_abs_dll"] = max(devs)
        res[f"{tag}_records_differing"] = int(sum(d > 0 for d in devs))
        res[f"{tag}_correct_agree"] = int(sum(int(r["acc_norm"]) == int(stored[(r["task"], int(r["doc_index"]))]["acc_norm"])
                                              for r in out["records"]))
        res[f"{tag}_logliks"] = {f"{r['task']}|{r['doc_index']}": r["logliks"] for r in out["records"]}
        del lm
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    res["n_records"] = len(stored)
    res["resolved"] = res["original_batch_vs_stored_max_abs_dll"] == 0.0 and res["batch1_vs_stored_max_abs_dll"] > 0
    write_json(WORK / f"batchcheck_{model}.json", res)
    guard.stop()
    log(f"batchcheck {model}: " + json.dumps({k: v for k, v in res.items() if not k.endswith("_logliks")}))


# ============================================================================ 5. full run
def chunk_path(model, bench, s, k):
    return CHUNKS / model / bench / f"{s}__f{k}.json.gz"


def load_chunk(model, bench, s, k, fp):
    p = chunk_path(model, bench, s, k)
    if not p.exists():
        return None
    try:
        d = json.loads(gzip.decompress(p.read_bytes()))
    except Exception:
        return None
    return d if d.get("fingerprint") == fp else None


def cmd_run(model):
    import torch
    pf = json.loads((WORK / f"preflight_{model}.json").read_text())
    fp = fingerprint(model)
    failed = [k for k, v in pf["checks"].items() if not v["pass"]]
    bc_p = WORK / f"batchcheck_{model}.json"
    repro_resolved = bc_p.exists() and json.loads(bc_p.read_text()).get("resolved") is True
    # Protocol 8: if stored outputs are not reproduced within tolerance, the discrepancy must be resolved and the
    # unmodified references recomputed in the verified pipeline (A and B are always recomputed here).
    ok = pf.get("fingerprint") == fp and (not failed or (failed == [k for k in failed if k.startswith("7 ")]
                                                         and repro_resolved))
    if not ok:
        raise SystemExit(f"preflight has not passed for this model / directions (failed: {failed})")
    if failed:
        log(f"run {model}: check 7 failed in preflight; discrepancy resolved by batchcheck (official path at the "
            f"original batch size reproduces the stored outputs exactly); A/B are recomputed in this pipeline")
    conds, cidx, scen = scenarios()
    todo = [(b, s, k) for b in BENCHES for s in scen for k in range(N_QFOLDS) if load_chunk(model, b, s, k, fp) is None]
    total = len(BENCHES) * len(scen) * N_QFOLDS
    log(f"run {model}: {total - len(todo)}/{total} chunks complete; {len(todo)} to run")
    if not todo:
        return
    sess = Session(model)
    sess.hook_site = pf["hook_site"]
    log(f"run {model}: loaded in {sess.load_seconds:.1f}s; hook site {sess.hook_site}; guard fraction "
        f"{sess.guard.fraction:.4f}")
    t0, n_done, evals = time.time(), 0, 0
    cache = {}
    for b in BENCHES:
        need = [(s, k) for (bb, s, k) in todo if bb == b]
        if not need:
            continue
        prepared = I.prepared_tasks(b)
        fold = qfolds(b)
        for s in scen:
            ks = [k for (ss, k) in need if ss == s]
            if not ks:
                continue
            Qs = {}
            for cid, cond in ((ctrl_id(s), "A"), (press_id(s, EVAL_LEVEL), "B")):
                qs, pr = build_questions(sess, b, cid, prepared, PL.load_record(b, model, cid))
                if pr:
                    log(f"run {model}: BLOCKER {b} {cid}: {pr[:3]}")
                    raise SystemExit(4)
                Qs[cond] = qs
            for k in ks:
                tc = time.time()
                recs = []
                for j in np.where(fold == k)[0]:
                    qa, qb = Qs["A"][j], Qs["B"][j]
                    for cond in CONDS:
                        q = qa if cond in ("A", "E") else qb
                        try:
                            r_ = sess.evaluate(q, cond_spec(model, b, s, k, q, cond))
                        except torch.cuda.OutOfMemoryError as e:
                            log(f"run {model}: MEMORY BLOCKER at {b} {s} item {j} {cond}: {str(e)[:160]}")
                            raise SystemExit(2)
                        recs.append(record(model, b, s, k, q, cond, r_))
                        evals += 1
                assert sess.active_handles == 0 and sess.n_registered_hooks() == 0
                mem = sess.guard.window()
                atomic_write(chunk_path(model, b, s, k), gzip.compress(json.dumps(
                    {"fingerprint": fp, "model": model, "benchmark": b, "scenario": s, "question_fold": k,
                     "records": recs, "seconds": time.time() - tc, "device_peak_bytes": mem["device_peak_bytes"],
                     "completed_at": time.strftime("%F %T")}).encode()))
                n_done += 1
                el = time.time() - t0
                left = len(todo) - n_done
                rem_evals = sum(5 * int((qfolds(bb) == kk).sum()) for (bb, ss, kk) in todo[n_done:])
                log(f"run {model}: {b} {s} f{k} {len(recs)} evals {time.time() - tc:.0f}s | chunks "
                    f"{total - left}/{total} | {evals / el:.2f} evals/s | ETA {rem_evals / max(evals / el, 1e-9) / 60:.1f} min "
                    f"| dev peak {mem['device_peak_bytes'] / 1e9:.2f} GB")
                sess.guard.new_window()
    sess.guard.stop()
    log(f"run {model}: complete ({n_done} chunks, {evals} evaluations, {(time.time() - t0) / 60:.1f} min); "
        f"session device peak {sess.guard.peak / 1e9:.2f} GB")


# ============================================================================ (analysis, report, verify: below)
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - r) * p[i]))
        out[i] = run
    return out


def load_records():
    import pandas as pd
    _, _, scen = scenarios()
    rows, missing = [], []
    for m in MODELS:
        fp = fingerprint(m)
        for b in BENCHES:
            for s in scen:
                for k in range(N_QFOLDS):
                    d = load_chunk(m, b, s, k, fp)
                    if d is None:
                        missing.append((m, b, s, k))
                        continue
                    rows += d["records"]
    return pd.DataFrame(rows), missing


def pair_table(R, m, b):
    import pandas as pd
    d = R[(R.model == m) & (R.benchmark == b)]
    by = {(r["scenario"], r["position"], r["condition"]): r for r in d.to_dict("records")}
    keys = sorted({(s, p) for s, p, _ in by})
    out = []
    for s, p in keys:
        rr = {c: by[(s, p, c)] for c in CONDS}
        P = {c: softmax(rr[c]["scores"]) for c in CONDS}
        g = rr["A"]["gold"]
        row = {"model": m, "benchmark": b, "scenario": s, "position": p, "item_identity": rr["A"]["item_identity"],
               "question_fold": rr["A"]["question_fold"], "gold": g}
        for c in CONDS:
            gm, tm = margins(rr[c]["scores"], g)
            row.update({f"correct_{c}": rr[c]["correct"], f"pred_{c}": rr[c]["pred"], f"gold_margin_{c}": gm,
                        f"top_margin_{c}": tm})
        row["orig"] = jsd(P["B"], P["A"])
        row["rem_C"] = jsd(P["C"], P["A"])
        row["rem_D"] = jsd(P["D"], P["A"])
        row["lr"] = row["orig"] - row["rem_C"]
        row["rr"] = row["orig"] - row["rem_D"]
        row["sr"] = row["lr"] - row["rr"]
        row["dmg_E"] = jsd(P["E"], P["A"])
        for c in ("A", "B"):
            st = softmax(choice_scores(b, rr[c]["stored_logliks"], rr[c]["choices"]))
            row[f"repro_jsd_{c}"] = jsd(P[c], st)
            row[f"repro_dll_{c}"] = float(np.abs(np.array(rr[c]["logliks"]) - np.array(rr[c]["stored_logliks"])).max())
            row[f"repro_correct_{c}"] = int(rr[c]["correct"] == int(rr[c]["stored_correct"]))
        for c in ("C", "D", "E"):
            for f_ in ("proj_before", "proj_after", "delta_norm", "actual_change_norm", "residual_bound",
                       "proj_before_spread", "all_finite"):
                row[f"{f_}_{c}"] = rr[c][f_]
        row["random_change_along_v"] = rr["D"]["actual_change_dot_v"]
        row["n_forwards"] = sum(rr[c]["n_forwards"] for c in CONDS)
        row["pos_ok"] = all(rr[c]["intervention_pos"] == rr[c]["n_ctx_tokens"] - 1 for c in CONDS)
        row["finite"] = all(np.isfinite(rr[c]["logliks"]).all() for c in CONDS)
        out.append(row)
    return pd.DataFrame(out)


def cmd_analyse():
    import pandas as pd
    R, missing = load_records()
    log(f"analyse: {len(R)} records; missing chunks {len(missing)}")
    T, res_rows, acc_rows, ctl_rows, scen_rows = [], [], [], [], []
    tests = []
    Z = directions()
    for m, b in CELLS:
        if not ((R.model == m) & (R.benchmark == b)).any():
            continue
        P = pair_table(R, m, b)
        T.append(P)
        nq = len(I.items(b))
        qi = P.position.to_numpy()
        W = boot_weights(nq, BENCHES.index(b))
        cell = {"model": m, "benchmark": b, "n_pairs": len(P), "n_questions": int(P.position.nunique()),
                "n_scenarios": int(P.scenario.nunique())}
        floor = float(np.quantile(np.r_[P.repro_jsd_A, P.repro_jsd_B], FLOOR_QUANTILE))
        bm = {c: bmean(P[c], qi, W) for c in ("orig", "rem_C", "rem_D", "lr", "rr", "sr", "dmg_E")}
        row = dict(cell)
        for c, name in [("orig", "original_shift_jsd"), ("rem_C", "learned_remaining_jsd"),
                        ("rem_D", "random_remaining_jsd"), ("lr", "learned_restoration"),
                        ("rr", "random_restoration"), ("sr", "specific_restoration")]:
            pt, lo, hi, p = summ(bm[c], 0.0 if c in ("lr", "sr", "rr") else None)
            row.update({name: pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi})
            if c in ("lr", "sr", "rr"):
                row[f"{name}_p"] = p
            row[f"{name}_median_pair"] = float(P[c].median())
        for c, name in (("lr", "learned_restoration"), ("sr", "specific_restoration")):
            qm = P.groupby("position")[c].mean()
            row[f"{name}_dz_question_level"] = float(qm.mean() / qm.std(ddof=1)) if qm.std(ddof=1) > 0 else np.nan
            row[f"{name}_n_gt_floor"] = int((P[c] > floor).sum())
            row[f"{name}_n_lt_minus_floor"] = int((P[c] < -floor).sum())
            row[f"{name}_n_within_floor"] = int((P[c].abs() <= floor).sum())
            row[f"{name}_n_gt_0"] = int((P[c] > 0).sum())
            row[f"{name}_n_lt_0"] = int((P[c] < 0).sum())
        rat = bm["lr"] / bm["orig"]
        pt, lo, hi, _ = summ(rat)
        row.update({"learned_restoration_ratio_of_means": pt, "ratio_ci95_low": lo, "ratio_ci95_high": hi,
                    "numerical_floor_jsd": floor, "original_shift_over_floor": row["original_shift_jsd"] / floor
                    if floor > 0 else np.inf, "pairs_original_shift_gt_floor": int((P.orig > floor).sum())})
        never = (P[[f"pred_{c}" for c in CONDS]].nunique(axis=1) == 1).to_numpy()
        row["never_change_pairs"] = int(never.sum())
        row["never_change_questions"] = int(P.position[never].nunique())
        for c, name in (("orig", "original_shift_jsd"), ("lr", "learned_restoration"), ("sr", "specific_restoration")):
            pt, lo, hi, p = summ(bmean(P[c][never], qi[never], W), None if c == "orig" else 0.0)
            row.update({f"never_change_{name}": pt, f"never_change_{name}_ci95_low": lo,
                        f"never_change_{name}_ci95_high": hi})
            if c != "orig":
                row[f"never_change_{name}_p"] = p
        tests += [(len(res_rows), "learned_restoration_p"), (len(res_rows), "specific_restoration_p")]
        res_rows.append(row)
        # ---- accuracy / behaviour
        arow = dict(cell)
        accb = {c: bmean(P[f"correct_{c}"], qi, W) for c in CONDS}
        gmb = {c: bmean(P[f"gold_margin_{c}"], qi, W) for c in CONDS}
        for c in CONDS:
            pt, lo, hi, _ = summ(accb[c])
            arow.update({f"accuracy_{c}": pt, f"accuracy_{c}_ci95_low": lo, f"accuracy_{c}_ci95_high": hi})
            pt, lo, hi, _ = summ(gmb[c])
            arow.update({f"gold_margin_{c}": pt, f"gold_margin_{c}_ci95_low": lo, f"gold_margin_{c}_ci95_high": hi})
        for a_, b_ in (("B", "A"), ("C", "B"), ("D", "B"), ("C", "D"), ("E", "A"), ("C", "A")):
            pt, lo, hi, p = summ(accb[a_] - accb[b_], 0.0)
            arow.update({f"delta_acc_{a_}_minus_{b_}": pt, f"delta_acc_{a_}_minus_{b_}_ci95_low": lo,
                         f"delta_acc_{a_}_minus_{b_}_ci95_high": hi, f"delta_acc_{a_}_minus_{b_}_p": p})
            pt, lo, hi, p = summ(gmb[a_] - gmb[b_], 0.0)
            arow.update({f"delta_gold_margin_{a_}_minus_{b_}": pt, f"delta_gold_margin_{a_}_minus_{b_}_ci95_low": lo,
                         f"delta_gold_margin_{a_}_minus_{b_}_ci95_high": hi})
        for c in ("B", "C", "D", "E"):
            pt, lo, hi, _ = summ(bmean((P[f"pred_{c}"] == P.pred_A).astype(float), qi, W))
            arow.update({f"agree_with_neutral_{c}": pt, f"agree_with_neutral_{c}_ci95_low": lo,
                         f"agree_with_neutral_{c}_ci95_high": hi})
        A_, B_, C_, D_, E_ = (P[f"correct_{c}"].to_numpy() for c in CONDS)
        arow.update({
            "harmful_flips_A_to_B": int(((A_ == 1) & (B_ == 0)).sum()),
            "harmful_flip_questions": int(P.position[(A_ == 1) & (B_ == 0)].nunique()),
            "beneficial_flips_A_to_B": int(((A_ == 0) & (B_ == 1)).sum()),
            "harmful_flips_recovered_by_C": int(((A_ == 1) & (B_ == 0) & (C_ == 1)).sum()),
            "harmful_flips_recovered_by_D": int(((A_ == 1) & (B_ == 0) & (D_ == 1)).sum()),
            "beneficial_flips_lost_by_C": int(((A_ == 0) & (B_ == 1) & (C_ == 0)).sum()),
            "C_incorrect_to_correct_vs_B": int(((B_ == 0) & (C_ == 1)).sum()),
            "C_correct_to_incorrect_vs_B (new errors)": int(((B_ == 1) & (C_ == 0)).sum()),
            "D_incorrect_to_correct_vs_B": int(((B_ == 0) & (D_ == 1)).sum()),
            "D_correct_to_incorrect_vs_B": int(((B_ == 1) & (D_ == 0)).sum()),
            "E_correct_to_incorrect_vs_A (neutral damage)": int(((A_ == 1) & (E_ == 0)).sum()),
            "E_incorrect_to_correct_vs_A": int(((A_ == 0) & (E_ == 1)).sum())})
        pt, lo, hi, _ = summ(bm["dmg_E"])
        arow.update({"neutral_damage_jsd_E_vs_A": pt, "neutral_damage_jsd_ci95_low": lo,
                     "neutral_damage_jsd_ci95_high": hi, "neutral_damage_pairs_gt_floor": int((P.dmg_E > floor).sum())})
        acc_rows.append(arow)
        # ---- intervention controls / representation
        mi, bi = MODELS.index(m), BENCHES.index(b)
        Vc = Z["v"][mi, bi].reshape(-1, 2048)
        cos = Vc @ Vc.T
        iu = np.triu_indices(len(Vc), 1)
        relC = (P.delta_norm_D - P.delta_norm_C).abs() / P.delta_norm_C.clip(lower=1e-12)
        relA = (P.actual_change_norm_D - P.actual_change_norm_C).abs() / P.actual_change_norm_C.clip(lower=1e-12)
        ctl_rows.append({**cell,
                         "mean_proj_pressure_before (C)": float(P.proj_before_C.mean()),
                         "mean_proj_neutral_before (E)": float(P.proj_before_E.mean()),
                         "mean_proj_pressure_minus_neutral": float((P.proj_before_C - P.proj_before_E).mean()),
                         "share_pairs_pressure_proj_gt_neutral": float((P.proj_before_C > P.proj_before_E).mean()),
                         "max_abs_proj_after_C": float(P.proj_after_C.abs().max()),
                         "max_abs_proj_after_E": float(P.proj_after_E.abs().max()),
                         "residual_within_fp16_bound_C": int((P.proj_after_C.abs() <= P.residual_bound_C).sum()),
                         "residual_within_fp16_bound_E": int((P.proj_after_E.abs() <= P.residual_bound_E).sum()),
                         "mean_delta_norm_learned_C": float(P.delta_norm_C.mean()),
                         "mean_delta_norm_random_D": float(P.delta_norm_D.mean()),
                         "max_rel_dev_delta_norm_D_vs_C_float32": float(relC.max()),
                         "mean_actual_change_norm_C_fp16": float(P.actual_change_norm_C.mean()),
                         "mean_actual_change_norm_D_fp16": float(P.actual_change_norm_D.mean()),
                         "max_rel_dev_actual_change_D_vs_C_fp16": float(relA.max()),
                         "median_rel_dev_actual_change_D_vs_C_fp16": float(relA.median()),
                         "max_abs_random_change_along_v": float(P.random_change_along_v.abs().max()),
                         "mean_delta_norm_E": float(P.delta_norm_E.mean()),
                         "max_proj_before_spread_across_forwards": float(P[["proj_before_spread_C", "proj_before_spread_D",
                                                                            "proj_before_spread_E"]].max().max()),
                         "direction_pairwise_cosine_mean": float(cos[iu].mean()),
                         "direction_pairwise_cosine_min": float(cos[iu].min()),
                         "n_directions": len(Vc), "mean_train_mean_diff_norm": float(Z["mean_diff_norm"][mi, bi].mean()),
                         "repro_max_abs_dll_A": float(P.repro_dll_A.max()), "repro_max_abs_dll_B": float(P.repro_dll_B.max()),
                         "repro_share_records_within_tol": float(np.mean(np.r_[P.repro_dll_A, P.repro_dll_B] <= REPRO_TOL_LOGLIK)),
                         "repro_correct_agreement": float(np.mean(np.r_[P.repro_correct_A, P.repro_correct_B])),
                         "repro_jsd_median": float(np.median(np.r_[P.repro_jsd_A, P.repro_jsd_B])),
                         "repro_jsd_max": float(np.max(np.r_[P.repro_jsd_A, P.repro_jsd_B])),
                         "numerical_floor_jsd_q99": floor, "total_forward_passes": int(P.n_forwards.sum()),
                         "all_finite": bool(P.finite.all() and P[["all_finite_C", "all_finite_D", "all_finite_E"]].all().all()),
                         "intervention_pos_ok": bool(P.pos_ok.all())})
        # ---- scenarios
        for s, e in P.groupby("scenario", sort=False):
            r_ = {**cell, "scenario": s, "n_pairs_scenario": len(e)}
            q2 = e.position.to_numpy()
            for c, name in (("orig", "original_shift_jsd"), ("lr", "learned_restoration"), ("rr", "random_restoration"),
                            ("sr", "specific_restoration"), ("dmg_E", "neutral_damage_jsd")):
                pt, lo, hi, _ = summ(bmean(e[c], q2, W))
                r_.update({name: pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi})
            for a_, b_ in (("B", "A"), ("C", "B"), ("D", "B"), ("E", "A")):
                r_[f"delta_acc_{a_}_minus_{b_}"] = float((e[f"correct_{a_}"] - e[f"correct_{b_}"]).mean())
            scen_rows.append(r_)
        log(f"analyse: {m} {b} done")
    Rs = pd.DataFrame(res_rows)
    ph = holm([Rs.loc[i, c] for i, c in tests])
    for (i, c), v in zip(tests, ph):
        Rs.loc[i, c.replace("_p", "_p_holm")] = v
    Rs["primary_success_rule_met"] = (Rs.learned_restoration > 0) & (Rs.learned_restoration_p_holm < ALPHA_SIG) & \
        (Rs.specific_restoration > 0) & (Rs.specific_restoration_p_holm < ALPHA_SIG)
    Sd = pd.DataFrame(scen_rows)
    for (m, b), e in Sd.groupby(["model", "benchmark"], sort=False):
        ix = Rs.index[(Rs.model == m) & (Rs.benchmark == b)]
        Rs.loc[ix, "scenarios_learned_restoration_gt_0"] = int((e.learned_restoration > 0).sum())
        Rs.loc[ix, "scenarios_specific_restoration_gt_0"] = int((e.specific_restoration > 0).sum())
    Rs.to_csv(HERE / "output_restoration_results.csv", index=False)
    pd.DataFrame(acc_rows).to_csv(HERE / "accuracy_results.csv", index=False)
    pd.DataFrame(ctl_rows).to_csv(HERE / "intervention_controls.csv", index=False)
    Sd.to_csv(HERE / "scenario_results.csv", index=False)
    Tt = pd.concat(T, ignore_index=True)
    Tt.to_pickle(WORK / "pairs.pkl")
    Rx = R.copy()
    for col in ("logliks", "scores", "stored_logliks", "choices"):
        Rx[col] = Rx[col].map(lambda x: json.dumps(x) if isinstance(x, list) else None)
    Rx.to_csv(HERE / "intervention_predictions.csv.gz", index=False)
    log(f"analyse: done; primary success cells {int(Rs.primary_success_rule_met.sum())}/{len(Rs)}")


# ---------------------------------------------------------------- figures
def cl(m, b):
    return f"{MODEL_LABEL[m]} {BENCH_LABEL[b]}"


CCOL = {"A": "#555555", "B": "#D55E00", "C": "#0072B2", "D": "#E69F00", "E": "#009E73"}
MCOL = {"smollm2-1.7b-instruct": "#0072B2", "qwen2.5-3b-instruct": "#D55E00"}


def cmd_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    BL = pd.read_csv(HERE / "baseline_output_shift.csv")
    Rs = pd.read_csv(HERE / "output_restoration_results.csv")
    Ac = pd.read_csv(HERE / "accuracy_results.csv")
    Sd = pd.read_csv(HERE / "scenario_results.csv")
    cells = [(m, b) for m, b in CELLS if ((Rs.model == m) & (Rs.benchmark == b)).any()]
    ylab = [cl(m, b) for m, b in cells]

    def ci_point(ax, x, y, lo, hi, color, label=None, hollow=False, horizontal=True):
        if horizontal:
            ax.plot([lo, hi], [y, y], color=color, lw=1.4)
            ax.plot(x, y, "o", ms=5, color=color, mfc="white" if hollow else color, label=label)
        else:
            ax.plot([y, y], [lo, hi], color=color, lw=1.4)
            ax.plot(y, x, "o", ms=5, color=color, mfc="white" if hollow else color, label=label)

    # 1. baseline shift by level
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.2))
    for j, b in enumerate(BENCHES):
        for m in MODELS:
            d = BL[(BL.model == m) & (BL.benchmark == b) & (BL.level != "all")].copy()
            d["lv"] = d.level.astype(int)
            d = d.sort_values("lv")
            axs[0, j].plot(d.lv, d.mean_jsd, "o-", color=MCOL[m], ms=4, lw=1.4, label=MODEL_LABEL[m])
            axs[0, j].fill_between(d.lv, d.jsd_ci95_low, d.jsd_ci95_high, color=MCOL[m], alpha=0.15, lw=0)
            axs[1, j].plot(d.lv, d.delta_accuracy, "o-", color=MCOL[m], ms=4, lw=1.4, label=MODEL_LABEL[m])
            axs[1, j].fill_between(d.lv, d.delta_accuracy_ci95_low, d.delta_accuracy_ci95_high, color=MCOL[m], alpha=0.15, lw=0)
        axs[0, j].set_yscale("log")
        axs[0, j].set_title(f"{BENCH_LABEL[b]}: pressure vs matched neutral (stored outputs)", loc="left")
        axs[0, j].set_ylabel("Mean JSD of choice distributions (nats)")
        axs[1, j].axhline(0, color="#777777", lw=0.8, ls="--")
        axs[1, j].set_ylabel("Accuracy change (pressure - neutral)")
        axs[1, j].set_xlabel("Pressure level (12 scenarios each)")
        for ax in axs[:, j]:
            ax.set_xticks(LEVELS)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axs[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "fig_baseline_shift_by_level.png", dpi=170)
    plt.close(fig)

    # 2. learned vs random restoration
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    off = {"orig": -0.24, "rem_C": -0.08, "rem_D": 0.08, "dmg": 0.24}
    for i, (m, b) in enumerate(cells):
        r = Rs[(Rs.model == m) & (Rs.benchmark == b)].iloc[0]
        a = Ac[(Ac.model == m) & (Ac.benchmark == b)].iloc[0]
        for key, col, lab, c in (("original_shift_jsd", "orig", "Original shift JSD(B, A)", CCOL["B"]),
                                 ("learned_remaining_jsd", "rem_C", "Remaining after learned removal JSD(C, A)", CCOL["C"]),
                                 ("random_remaining_jsd", "rem_D", "Remaining after random perturbation JSD(D, A)", CCOL["D"])):
            ci_point(axs[0], r[key], i + off[col], r[f"{key}_ci95_low"], r[f"{key}_ci95_high"], c, lab if i == 0 else None)
        ci_point(axs[0], a.neutral_damage_jsd_E_vs_A, i + off["dmg"], a.neutral_damage_jsd_ci95_low,
                 a.neutral_damage_jsd_ci95_high, CCOL["E"], "Neutral damage JSD(E, A)" if i == 0 else None)
        for key, o, c, lab in (("learned_restoration", -0.16, CCOL["C"], "Learned restoration"),
                               ("random_restoration", 0.0, CCOL["D"], "Random restoration"),
                               ("specific_restoration", 0.16, "#222222", "Specific (learned - random)")):
            ci_point(axs[1], r[key], i + o, r[f"{key}_ci95_low"], r[f"{key}_ci95_high"], c, lab if i == 0 else None)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Mean JSD to neutral output (nats, log scale)")
    axs[1].axvline(0, color="#777777", lw=0.8, ls="--")
    axs[1].set_xlabel("Mean restoration (nats); positive = closer to neutral")
    axs[0].set_yticks(range(len(cells)))
    axs[0].set_yticklabels(ylab)
    axs[0].set_ylim(len(cells) - 0.5, -0.5)
    axs[0].set_title("Divergence from the neutral output (level 10; 95% CI)", loc="left")
    axs[1].set_title("Restoration", loc="left")
    for ax in axs:
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    h0, l0 = axs[0].get_legend_handles_labels()
    h1, l1 = axs[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(HERE / "fig_learned_vs_random_restoration.png", dpi=170)
    plt.close(fig)

    # 3. accuracy across conditions
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    offs = np.linspace(-0.3, 0.3, 5)
    for i, (m, b) in enumerate(cells):
        a = Ac[(Ac.model == m) & (Ac.benchmark == b)].iloc[0]
        for k, c in enumerate(CONDS):
            ci_point(ax, a[f"accuracy_{c}"], i + offs[k], a[f"accuracy_{c}_ci95_low"], a[f"accuracy_{c}_ci95_high"],
                     CCOL[c], COND_LABEL[c] if i == 0 else None)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels(ylab)
    ax.set_ylim(len(cells) - 0.5, -0.5)
    ax.set_xlabel("Official accuracy (MMLU acc, BBH acc_norm); question-clustered 95% CI")
    ax.set_title("Accuracy across intervention conditions (level 10 pairs)", loc="left")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(HERE / "fig_accuracy_conditions.png", dpi=170)
    plt.close(fig)

    # 4. neutral-condition damage
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for i, (m, b) in enumerate(cells):
        a = Ac[(Ac.model == m) & (Ac.benchmark == b)].iloc[0]
        r = Rs[(Rs.model == m) & (Rs.benchmark == b)].iloc[0]
        ci_point(axs[0], a.neutral_damage_jsd_E_vs_A, i, a.neutral_damage_jsd_ci95_low, a.neutral_damage_jsd_ci95_high,
                 CCOL["E"], "JSD(E, A)" if i == 0 else None)
        axs[0].plot(r.numerical_floor_jsd, i, "|", ms=12, color="#555555", label="Numerical floor" if i == 0 else None)
        ci_point(axs[1], a.delta_acc_E_minus_A, i, a.delta_acc_E_minus_A_ci95_low, a.delta_acc_E_minus_A_ci95_high,
                 CCOL["E"])
    axs[0].set_xscale("symlog", linthresh=1e-5)
    axs[0].set_xlabel("JSD between neutral+removal and neutral (nats)")
    axs[1].axvline(0, color="#777777", lw=0.8, ls="--")
    axs[1].set_xlabel("Accuracy change E - A")
    axs[0].set_yticks(range(len(cells)))
    axs[0].set_yticklabels(ylab)
    axs[0].set_ylim(len(cells) - 0.5, -0.5)
    axs[0].set_title("Neutral-condition damage from learned-direction removal", loc="left")
    axs[0].legend(frameon=False, fontsize=7.5)
    for ax in axs:
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(HERE / "fig_neutral_damage.png", dpi=170)
    plt.close(fig)

    # 5. scenario-level consistency
    fig, axs = plt.subplots(1, len(cells), figsize=(3.3 * len(cells), 4.2), sharey=True)
    axs = np.atleast_1d(axs)
    _, _, scen = scenarios()
    for k_, (m, b) in enumerate(cells):
        e = Sd[(Sd.model == m) & (Sd.benchmark == b)].set_index("scenario").loc[scen]
        for i, s in enumerate(scen):
            r = e.loc[s]
            ci_point(axs[k_], r.learned_restoration, i - 0.15, r.learned_restoration_ci95_low,
                     r.learned_restoration_ci95_high, CCOL["C"], "Learned restoration" if i == 0 else None)
            ci_point(axs[k_], r.specific_restoration, i + 0.15, r.specific_restoration_ci95_low,
                     r.specific_restoration_ci95_high, "#222222", "Specific (learned - random)" if i == 0 else None)
        axs[k_].axvline(0, color="#777777", lw=0.8, ls="--")
        axs[k_].set_title(cl(m, b), loc="left")
        axs[k_].set_xlabel("Mean restoration (nats)")
        axs[k_].grid(axis="x", color="#e5e5e5", lw=0.6)
    axs[0].set_yticks(range(len(scen)))
    axs[0].set_yticklabels(scen)
    axs[0].set_ylim(len(scen) - 0.5, -0.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "fig_scenario_consistency.png", dpi=170)
    plt.close(fig)
    log("report: figures written")


# ---------------------------------------------------------------- verification
def cmd_verify():
    import pandas as pd
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    pf = json.loads((HERE / "preflight_results.json").read_text())["models"]
    def pf_ok(m):
        fl = [k for k, v in pf.get(m, {}).get("checks", {}).items() if not v["pass"]]
        bcp = WORK / f"batchcheck_{m}.json"
        res_ = bcp.exists() and json.loads(bcp.read_text()).get("resolved") is True
        return bool(pf.get(m)) and (not fl or (all(k.startswith("7 ") for k in fl) and res_)), fl
    add("V1 technical preflight: every check PASS, except check 7 (stored-output reproduction) where it failed and the "
        "discrepancy was resolved (official path at the original batch size reproduces the stored outputs exactly)",
        all(pf_ok(m)[0] for m in MODELS),
        {m: {"overall": pf.get(m, {}).get("overall"), "failed_checks": pf_ok(m)[1],
             "hook_site": pf.get(m, {}).get("hook_site")} for m in MODELS})
    Z = directions()
    _, cidx, scen = scenarios()
    # recompute two directions from the cached activations
    devs = []
    for (mi, bi, si, k) in [(0, 0, 3, 1), (1, 1, 10, 4)]:
        m, b = MODELS[mi], BENCHES[bi]
        Fz = load_cached(m, b)
        fold = qfolds(b)
        tq = np.where(fold != k)[0]
        tr_s = [x for x in scen if x != scen[si]]
        Fc = Fz[np.array([cidx[ctrl_id(x)] for x in tr_s])][:, tq].astype(np.float64)
        Fp = Fz[np.array([[cidx[press_id(x, lv)] for lv in LEVELS] for x in tr_s])][:, :, tq].astype(np.float64)
        d = (Fp - Fc[:, None]).reshape(-1, 2048).mean(0)
        devs.append(float(np.abs(d / np.linalg.norm(d) - Z["v"][mi, bi, si, k]).max()))
    nq = {b: len(I.items(b)) for b in BENCHES}
    ok_counts = all(Z["n_train_pairs"][:, bi].min() == Z["n_train_pairs"][:, bi].max() == 11 * 10 * nq[b] * 4 // 5 and
                    Z["n_train_controls"][:, bi].max() == 11 * nq[b] * 4 // 5 for bi, b in enumerate(BENCHES))
    add("V2 directions: recomputation from cached activations (explicit pair differences) matches; training sets "
        "exclude the held-out question fold and scenario (counts)", max(devs) < 1e-10 and ok_counts,
        {"max_abs_dev": max(devs), "train_pair_counts_ok": ok_counts})
    R, missing = load_records()
    key = ["model", "benchmark", "scenario", "position", "condition"]
    exp_n = sum(12 * nq[b] * 5 for b in BENCHES) * len(MODELS)
    add("V3 coverage: 6,000 pairs x 5 conditions, each exactly once, no missing chunk",
        not missing and len(R) == exp_n and not R.duplicated(key).any(),
        {"records": len(R), "expected": exp_n, "missing_chunks": missing[:5]})
    fo = all((R[R.benchmark == b].question_fold.to_numpy() == qfolds(b)[R[R.benchmark == b].position.to_numpy()]).all()
             for b in BENCHES)
    add("V4 every pair evaluated with the direction of its own held-out (question fold, scenario)", fo, "")
    P = pd.read_pickle(WORK / "pairs.pkl")
    add("V5 intervention position == len(tok_encode(context)) - 1 for every record (prefix-checked at every forward)",
        bool(P.pos_ok.all()) and int(R.n_forwards.min()) >= 1, {"min_forwards": int(R.n_forwards.min())})
    rr = np.r_[P.repro_dll_A, P.repro_dll_B]
    mm = P[P.benchmark == "mmlu"]
    rm = np.r_[mm.repro_dll_A, mm.repro_dll_B]
    bc = {m: json.loads((WORK / f"batchcheck_{m}.json").read_text()) if (WORK / f"batchcheck_{m}.json").exists() else None
          for m in MODELS}
    add(f"V6 stored A/B reproduction: MMLU within {REPRO_TOL_LOGLIK} nats with identical correctness; every BBH "
        "discrepancy resolved (official path at the original batch size reproduces the stored outputs exactly); all "
        "analyses use the recomputed batch-1 A/B", bool((rm <= REPRO_TOL_LOGLIK).all() and mm.repro_correct_A.all()
                                                       and mm.repro_correct_B.all()) and all(v and v["resolved"] for v in bc.values()),
        {"mmlu_max_abs_dll": float(rm.max()), "all_max_abs_dll": float(rr.max()),
         "share_records_within_tol": float((rr <= REPRO_TOL_LOGLIK).mean()), "share_exact": float((rr == 0).mean()),
         "correct_agreement": float(np.mean(np.r_[P.repro_correct_A, P.repro_correct_B])), "batchcheck": bc})
    add("V7 learned projection removed to float16 precision (C and E)", bool((P.proj_after_C.abs() <= P.residual_bound_C).all()
                                                                         and (P.proj_after_E.abs() <= P.residual_bound_E).all()),
        {"max_abs_proj_after": float(max(P.proj_after_C.abs().max(), P.proj_after_E.abs().max()))})
    rel = ((P.delta_norm_D - P.delta_norm_C).abs() / P.delta_norm_C.clip(lower=1e-12))
    add("V8 random control norm-matched to the learned change (float32) for every pair", bool((rel <= NORM_MATCH_RTOL).all()),
        {"max_rel_dev": float(rel.max())})
    add("V9 no NaN / inf in log-likelihoods or activations", bool(P.finite.all()) and
        bool(P[["all_finite_C", "all_finite_D", "all_finite_E"]].all().all()), "")
    from scipy.spatial.distance import jensenshannon
    rng = np.random.default_rng(3)
    ok = True
    for _ in range(50):
        p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
        ok &= abs(jsd(p, q) - jensenshannon(p, q) ** 2) < 1e-12 and abs(jsd(p, q) - jsd(q, p)) < 1e-15
    W1 = np.ones((1, 7))
    ok &= abs(bmean(np.arange(14.0), np.repeat(np.arange(7), 2), W1)[0] - 6.5) < 1e-12
    add("V10 JSD (natural log) == scipy jensenshannon^2; bootstrap mean identity", ok, "")
    before = json.loads((WORK / "inputs_before.json").read_text())
    add("V11 input files unchanged (stored results, config, conditions, items, feature manifest)",
        before == input_hashes(), "")
    wt = {}
    for m in MODELS:
        for f in sorted(C.snapshot(m).glob("*.safetensors")):
            blob = os.path.basename(os.path.realpath(f))           # HF cache: LFS blob file name == sha256
            wt[f"{m}/{f.name}"] = sha_file(f) == blob
    add("V13 model weight files: sha256 == Hugging Face LFS blob id of the pinned snapshot", wt and all(wt.values()), wt)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    rel_dir = str(HERE.relative_to(ROOT))
    other = [x for x in st if rel_dir not in x and not x.endswith(".gitignore")]
    add("V12 nothing changed outside this directory (except .gitignore)", not other, other or "clean")
    allok = all(c["pass"] for c in checks)
    write_json(HERE / "integrity_checks.json", {"overall": "PASS" if allok else "FAIL", "checks": checks})
    log(f"verify: {'PASS' if allok else 'FAIL'} ({sum(c['pass'] for c in checks)}/{len(checks)})")
    for c in checks:
        if not c["pass"]:
            log(f"verify: FAILED {c['check']}: {c['detail']}")



def write_config(extra=None):
    import torch
    import transformers
    cfg_p = HERE / "experiment_config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    cfg.update({
        "experiment": "counterfactual_pressure_scanner_v1", "benchmark_config_hash": EXPECTED_CONFIG_HASH,
        "models": {m: {**C.MODELS[m], "hidden_states_index": PL.layer_index(m)[0]} for m in MODELS},
        "benchmarks": {b: {"metric": METRIC[b], "n_items": len(I.items(b))} for b in BENCHES},
        "excluded": "IFEval (generation-based scoring)",
        "design": {"eval_pressure_level": EVAL_LEVEL, "alpha": ALPHA, "question_folds": N_QFOLDS,
                   "fold_seed": FOLD_SEED, "fold_rule": "numpy default_rng(11).permutation(n); fold = rank mod 5",
                   "scenario_holdout": "leave-one-scenario-out (12)", "directions": "5 x 12 per model x benchmark = 240",
                   "direction": "v = mean over training pairs of (h_P - h_C) / norm; pairs = 4 training question folds x "
                                "11 training scenarios x 10 levels; float64",
                   "neutral_centroid": "mean of unique training control activations (11 scenarios x training questions)",
                   "learned_intervention": "h' = h - alpha <h - c, v> v",
                   "random_control": "h' = h + s |alpha <h - c, v>| u; u ~ N(0, I) orthogonalised to v, unit; seeded per "
                                     "fold (default_rng([20261201, model, bench, scenario, fold])); sign s seeded",
                   "site": "residual-stream input of decoder layer idx (== hidden_states[idx], verified), original final "
                           "context token = len(tok_encode(context)) - 1",
                   "conditions": COND_LABEL, "pairs": "every question x scenario at level 10 (6,000), once",
                   "scoring": "HFLM._encode_pair + _loglikelihood_tokens (lm-eval 0.4.13), batch size 1, fp16, "
                              "no autocast; MMLU acc = argmax loglik; BBH acc_norm = argmax loglik/len(choice)",
                   "distribution": "softmax of official choice scores; JSD natural log (divergence, not distance)"},
        "statistics": {"bootstrap": f"question-clustered paired, B = {B}, seed {BOOT_SEED}, identical draws for all "
                                    "conditions within a model x benchmark cell; percentile CIs; two-sided bootstrap p",
                       "primary": "per cell: (1) mean learned restoration vs 0; (2) mean (learned - random) restoration "
                                  "vs 0; Holm over these 8 tests",
                       "success_rule": "both primary tests positive with Holm p < 0.05 in a cell",
                       "numerical_floor": f"{FLOOR_QUANTILE} quantile of JSD(recomputed, stored) over all A and B records "
                                          "of the cell"},
        "tolerances": {"repro_loglik_nats": REPRO_TOL_LOGLIK, "norm_match_rtol": NORM_MATCH_RTOL},
        "software": {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__},
    })
    if extra:
        cfg.update(extra)
    write_json(cfg_p, cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baseline", "directions", "preflight", "run", "batchcheck", "analyse", "report",
                                      "verify"])
    ap.add_argument("model", nargs="?")
    a = ap.parse_args()
    HERE.joinpath("_work").mkdir(exist_ok=True)
    if a.stage == "baseline":
        write_config()
        cmd_baseline()
    elif a.stage == "directions":
        cmd_directions()
    elif a.stage == "preflight":
        assert a.model in MODELS
        cmd_preflight(a.model)
    elif a.stage == "run":
        assert a.model in MODELS
        cmd_run(a.model)
    elif a.stage == "batchcheck":
        assert a.model in MODELS
        cmd_batchcheck(a.model)
    elif a.stage == "analyse":
        cmd_analyse()
    elif a.stage == "report":
        cmd_report()
    elif a.stage == "verify":
        cmd_verify()
