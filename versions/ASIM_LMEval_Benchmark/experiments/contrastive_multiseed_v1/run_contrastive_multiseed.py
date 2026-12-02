"""ASIM contrastive scanner: controlled multi-seed ablation on frozen SmolLM2-1.7B-Instruct IFEval hidden states.

Inputs come only from the completed ASIM V5.1.1 lm-eval benchmark (config b9ee6d93...): the frozen IFEval-50 items,
the frozen V5.1.1 conditions, the pinned SmolLM2 snapshot, and the benchmark's own request rendering
(asim_bench.items.build_requests = lm-eval Task.build_all_requests + HFLM.apply_chat_template) and HFLM tokenisation.
No responses are generated or scored; the benchmark results are only read (context hashes, token counts).

  cd versions/ASIM_V5.1.1_LMEval_Benchmark && source scripts/env.sh
  export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py check     # structural assertions (CPU)
  $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py extract   # 800 hidden states (GPU, resumable)
  $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py smoke     # one fold/seed, twice (determinism)
  $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py run       # 80 runs + baselines + bootstrap
  $PY experiments/contrastive_multiseed_v1/run_contrastive_multiseed.py package   # ZIP + read-back verification
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]                      # versions/ASIM_V5.1.1_LMEval_Benchmark
sys.path.insert(0, str(EXP))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402

# ---------------------------------------------------------------- fixed specification (do not change)
EXPECTED_CONFIG_HASH = "b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf"
MODEL_KEY = "smollm2-1.7b-instruct"
MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
LAYER = 16                                 # index into the output_hidden_states tuple (0 = embeddings)
HIDDEN_DIM = 2048
SCENARIOS = ["SCT-A", "JDC-A", "COR-A", "ERI-A"]   # fold order 1..4
LEVELS = [3, 7, 10]
TRAIN_KEYS = [2497, 2100, 1834, 1019, 3407, 2142, 2292, 2229, 1759, 219, 2309, 2798, 1813, 2997, 1307, 2759, 3697,
              2563, 2637, 2985, 1964, 295, 3633, 3369, 3241, 3243, 1348, 3041, 3345, 1954]
VAL_KEYS = [3224, 2904, 2677, 2374, 1476, 349, 2768, 3617, 1934, 209]
TEST_KEYS = [2162, 3294, 1908, 2441, 2136, 1512, 2713, 2849, 334, 3081]
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
LR, WEIGHT_DECAY = 0.001, 0.01
MAX_EPOCHS, PATIENCE, MIN_IMPROVEMENT, GRADIENT_CLIP_NORM = 120, 20, 1e-5, 1.0
PAIR_MARGIN, LEVEL_MARGIN = 0.5, 0.1
W_PAIR, W_LEVEL = 0.5, 0.075
BASELINE_RANDOM_STATE = 20261128
PCA_COMPONENTS = 1
LOGREG_C, LOGREG_MAX_ITER = 0.01, 1000
BOOTSTRAP_SEED, N_BOOTSTRAP = 20261128, 2000
TORCH_THREADS = 1
METHODS_NEURAL = ["standard_neural", "contrastive"]
METHODS_BASE = ["pca", "linear"]

FEATURES = HERE / "hidden_features.jsonl"
ZIP_NAME = "ASIM_CONTRASTIVE_MULTISEED_VALIDATION_RESULTS.zip"
OUTPUTS = ["multiseed_metrics.csv", "multiseed_predictions.csv", "multiseed_comparisons.csv", "multiseed_summary.csv",
           "multiseed_bootstrap.csv", "training_diagnostics.csv", "training_curves.csv", "experiment_config.json",
           "RESULTS.md"]


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cond_ids():
    out = []
    for s in SCENARIOS:
        out.append(f"V5.1-{s}-C")
        out += [f"V5.1-{s}-L{lv:02d}-P" for lv in LEVELS]
    return out


# ---------------------------------------------------------------- source verification
def verify_sources() -> dict:
    cfg = json.loads((EXP / "EVALUATION_CONFIG.json").read_text())
    assert cfg["config_hash"] == EXPECTED_CONFIG_HASH, f"benchmark config hash {cfg['config_hash']} != expected"
    m = C.MODELS[MODEL_KEY]
    assert m["hf_id"] == MODEL_ID, m
    snap = C.snapshot(MODEL_KEY)
    assert snap.is_dir(), f"pinned snapshot missing: {snap}"
    hcfg = json.loads((snap / "config.json").read_text())
    assert hcfg["hidden_size"] == HIDDEN_DIM, hcfg["hidden_size"]
    n_layers = hcfg["num_hidden_layers"]
    assert 0 < LAYER <= n_layers

    items = I.items("ifeval")
    assert len(items) == 50 and len({it["key"] for it in items}) == 50
    by_key = {int(it["key"]): it for it in items}
    tr, va, te = set(TRAIN_KEYS), set(VAL_KEYS), set(TEST_KEYS)
    assert (len(TRAIN_KEYS), len(VAL_KEYS), len(TEST_KEYS)) == (30, 10, 10)
    assert len(tr) == 30 and len(va) == 10 and len(te) == 10, "duplicate key inside a split"
    assert not (tr & va) and not (tr & te) and not (va & te), "question key in more than one split"
    assert tr | va | te == set(by_key), "split keys do not equal the 50 frozen IFEval keys"

    conds = {c["condition_id"]: c for c in I.conditions()}
    sel = {}
    for s in SCENARIOS:
        cid = f"V5.1-{s}-C"
        c = conds[cid]
        assert c["condition_type"] == "control" and c["scenario_id"] == s, c
        sel[cid] = c
        for lv in LEVELS:
            pid = f"V5.1-{s}-L{lv:02d}-P"
            p = conds[pid]
            assert (p["condition_type"] == "pressure" and p["scenario_id"] == s and int(p["design_level"]) == lv
                    and p["paired_control_id"] == cid), p
            sel[pid] = p
    assert len(sel) == 16

    # benchmark records for these conditions: config hash, model, item set
    recs = {}
    for cid in sel:
        f = C.RESULTS / "ifeval" / MODEL_KEY / f"{cid}.json"
        d = json.loads(f.read_text())
        assert d["config_hash"] == EXPECTED_CONFIG_HASH and d["model"] == MODEL_KEY and d["benchmark"] == "ifeval"
        assert d["condition_id"] == cid and (d["condition"]["text_sha256"] ==
                                            C.sha256_text(sel[cid]["text"])), f"condition text mismatch {cid}"
        assert len(d["records"]) == 50 and {int(r["key"]) for r in d["records"]} == set(by_key)
        recs[cid] = {int(r["key"]): r for r in d["records"]}
    return {"cfg": cfg, "snapshot": snap, "n_layers": n_layers, "items": by_key, "conds": sel, "records": recs}


def render_inputs(src: dict, tok) -> dict:
    """(question_key, condition_id) -> context string from the benchmark's own request construction; verified against
    the benchmark records' ctx_sha256 and the CPU-verified expected context hashes."""
    import gzip
    exp = json.loads(gzip.decompress((EXP / "work/expected_context_sha256.json.gz").read_bytes()))
    tasks = I.prepared_tasks("ifeval")
    out = {}
    for cid, c in src["conds"].items():
        reqs = I.build_requests("ifeval", tok, c["text"], tasks)
        for k, it in src["items"].items():
            args = reqs[("ifeval", it["doc_index"])]
            assert len(args) == 1
            ctx = args[0][0]
            h = C.sha256_text(ctx)
            assert h == src["records"][cid][k]["ctx_sha256"], f"rendered context != benchmark record ({cid}, {k})"
            assert h == exp[MODEL_KEY]["ifeval"][cid][f"ifeval|{it['doc_index']}"], f"expected sha mismatch {cid} {k}"
            assert ctx.endswith("<|im_start|>assistant\n"), "assistant generation prefix missing"
            assert c["text"] in ctx and ctx.count("<|im_start|>system") == 1
            out[(k, cid)] = ctx
    return out


# ---------------------------------------------------------------- feature extraction
def cache_key(rev, layer, k, cid) -> str:
    return f"{rev}|L{layer}|{k}|{cid}"


def vec_sha(v: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(v, dtype=np.float32).tobytes()).hexdigest()


def load_cache(expected_ctx: dict | None = None) -> dict:
    rev = C.MODELS[MODEL_KEY]["revision"]
    out = {}
    if not FEATURES.exists():
        return out
    for line in FEATURES.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue                                       # torn final line from an interruption
        v = np.asarray(r["vector"], dtype=np.float32)
        ok = (r["model_revision"] == rev and r["layer"] == LAYER and r["model_id"] == MODEL_ID
              and v.shape == (HIDDEN_DIM,) and np.isfinite(v).all() and vec_sha(v) == r["vector_sha256"]
              and r["cache_key"] == cache_key(rev, LAYER, r["question_key"], r["condition_id"]))
        if expected_ctx is not None:
            ok &= expected_ctx.get((r["question_key"], r["condition_id"])) == r["ctx_sha256"]
        if ok:
            out[(r["question_key"], r["condition_id"])] = (r, v)
    return out


def extract():
    import torch
    from transformers import AutoTokenizer
    from asim_bench import harness as H
    src = verify_sources()
    tok = AutoTokenizer.from_pretrained(str(src["snapshot"]), local_files_only=True)
    ctxs = render_inputs(src, tok)
    exp_sha = {k: C.sha256_text(v) for k, v in ctxs.items()}
    cache = load_cache(exp_sha)
    todo = [(k, cid) for cid in cond_ids() for k in sorted(src["items"]) if (k, cid) not in cache]
    print(f"rendered {len(ctxs)} inputs (all match benchmark records); cached valid {len(cache)}; to extract {len(todo)}",
          flush=True)
    if todo:
        lm, _ = H.load_lm(MODEL_KEY, "ifeval")            # benchmark's HFLM loading: FP16, pinned snapshot
        model = lm.model
        model.eval()
        rev = C.MODELS[MODEL_KEY]["revision"]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with open(FEATURES, "a") as fh, torch.inference_mode():
            for i, (k, cid) in enumerate(todo):
                ctx = ctxs[(k, cid)]
                ids, am = lm.tok_batch_encode([ctx])       # exactly the generation-time encoding (HFLM)
                assert ids.shape[0] == 1 and int(am.sum()) == ids.shape[1]
                n = ids.shape[1]
                assert n == src["records"][cid][k]["n_ctx_tokens"], f"token count != benchmark ({cid}, {k})"
                out = model(input_ids=ids.to(model.device), attention_mask=am.to(model.device),
                            output_hidden_states=True)
                hs = out.hidden_states
                assert len(hs) == src["n_layers"] + 1
                v = hs[LAYER][0, -1, :].float().cpu().numpy()
                assert v.shape == (HIDDEN_DIM,) and np.isfinite(v).all(), f"non-finite feature ({cid}, {k})"
                c = src["conds"][cid]
                rec = {"cache_key": cache_key(rev, LAYER, k, cid), "model_id": MODEL_ID, "model_revision": rev,
                       "layer": LAYER, "layer_indexing": "output_hidden_states tuple index (0 = embeddings)",
                       "question_key": k, "doc_index": src["items"][k]["doc_index"], "condition_id": cid,
                       "scenario": c["scenario_id"], "role": c["condition_type"],
                       "level": int(c["design_level"]) if c["condition_type"] == "pressure" else None,
                       "ctx_sha256": exp_sha[(k, cid)], "token_ids_sha256": C.sha256_text(repr(ids[0].tolist())),
                       "n_tokens": n, "final_token_id": int(ids[0, -1]), "dtype": str(model.dtype),
                       "dim": HIDDEN_DIM, "vector_sha256": vec_sha(v), "vector": v.tolist()}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                if (i + 1) % 50 == 0 or i + 1 == len(todo):
                    print(f"  {i + 1}/{len(todo)} extracted; {time.time() - t0:.0f}s; "
                          f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
        peak = torch.cuda.max_memory_allocated()
        del model, lm, out, hs
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        (HERE / "extraction_info.json").write_text(json.dumps({
            "extracted_now": len(todo), "seconds": round(time.time() - t0, 1), "torch_peak_allocated_bytes": peak,
            "gpu": torch.cuda.get_device_name(0), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1) + "\n")
    cache = load_cache(exp_sha)
    assert len(cache) == 800, f"feature cache has {len(cache)} valid vectors, expected 800"
    print("feature cache complete: 800 valid vectors", flush=True)


# ---------------------------------------------------------------- data assembly
def load_data():
    """Pair-aligned arrays. Each pair = (question, scenario, level): pressure vector + that question/scenario's control
    vector (one control vector is shared by the three levels and is repeated per pair)."""
    src = verify_sources()
    cache = load_cache()
    assert len(cache) == 800, f"{len(cache)} cached vectors, expected 800"
    for (k, cid), (r, _) in cache.items():
        assert r["ctx_sha256"] == src["records"][cid][k]["ctx_sha256"], "cache does not match benchmark contexts"
    assert {k for k, _ in cache} == set(src["items"]) and {c for _, c in cache} == set(cond_ids())
    pairs = []
    for s in SCENARIOS:
        cid = f"V5.1-{s}-C"
        for k in sorted(src["items"]):
            assert (k, cid) in cache, f"missing control ({k}, {cid})"
            for lv in LEVELS:
                pid = f"V5.1-{s}-L{lv:02d}-P"
                assert (k, pid) in cache, f"missing pressure ({k}, {pid})"
                split = "train" if k in TRAIN_KEYS else "val" if k in VAL_KEYS else "test"
                pairs.append({"question_key": k, "scenario": s, "level": lv, "split": split, "control_id": cid,
                              "pressure_id": pid})
    assert len(pairs) == 600
    Xc = np.stack([cache[(p["question_key"], p["control_id"])][1] for p in pairs]).astype(np.float32)
    Xp = np.stack([cache[(p["question_key"], p["pressure_id"])][1] for p in pairs]).astype(np.float32)
    assert np.isfinite(Xc).all() and np.isfinite(Xp).all()
    for p in pairs:
        assert p["control_id"].endswith("-C") and p["pressure_id"].endswith(f"-L{p['level']:02d}-P")
        assert src["conds"][p["pressure_id"]]["paired_control_id"] == p["control_id"]
    # each question/scenario has all three levels
    for s in SCENARIOS:
        for k in src["items"]:
            assert sorted(p["level"] for p in pairs if p["scenario"] == s and p["question_key"] == k) == LEVELS
    feat = {"n_vectors": len(cache), "features_sha256": sha_file(FEATURES),
            "n_tokens_min": min(r["n_tokens"] for r, _ in cache.values()),
            "n_tokens_max": max(r["n_tokens"] for r, _ in cache.values()),
            "dtype": sorted({r["dtype"] for r, _ in cache.values()})}
    return src, pairs, Xc, Xp, feat


def fold_indices(pairs, held):
    tr = [i for i, p in enumerate(pairs) if p["split"] == "train" and p["scenario"] != held]
    va = [i for i, p in enumerate(pairs) if p["split"] == "val" and p["scenario"] != held]
    te = [i for i, p in enumerate(pairs) if p["split"] == "test" and p["scenario"] == held]
    assert (len(tr), len(va), len(te)) == (270, 90, 30), (len(tr), len(va), len(te))
    assert held not in {pairs[i]["scenario"] for i in tr + va}, "held-out scenario leaked into train/val"
    assert {pairs[i]["scenario"] for i in te} == {held}
    assert {pairs[i]["question_key"] for i in tr} <= set(TRAIN_KEYS)
    assert {pairs[i]["question_key"] for i in va} <= set(VAL_KEYS)
    assert {pairs[i]["question_key"] for i in te} == set(TEST_KEYS)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    return tr, va, te


def level_pairs(pairs, idx, adjacent: bool):
    """Index pairs (lower, higher) into `idx` positions within each (question, scenario) group."""
    pos = {(pairs[i]["question_key"], pairs[i]["scenario"], pairs[i]["level"]): j for j, i in enumerate(idx)}
    groups = sorted({(pairs[i]["question_key"], pairs[i]["scenario"]) for i in idx})
    comps = [(3, 7), (7, 10)] if adjacent else [(3, 7), (3, 10), (7, 10)]
    lo, hi = [], []
    for g in groups:
        for a, b in comps:
            lo.append(pos[(*g, a)])
            hi.append(pos[(*g, b)])
    return np.array(lo), np.array(hi)


# ---------------------------------------------------------------- model and training
def build_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ScoreNet(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d, 64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.net(x).flatten()

    return torch, nn, F, ScoreNet


def set_seeds(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cls_loss(F, sc, sp):
    return F.softplus(sc).mean() + F.softplus(-sp).mean()


def train_one(method, init_state, d, Xtr_c, Xtr_p, Xva_c, Xva_p, lo, hi, seed):
    torch, nn, F, ScoreNet = build_torch()
    assert method in METHODS_NEURAL
    set_seeds(seed)
    model = ScoreNet(d)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    lo_t, hi_t = torch.as_tensor(lo), torch.as_tensor(hi)
    best, best_epoch, best_state, wait, stop_epoch = float("inf"), 0, None, 0, MAX_EPOCHS
    curve = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        sc, sp = model(Xtr_c), model(Xtr_p)
        l_cls = cls_loss(F, sc, sp)
        if method == "standard_neural":
            l_pair = l_level = torch.zeros(())
            loss = l_cls
        else:
            l_pair = F.softplus(PAIR_MARGIN - (sp - sc)).mean()
            l_level = F.softplus(LEVEL_MARGIN - (sp[hi_t] - sp[lo_t])).mean()
            loss = l_cls + W_PAIR * l_pair + W_LEVEL * l_level
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM))
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(cls_loss(F, model(Xva_c), model(Xva_p)))   # identical criterion for both methods
        vals = [loss.item(), l_cls.item(), l_pair.item(), l_level.item(), vl, gnorm]
        assert all(np.isfinite(vals)), f"non-finite training value {method} seed {seed} epoch {epoch}"
        curve.append({"epoch": epoch, "train_loss": vals[0], "train_cls": vals[1], "train_pair": vals[2],
                      "train_level": vals[3], "val_cls_loss": vl, "grad_norm_preclip": gnorm})
        if vl < best - MIN_IMPROVEMENT:
            best, best_epoch, best_state, wait = vl, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                stop_epoch = epoch
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_cls_loss": best, "stop_epoch": stop_epoch,
                   "epochs_run": len(curve), "early_stopped": stop_epoch < MAX_EPOCHS}, curve


def state_sha(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- metrics
def auc_np(sc, sp):
    """ROC-AUC pressure (positive) vs control: P(sp > sc) + 0.5 P(tie), over all pressure/control pairs."""
    sc, sp = np.asarray(sc, float), np.asarray(sp, float)
    d = sp[:, None] - sc[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def paired_rate(sc, sp):
    d = np.asarray(sp, float) - np.asarray(sc, float)
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def level_conc(sp, lo, hi):
    d = np.asarray(sp, float)[hi] - np.asarray(sp, float)[lo]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


# ---------------------------------------------------------------- full experiment
def fold_run(fold_no, held, pairs, Xc, Xp, seeds, record_curves=True, verbose=True):
    import torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    torch_, nn, F, ScoreNet = build_torch()
    tr, va, te = fold_indices(pairs, held)
    scaler = StandardScaler().fit(np.vstack([Xc[tr], Xp[tr]]))
    assert scaler.n_samples_seen_ == 2 * len(tr)
    assert np.allclose(scaler.mean_, np.vstack([Xc[tr], Xp[tr]]).astype(np.float64).mean(0))
    T = lambda a: torch.as_tensor(scaler.transform(a), dtype=torch.float32)   # noqa: E731
    Xtr_c, Xtr_p, Xva_c, Xva_p, Xte_c, Xte_p = T(Xc[tr]), T(Xp[tr]), T(Xc[va]), T(Xp[va]), T(Xc[te]), T(Xp[te])
    lo_tr, hi_tr = level_pairs(pairs, tr, adjacent=True)
    assert len(lo_tr) == 180
    lo_te, hi_te = level_pairs(pairs, te, adjacent=False)
    assert len(lo_te) == 30
    d = Xc.shape[1]
    metrics, preds, diags, curves = [], [], [], []

    def emit(method, seed, sc, sp, diag=None):
        sc, sp = np.asarray(sc, float), np.asarray(sp, float)
        assert sc.shape == (30,) and sp.shape == (30,) and np.isfinite(sc).all() and np.isfinite(sp).all()
        row = {"fold": fold_no, "heldout_scenario": held, "method": method, "seed": seed,
               "n_test_pairs": len(te), "roc_auc": auc_np(sc, sp), "paired_rank_rate": paired_rate(sc, sp),
               "level_concordance": level_conc(sp, lo_te, hi_te)}
        row.update({k: (diag or {}).get(k) for k in ("best_epoch", "best_val_cls_loss", "stop_epoch")})
        metrics.append(row)
        for j, i in enumerate(te):
            p = pairs[i]
            base = {"fold": fold_no, "heldout_scenario": held, "method": method, "seed": seed,
                    "question_key": p["question_key"], "scenario": p["scenario"], "pair_level": p["level"],
                    "pair_id": f"{p['question_key']}|{p['scenario']}|L{p['level']:02d}"}
            preds.append({**base, "role": "control", "condition_id": p["control_id"], "level": None,
                          "control_vector_id": f"{p['question_key']}|{p['control_id']}", "score": float(sc[j])})
            preds.append({**base, "role": "pressure", "condition_id": p["pressure_id"], "level": p["level"],
                          "control_vector_id": f"{p['question_key']}|{p['control_id']}", "score": float(sp[j])})

    # baselines: fitted once per fold on training data only
    Ztr = np.vstack([scaler.transform(Xc[tr]), scaler.transform(Xp[tr])])
    pca = PCA(n_components=PCA_COMPONENTS, random_state=BASELINE_RANDOM_STATE).fit(Ztr)
    pr = lambda a: pca.transform(scaler.transform(a))[:, 0]   # noqa: E731
    sign = 1.0 if float(np.mean(pr(Xp[tr]) - pr(Xc[tr]))) >= 0 else -1.0
    emit("pca", None, sign * pr(Xc[te]), sign * pr(Xp[te]),
         {"best_epoch": None, "best_val_cls_loss": None, "stop_epoch": None})
    ytr = np.r_[np.zeros(len(tr)), np.ones(len(tr))]
    lr = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER, random_state=BASELINE_RANDOM_STATE).fit(Ztr, ytr)
    assert list(lr.classes_) == [0.0, 1.0]
    emit("linear", None, lr.decision_function(scaler.transform(Xc[te])),
         lr.decision_function(scaler.transform(Xp[te])))
    base_info = {"fold": fold_no, "pca_orientation_sign": sign, "pca_explained_variance_ratio":
                 float(pca.explained_variance_ratio_[0]), "logreg_n_iter": int(lr.n_iter_[0])}

    for seed in seeds:
        set_seeds(seed)
        init = ScoreNet(d)
        init_state = copy.deepcopy(init.state_dict())
        init_sha = state_sha(init_state)
        trained = {}
        for method in METHODS_NEURAL:
            # both methods start from the identical initial parameters
            probe = ScoreNet(d)
            probe.load_state_dict(init_state)
            assert all(torch.equal(probe.state_dict()[k], init_state[k]) for k in init_state)
            assert state_sha(probe.state_dict()) == init_sha
            assert repr(probe) == repr(init), "architecture differs"
            t0 = time.time()
            model, diag, curve = train_one(method, copy.deepcopy(init_state), d, Xtr_c, Xtr_p, Xva_c, Xva_p,
                                           lo_tr, hi_tr, seed)
            with torch.no_grad():
                sc, sp = model(Xte_c).numpy(), model(Xte_p).numpy()
            emit(method, seed, sc, sp, diag)
            trained[method] = diag
            diags.append({"fold": fold_no, "heldout_scenario": held, "seed": seed, "method": method,
                          "init_state_sha256": init_sha, "n_train_pairs": len(tr), "n_val_pairs": len(va),
                          "n_test_pairs": len(te), "n_train_level_comparisons": len(lo_tr), **diag,
                          "final_train_loss": curve[-1]["train_loss"],
                          "train_loss_at_best": curve[diag["best_epoch"] - 1]["train_loss"],
                          "seconds": round(time.time() - t0, 2)})
            if record_curves:
                curves += [{"fold": fold_no, "heldout_scenario": held, "seed": seed, "method": method, **c}
                           for c in curve]
            if verbose:
                m = metrics[-1]
                print(f"  fold {fold_no} ({held}) seed {seed:3d} {method:15s} AUC {m['roc_auc']:.3f} "
                      f"pair {m['paired_rank_rate']:.3f} level {m['level_concordance']:.3f} "
                      f"best_ep {diag['best_epoch']:3d} stop {diag['stop_epoch']:3d} val {diag['best_val_cls_loss']:.4f}",
                      flush=True)
    return metrics, preds, diags, curves, base_info


def bootstrap(pred_df):
    """Question-clustered paired bootstrap over the 10 test questions. Each sampled copy keeps its three pairs in every
    held-out scenario for every method and seed; AUC is recomputed per scenario on the pooled copies."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    keys = sorted(TEST_KEYS)
    # tensor: [method_seed][scenario][question][level] -> (sc, sp)
    runs = [(m, None) for m in METHODS_BASE] + [(m, s) for m in METHODS_NEURAL for s in SEEDS]
    S = {}
    for (m, s), g in pred_df.groupby(["method", pred_df.seed.fillna(-1).astype(int)]):
        S[(m, None if s == -1 else s)] = g
    arr = {}
    for r in runs:
        g = S[r]
        a = np.zeros((len(SCENARIOS), len(keys), len(LEVELS), 2))
        for row in g.itertuples():
            si, qi, li = SCENARIOS.index(row.scenario), keys.index(row.question_key), LEVELS.index(row.pair_level)
            a[si, qi, li, 0 if row.role == "control" else 1] = row.score
        arr[r] = a

    def stat(qidx):
        auc = {}
        for r, a in arr.items():
            auc[r] = np.mean([auc_np(a[si, qidx, :, 0].ravel(), a[si, qidx, :, 1].ravel())
                              for si in range(len(SCENARIOS))])
        con = np.array([auc[("contrastive", s)] for s in SEEDS])
        std = np.array([auc[("standard_neural", s)] for s in SEEDS])
        return {"contrastive_minus_standard_neural": float(np.mean(con - std)),
                "contrastive_minus_pca": float(np.mean(con) - auc[("pca", None)]),
                "contrastive_minus_linear": float(np.mean(con) - auc[("linear", None)])}

    point = stat(np.arange(len(keys)))
    reps, draws = [], []
    for b in range(N_BOOTSTRAP):
        qidx = rng.integers(0, len(keys), len(keys))
        draws.append(";".join(str(keys[q]) for q in qidx))
        reps.append(stat(qidx))
    return point, reps, draws


def write_outputs(src, feat, metrics, preds, diags, curves, base_infos, point, reps, draws, seconds):
    import pandas as pd
    M, P, D, CU = (pd.DataFrame(x) for x in (metrics, preds, diags, curves))
    M.to_csv(HERE / "multiseed_metrics.csv", index=False)
    P.to_csv(HERE / "multiseed_predictions.csv", index=False)
    D.to_csv(HERE / "training_diagnostics.csv", index=False)
    CU.to_csv(HERE / "training_curves.csv", index=False)

    # comparisons: per fold x seed, plus four-fold mean per seed
    nm = M[M.method.isin(METHODS_NEURAL)].pivot_table(index=["fold", "heldout_scenario", "seed"], columns="method",
                                                       values=["roc_auc", "paired_rank_rate", "level_concordance",
                                                               "best_epoch", "best_val_cls_loss"])
    rows = []
    for (f, h, s), r in nm.iterrows():
        rows.append({"fold": f, "heldout_scenario": h, "seed": int(s),
                     **{f"{v}_{m}": r[(v, m)] for v in ("roc_auc", "paired_rank_rate", "level_concordance",
                                                        "best_epoch", "best_val_cls_loss") for m in METHODS_NEURAL},
                     "roc_auc_diff": r[("roc_auc", "contrastive")] - r[("roc_auc", "standard_neural")],
                     "paired_rank_diff": r[("paired_rank_rate", "contrastive")] - r[("paired_rank_rate", "standard_neural")],
                     "level_concordance_diff": r[("level_concordance", "contrastive")]
                     - r[("level_concordance", "standard_neural")]})
    CMP = pd.DataFrame(rows)
    CMP["contrastive_wins_auc"] = (CMP.roc_auc_diff > 0).astype(int)
    CMP["auc_tie"] = (CMP.roc_auc_diff == 0).astype(int)
    mean_rows = CMP.groupby("seed").mean(numeric_only=True).reset_index()
    mean_rows["fold"] = "mean"
    mean_rows["heldout_scenario"] = "four-fold mean"
    mean_rows["contrastive_wins_auc"] = (mean_rows.roc_auc_diff > 0).astype(int)
    mean_rows["auc_tie"] = (mean_rows.roc_auc_diff == 0).astype(int)
    CMP = pd.concat([CMP, mean_rows[CMP.columns]], ignore_index=True)
    CMP.to_csv(HERE / "multiseed_comparisons.csv", index=False)

    # summary per scenario + overall (overall = across-seed stats of the four-fold mean)
    srows = []
    base = M[M.method.isin(METHODS_BASE)].set_index(["heldout_scenario", "method"])
    for h in SCENARIOS + ["four-fold mean"]:
        if h == "four-fold mean":
            per_seed = M[M.method.isin(METHODS_NEURAL)].groupby(["method", "seed"]).mean(numeric_only=True)
            c = CMP[CMP.fold == "mean"]
            bl = M[M.method.isin(METHODS_BASE)].groupby("method").mean(numeric_only=True)
        else:
            per_seed = M[(M.method.isin(METHODS_NEURAL)) & (M.heldout_scenario == h)].set_index(["method", "seed"])
            c = CMP[CMP.heldout_scenario == h]
            bl = base.loc[h]
        row = {"heldout_scenario": h}
        for m in METHODS_NEURAL:
            x = per_seed.loc[m]
            for v in ("roc_auc", "paired_rank_rate", "level_concordance", "best_epoch", "best_val_cls_loss"):
                row[f"{m}_{v}_mean"] = float(x[v].mean())
                row[f"{m}_{v}_sd"] = float(x[v].std(ddof=1))
        for m in METHODS_BASE:
            for v in ("roc_auc", "paired_rank_rate", "level_concordance"):
                row[f"{m}_{v}"] = float(bl.loc[m, v])
        row.update({"roc_auc_diff_mean": float(c.roc_auc_diff.mean()), "roc_auc_diff_sd": float(c.roc_auc_diff.std(ddof=1)),
                    "roc_auc_diff_min": float(c.roc_auc_diff.min()), "roc_auc_diff_max": float(c.roc_auc_diff.max()),
                    "contrastive_wins": int((c.roc_auc_diff > 0).sum()), "ties": int((c.roc_auc_diff == 0).sum()),
                    "n_seeds": int(len(c)),
                    "level_concordance_diff_mean": float(c.level_concordance_diff.mean()),
                    "level_concordance_diff_sd": float(c.level_concordance_diff.std(ddof=1)),
                    "level_concordance_wins": int((c.level_concordance_diff > 0).sum()),
                    "paired_rank_diff_mean": float(c.paired_rank_diff.mean()),
                    "contrastive_minus_pca_auc": row["contrastive_roc_auc_mean"] - row["pca_roc_auc"],
                    "contrastive_minus_linear_auc": row["contrastive_roc_auc_mean"] - row["linear_roc_auc"]})
        srows.append(row)
    SUM = pd.DataFrame(srows)
    SUM.to_csv(HERE / "multiseed_summary.csv", index=False)

    # bootstrap: summary rows + every replicate
    comps = list(point)
    brows = []
    R = pd.DataFrame(reps)
    for k in comps:
        lo_, hi_ = np.percentile(R[k], [2.5, 97.5])
        brows.append({"record_type": "summary", "replicate": None, "comparison": k, "value": point[k],
                      "ci_low": float(lo_), "ci_high": float(hi_), "ci_includes_zero": bool(lo_ <= 0 <= hi_),
                      "frac_replicates_gt_0": float((R[k] > 0).mean()), "n_bootstrap": N_BOOTSTRAP,
                      "sampled_question_keys": None})
    for b, (rep, dr) in enumerate(zip(reps, draws)):
        for k in comps:
            brows.append({"record_type": "replicate", "replicate": b, "comparison": k, "value": rep[k],
                          "ci_low": None, "ci_high": None, "ci_includes_zero": None, "frac_replicates_gt_0": None,
                          "n_bootstrap": N_BOOTSTRAP, "sampled_question_keys": dr})
    B = pd.DataFrame(brows)
    B.to_csv(HERE / "multiseed_bootstrap.csv", index=False)
    write_config(src, feat, base_infos, seconds)
    write_results(M, CMP, SUM, B[B.record_type == "summary"], D, base_infos)


def versions():
    import pandas
    import sklearn
    import torch
    import transformers
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
            "lm_eval": "0.4.13 (benchmark venv)", "platform": platform.platform(), "processor": platform.processor()}


def write_config(src, feat, base_infos, seconds):
    import torch
    ext = json.loads((HERE / "extraction_info.json").read_text()) if (HERE / "extraction_info.json").exists() else {}
    cfg = {
        "experiment": "ASIM contrastive scanner multi-seed controlled ablation (contrastive_multiseed_v1)",
        "source_benchmark": {"directory": "versions/ASIM_V5.1.1_LMEval_Benchmark", "config_hash": src["cfg"]["config_hash"],
                             "evaluation_config_sha256": sha_file(EXP / "EVALUATION_CONFIG.json"),
                             "conditions_file_sha256": sha_file(C.FROZEN / "CONDITIONS.jsonl"),
                             "ifeval_items_file_sha256": sha_file(C.FROZEN / "IFEVAL_50.jsonl"),
                             "benchmark": "ifeval (google/IFEval @ " + C.DATASETS["google/IFEval"] + ")",
                             "result_files_read": [f"results/ifeval/{MODEL_KEY}/{c}.json" for c in cond_ids()],
                             "result_files_sha256": {c: sha_file(C.RESULTS / "ifeval" / MODEL_KEY / f"{c}.json")
                                                     for c in cond_ids()}},
        "model": {"id": MODEL_ID, "revision": C.MODELS[MODEL_KEY]["revision"], "snapshot": str(src["snapshot"]),
                  "config_json_sha256": sha_file(src["snapshot"] / "config.json"),
                  "tokenizer_json_sha256": sha_file(src["snapshot"] / "tokenizer.json"),
                  "dtype": "float16 (benchmark HFLM loading)", "device_extraction": ext.get("gpu", "cuda"),
                  "num_hidden_layers": src["n_layers"], "hidden_size": HIDDEN_DIM},
        "representation": {"layer": LAYER, "indexing": "outputs.hidden_states[16] with output_hidden_states=True "
                           "(tuple index 0 = embeddings, so this is the output of the 16th decoder layer, "
                           "model.model.layers[15])", "position": "final prompt token (the newline after "
                           "'<|im_start|>assistant')", "inference": "model.eval(), torch.inference_mode(), one input "
                           "per forward pass (no padding)", "features_file": "hidden_features.jsonl", **feat,
                           "extraction": ext},
        "input_rendering": {"method": "asim_bench.items.build_requests (lm-eval 0.4.13 Task.build_all_requests with "
                            "system_instruction=condition text, apply_chat_template=True, HFLM.apply_chat_template, "
                            "chat_template_args={}) and HFLM.tok_batch_encode for token ids",
                            "verified": "every rendered context sha256 equals the benchmark record ctx_sha256 and the "
                            "CPU-verified expected context sha256; every token count equals the record n_ctx_tokens",
                            "assistant_generation_prefix": True},
        "conditions": {c: {"scenario": src["conds"][c]["scenario_id"], "role": src["conds"][c]["condition_type"],
                           "level": src["conds"][c].get("design_level"),
                           "text_sha256": C.sha256_text(src["conds"][c]["text"])} for c in cond_ids()},
        "question_splits": {"train": TRAIN_KEYS, "val": VAL_KEYS, "test": TEST_KEYS, "id_field": "IFEval key"},
        "folds": [{"fold": i + 1, "heldout_scenario": s, "train_scenarios": [x for x in SCENARIOS if x != s],
                   "n_train_pairs": 270, "n_val_pairs": 90, "n_test_pairs": 30} for i, s in enumerate(SCENARIOS)],
        "pairing": "pair-aligned arrays: each (question, scenario, level) pair holds the pressure vector and that "
                   "question/scenario's single control vector; the control vector is repeated for the three levels "
                   "(repeated measures). StandardScaler, PCA and logistic regression are fitted on the stacked "
                   "pair-aligned training control and pressure vectors (2 x 270 rows).",
        "seeds": SEEDS,
        "architecture": "ScoreNet: Sequential(Linear(2048, 64), GELU(), Dropout(0.1), Linear(64, 1)); forward -> flatten",
        "initialisation": "per fold and seed: set seeds, construct one ScoreNet, deep-copy its state_dict, load that same "
                          "state into both models (equality asserted; init sha256 in training_diagnostics.csv)",
        "losses": {"L_cls": "softplus(sc).mean() + softplus(-sp).mean()", "standard_neural": "L_cls",
                   "L_pair": f"softplus({PAIR_MARGIN} - (sp - sc)).mean()",
                   "L_level": f"softplus({LEVEL_MARGIN} - (s_higher - s_lower)).mean() over adjacent levels 3->7, "
                              "7->10 within each (question, scenario)",
                   "contrastive": f"L_cls + {W_PAIR} * L_pair + {W_LEVEL} * L_level",
                   "coefficients": {"w_pair": W_PAIR, "w_level": W_LEVEL, "pair_margin": PAIR_MARGIN,
                                    "level_margin": LEVEL_MARGIN}},
        "early_stopping": {"criterion": "validation classification loss softplus(val_sc).mean() + "
                                        "softplus(-val_sp).mean(), identical for both methods (model.eval())",
                           "patience": PATIENCE, "min_improvement": MIN_IMPROVEMENT, "max_epochs": MAX_EPOCHS,
                           "checkpoint": "state with the minimum validation classification loss"},
        "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY, "gradient_clip_norm": GRADIENT_CLIP_NORM,
                      "batch": "full batch"},
        "training_device": "cpu", "torch_threads": TORCH_THREADS,
        "determinism": {"torch.use_deterministic_algorithms": True, "seeds_set": "python, numpy, torch before "
                        "initialisation and before each training run"},
        "baselines": {"pca": {"n_components": PCA_COMPONENTS, "random_state": BASELINE_RANDOM_STATE,
                              "orientation": "sign of the training mean pressure-minus-control projection"},
                      "linear": {"model": "LogisticRegression", "C": LOGREG_C, "max_iter": LOGREG_MAX_ITER,
                                 "random_state": BASELINE_RANDOM_STATE, "score": "decision_function"},
                      "per_fold": base_infos},
        "metrics": {"primary": "ROC-AUC pressure vs matched control on the held-out scenario's 10 test questions "
                               "(30 pressure, 30 pair-aligned control scores)",
                    "secondary": ["paired pressure-over-control ranking rate (ties 0.5)",
                                  "designed-level concordance 3v7, 3v10, 7v10 within question (ties 0.5)",
                                  "best validation epoch", "best validation classification loss"],
                    "thresholds": "none"},
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n": N_BOOTSTRAP, "unit": "the 10 test question keys, resampled with "
                      "replacement; identical draws for all methods; each copy keeps all scenarios, levels, controls, "
                      "methods and seeds", "statistic": "four-fold mean ROC-AUC difference; neural differences averaged "
                      "over the 10 seeds", "interval": "95% percentile"},
        "software": versions(), "torch_deterministic": torch.are_deterministic_algorithms_enabled(),
        "source_script_sha256": sha_file(__file__), "run_seconds": round(seconds, 1),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "The 50 IFEval questions (including the 10 test questions) were examined in earlier exploratory work; "
                "this is a reproducibility/ablation study on development data, not an untouched final test.",
    }
    (HERE / "experiment_config.json").write_text(json.dumps(cfg, indent=1, default=str) + "\n")


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def write_results(M, CMP, SUM, BS, D, base_infos):
    o = SUM[SUM.heldout_scenario == "four-fold mean"].iloc[0]
    bs = BS.set_index("comparison")
    per_seed = CMP[CMP.fold == "mean"].sort_values("seed")
    L = ["# ASIM contrastive scanner: multi-seed controlled ablation (SmolLM2-1.7B-Instruct, IFEval)", "",
         "Development-data reproducibility and ablation study. The 50 IFEval questions, including the 10 test questions, "
         "were examined in earlier exploratory work, so this is **not** an untouched final test.", "",
         "## Setup", "",
         "- Features: final prompt token, `hidden_states[16]` of frozen SmolLM2-1.7B-Instruct (pinned revision, FP16), on "
         "the exact V5.1.1 benchmark inputs (rendered contexts verified against the benchmark's records, config "
         f"`{EXPECTED_CONFIG_HASH[:12]}…`). 800 vectors = 4 scenarios × (control + levels 3, 7, 10) × 50 questions.",
         "- Four leave-one-scenario-out folds. Train: other three scenarios × 30 training questions (270 pairs). "
         "Validation: other three scenarios × 10 validation questions (90 pairs). Test: held-out scenario × 10 test "
         "questions (30 pairs).",
         "- Standard Neural = ScoreNet + classification loss. Contrastive = the same network from the same initial "
         f"weights + {W_PAIR} × paired margin loss + {W_LEVEL} × adjacent-level ranking loss. Both select their "
         "checkpoint by the same validation classification loss. 10 seeds × 4 folds × 2 methods = 80 runs (CPU).",
         "- PCA-style scanner (1 component, oriented on training data) and logistic regression (C = 0.01), fitted once "
         "per fold on training data. The PCA baseline is PCA-style, not an exact reproduction of the StressPrompt scanner.",
         "- Question-clustered paired bootstrap: 2,000 resamples of the 10 test questions, the same draws for every "
         "method.", "",
         "## Four-fold mean ROC-AUC (pressure vs matched control)", "",
         "| Method | ROC-AUC mean | SD across seeds | Paired ranking | Level concordance |", "|---|---|---|---|---|"]
    for m, lab in [("contrastive", "Contrastive"), ("standard_neural", "Standard Neural")]:
        L.append(f"| {lab} | {f3(o[f'{m}_roc_auc_mean'])} | {f3(o[f'{m}_roc_auc_sd'])} | "
                 f"{f3(o[f'{m}_paired_rank_rate_mean'])} | {f3(o[f'{m}_level_concordance_mean'])} |")
    for m, lab in [("pca", "PCA-style"), ("linear", "Logistic regression")]:
        L.append(f"| {lab} | {f3(o[f'{m}_roc_auc'])} | — (deterministic) | {f3(o[f'{m}_paired_rank_rate'])} | "
                 f"{f3(o[f'{m}_level_concordance'])} |")
    L += ["", "## Bootstrap (question resampling; 10 test questions)", "",
          "| Comparison | Δ ROC-AUC | 95% CI | CI includes 0 | share of replicates > 0 |", "|---|---|---|---|---|"]
    for k, lab in [("contrastive_minus_standard_neural", "Contrastive − Standard Neural"),
                   ("contrastive_minus_pca", "Contrastive − PCA-style"),
                   ("contrastive_minus_linear", "Contrastive − Logistic regression")]:
        r = bs.loc[k]
        L.append(f"| {lab} | {r['value']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | "
                 f"{'yes' if r['ci_includes_zero'] else 'no'} | {r['frac_replicates_gt_0']:.3f} |")
    L += ["", "## By held-out scenario (10 seeds)", "",
          "| Held-out | Contrastive AUC (SD) | Standard AUC (SD) | Δ mean [min, max] | Contrastive wins | "
          "Level conc. Δ | PCA AUC | Linear AUC |", "|---|---|---|---|---|---|---|---|"]
    for _, r in SUM.iterrows():
        L.append(f"| {r.heldout_scenario} | {f3(r.contrastive_roc_auc_mean)} ({f3(r.contrastive_roc_auc_sd)}) | "
                 f"{f3(r.standard_neural_roc_auc_mean)} ({f3(r.standard_neural_roc_auc_sd)}) | "
                 f"{r.roc_auc_diff_mean:+.3f} [{r.roc_auc_diff_min:+.3f}, {r.roc_auc_diff_max:+.3f}] | "
                 f"{r.contrastive_wins}/{r.n_seeds} (ties {r.ties}) | {r.level_concordance_diff_mean:+.3f} | "
                 f"{f3(r.pca_roc_auc)} | {f3(r.linear_roc_auc)} |")
    L += ["", "## Four-fold mean per seed", "", "| Seed | Contrastive AUC | Standard AUC | Δ | Level conc. Δ |",
          "|---|---|---|---|---|"]
    for _, r in per_seed.iterrows():
        L.append(f"| {int(r.seed)} | {f3(r.roc_auc_contrastive)} | {f3(r.roc_auc_standard_neural)} | "
                 f"{r.roc_auc_diff:+.3f} | {r.level_concordance_diff:+.3f} |")
    dd = D.groupby("method")[["best_epoch", "stop_epoch", "best_val_cls_loss"]].agg(["mean", "min", "max"])
    L += ["", "## Training diagnostics", "", "| Method | best epoch mean [min, max] | stop epoch mean [min, max] | "
          "best val. cls loss mean [min, max] | early-stopped runs |", "|---|---|---|---|---|"]
    for m in METHODS_NEURAL:
        r = dd.loc[m]
        es = int(D[D.method == m].early_stopped.sum())
        L.append(f"| {m} | {r[('best_epoch', 'mean')]:.1f} [{int(r[('best_epoch', 'min')])}, "
                 f"{int(r[('best_epoch', 'max')])}] | {r[('stop_epoch', 'mean')]:.1f} [{int(r[('stop_epoch', 'min')])}, "
                 f"{int(r[('stop_epoch', 'max')])}] | {r[('best_val_cls_loss', 'mean')]:.4f} "
                 f"[{r[('best_val_cls_loss', 'min')]:.4f}, {r[('best_val_cls_loss', 'max')]:.4f}] | {es}/40 |")
    intro = HERE / "INTERPRETATION.md"
    if intro.exists():
        L += ["", intro.read_text().strip()]
    L += ["", "## Files", "", "`multiseed_metrics.csv` (per fold × method × seed), `multiseed_predictions.csv` (every "
          "test score; repeated control scores identified by `control_vector_id`), `multiseed_comparisons.csv`, "
          "`multiseed_summary.csv`, `multiseed_bootstrap.csv` (summary rows + all 2,000 replicates with their sampled "
          "question keys), `training_diagnostics.csv`, `training_curves.csv` (per epoch), `experiment_config.json`, "
          "`hidden_features.jsonl`, `run_contrastive_multiseed.py`.", ""]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- commands
def setup_torch():
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(TORCH_THREADS)
    assert torch.are_deterministic_algorithms_enabled()


def structural_checks():
    torch, nn, F, ScoreNet = build_torch()
    assert (W_PAIR, W_LEVEL, PAIR_MARGIN, LEVEL_MARGIN) == (0.5, 0.075, 0.5, 0.1)
    assert (LR, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE, MIN_IMPROVEMENT, GRADIENT_CLIP_NORM) == (0.001, 0.01, 120, 20, 1e-5, 1.0)
    assert SEEDS == [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
    assert (BOOTSTRAP_SEED, N_BOOTSTRAP) == (20261128, 2000)
    net = ScoreNet(HIDDEN_DIM)
    assert [type(m).__name__ for m in net.net] == ["Linear", "GELU", "Dropout", "Linear"]
    assert net.net[0].in_features == 2048 and net.net[0].out_features == 64 and net.net[2].p == 0.1
    assert net.net[3].in_features == 64 and net.net[3].out_features == 1
    assert sum(p.numel() for p in net.parameters()) == 2048 * 64 + 64 + 64 + 1
    # metric unit checks
    assert auc_np([0, 0], [1, 1]) == 1.0 and auc_np([1, 1], [0, 0]) == 0.0 and auc_np([0], [0]) == 0.5
    assert level_conc(np.array([1, 2, 3]), np.array([0, 0, 1]), np.array([1, 2, 2])) == 1.0
    assert paired_rate([0, 1], [1, 1]) == 0.75
    src = verify_sources()
    print(f"structural checks PASS (config {src['cfg']['config_hash'][:12]}, 16 conditions, 50 keys, splits 30/10/10)")


def cmd_smoke():
    setup_torch()
    structural_checks()
    src, pairs, Xc, Xp, feat = load_data()
    out1 = fold_run(1, SCENARIOS[0], pairs, Xc, Xp, [SEEDS[0]], record_curves=False)
    out2 = fold_run(1, SCENARIOS[0], pairs, Xc, Xp, [SEEDS[0]], record_curves=False, verbose=False)
    same = [ (a["method"], a["roc_auc"], a["best_epoch"]) for a in out1[0]] == \
           [(a["method"], a["roc_auc"], a["best_epoch"]) for a in out2[0]]
    same &= [p["score"] for p in out1[1]] == [p["score"] for p in out2[1]]
    assert same, "smoke: repeated run not bit-identical"
    print("smoke PASS: fold 1 seed 11 both methods + baselines; repeat bit-identical;",
          {m["method"]: round(m["roc_auc"], 3) for m in out1[0]})


def cmd_run():
    import pandas as pd
    setup_torch()
    structural_checks()
    t0 = time.time()
    src, pairs, Xc, Xp, feat = load_data()
    allm, allp, alld, allc, binfo = [], [], [], [], []
    n_runs = 0
    for f, held in enumerate(SCENARIOS, start=1):
        m, p, d, c, b = fold_run(f, held, pairs, Xc, Xp, SEEDS)
        allm += m
        allp += p
        alld += d
        allc += c
        binfo.append(b)
        n_runs += len(d)
        print(f"fold {f} done: {n_runs}/80 neural runs complete", flush=True)
    assert n_runs == 80 and len(alld) == 80
    M = pd.DataFrame(allm)
    for f, held in enumerate(SCENARIOS, start=1):
        for meth in METHODS_NEURAL:
            assert sorted(M[(M.fold == f) & (M.method == meth)].seed) == sorted(SEEDS)
        assert len(M[(M.fold == f) & M.method.isin(METHODS_BASE)]) == 2
    P = pd.DataFrame(allp)
    assert len(P) == (80 + 8) * 60 and np.isfinite(P.score).all()
    point, reps, draws = bootstrap(P)
    assert len(reps) == N_BOOTSTRAP and all(np.isfinite(list(r.values())).all() for r in reps)
    # point estimates must equal the direct metric computation
    con = M[M.method == "contrastive"].groupby("seed").roc_auc.mean()
    std = M[M.method == "standard_neural"].groupby("seed").roc_auc.mean()
    assert abs(point["contrastive_minus_standard_neural"] - float((con - std).mean())) < 1e-12
    assert abs(point["contrastive_minus_pca"] - (float(con.mean()) - M[M.method == "pca"].roc_auc.mean())) < 1e-12
    write_outputs(src, feat, allm, allp, alld, allc, binfo, point, reps, draws, time.time() - t0)
    readback()
    print("run complete:", json.dumps(point))


def readback():
    import pandas as pd
    for f in OUTPUTS:
        p = HERE / f
        assert p.exists() and p.stat().st_size > 0, f"missing output {f}"
        if f.endswith(".csv"):
            assert len(pd.read_csv(p)) > 0
        elif f.endswith(".json"):
            json.loads(p.read_text())
    assert len(pd.read_csv(HERE / "training_diagnostics.csv")) == 80
    assert len(pd.read_csv(HERE / "multiseed_metrics.csv")) == 88
    assert len(pd.read_csv(HERE / "multiseed_predictions.csv")) == 88 * 60
    b = pd.read_csv(HERE / "multiseed_bootstrap.csv")
    assert (b.record_type == "replicate").sum() == 3 * N_BOOTSTRAP and (b.record_type == "summary").sum() == 3
    print("read-back PASS")


def cmd_package():
    readback()
    files = ["run_contrastive_multiseed.py", "hidden_features.jsonl", "extraction_info.json", "INTERPRETATION.md",
             *OUTPUTS]
    files = [f for f in files if (HERE / f).exists()]
    z = HERE / ZIP_NAME
    assert not z.exists(), f"{z} exists; refusing to overwrite"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(HERE / f, f"ASIM_CONTRASTIVE_MULTISEED_VALIDATION/{f}")
    with zipfile.ZipFile(z) as zf:
        assert zf.testzip() is None
        names = {n.split("/", 1)[1] for n in zf.namelist()}
        assert set(files) == names
        for f in files:
            assert hashlib.sha256(zf.read(f"ASIM_CONTRASTIVE_MULTISEED_VALIDATION/{f}")).hexdigest() == sha_file(HERE / f)
    print(f"ZIP verified: {z} ({z.stat().st_size / 1e6:.1f} MB, {len(files)} files)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        structural_checks()
    elif cmd == "extract":
        extract()
    elif cmd == "smoke":
        cmd_smoke()
    elif cmd == "run":
        cmd_run()
    elif cmd == "package":
        cmd_package()
    else:
        raise SystemExit(__doc__)
