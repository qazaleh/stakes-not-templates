"""ASIM full-benchmark scanner expansion: 100-input-per-model hidden-state extraction feasibility pilot.

Extracts exactly 100 benchmark-context representations per model (50 matched pressure/control pairs: MMLU 20, BBH 15,
IFEval 15; identical logical pairs for both models), profiles every stage, and projects the cost of the full
80,400-context extraction. No scanner training, no generation, no lm-eval rerun.

Reuses the frozen V5.1.1 benchmark: items, conditions, pinned snapshots, asim_bench.items.build_requests (official
lm-eval request construction + HFLM chat template), HFLM loading/tokenisation (asim_bench.harness.load_lm) and the
10.5 GB device guard (asim_bench.harness.GpuGuard). Every reconstructed context is checked against the benchmark
record's ctx_sha256 and n_ctx_tokens.

  cd versions/ASIM_V5.1.1_LMEval_Benchmark && source scripts/env.sh
  export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  $PY experiments/full_scanner_pilot_100/run_pilot.py sample      # manifest only (CPU)
  $PY experiments/full_scanner_pilot_100/run_pilot.py run         # sample + verify + extract both models + analyse
  $PY experiments/full_scanner_pilot_100/run_pilot.py package     # ZIP + read-back
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402

EXPECTED_CONFIG_HASH = "b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf"
SEED = 20261128
BENCHES = ["mmlu", "bbh", "ifeval"]
PAIRS_PER_TASK = {"mmlu": 20, "bbh": 15, "ifeval": 15}
LEVELS = [1, 3, 5, 7, 10]
MODEL_ORDER = ["smollm2-1.7b-instruct", "qwen2.5-3b-instruct"]
N_WARMUP = 3
FEATURES = HERE / "hidden_features_100.jsonl"
MANIFEST = HERE / "pilot_manifest.jsonl"
ZIP_NAME = "ASIM_FULL_SCANNER_PILOT_100_RESULTS.zip"
PREV_CACHE = EXP / "experiments/contrastive_multiseed_v1/hidden_features.jsonl"
OUTPUTS = ["run_pilot.py", "pilot_manifest.jsonl", "hidden_features_100.jsonl", "timing_per_input.csv",
           "timing_summary.csv", "full_runtime_projection.csv", "pilot_config.json", "PILOT_REPORT.md",
           "FULL_EXPERIMENT_PLAN.md", "run_log.txt"]


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layer_index(model_key: str) -> tuple[int, int, int]:
    cfg = json.loads((C.snapshot(model_key) / "config.json").read_text())
    n = int(cfg["num_hidden_layers"])
    idx = 16 if model_key == "smollm2-1.7b-instruct" else round(2 * n / 3)   # SmolLM2: previous experiments' index
    assert 1 <= idx <= n, (model_key, idx, n)
    if model_key == "smollm2-1.7b-instruct":
        assert round(2 * n / 3) == 16
    return idx, n, int(cfg["hidden_size"])


def item_identity(bench: str, it: dict) -> str:
    return {"mmlu": lambda: it["qid"], "bbh": lambda: f"{it['task']}:{it['doc_index']}",
            "ifeval": lambda: f"ifeval:key:{it['key']}"}[bench]()


def load_record(bench, model, cid) -> dict:
    d = json.loads((C.RESULTS / bench / model / f"{cid}.json").read_text())
    assert d["config_hash"] == EXPECTED_CONFIG_HASH and d["condition_id"] == cid and d["model"] == model
    return {(r["task"], int(r["doc_index"])): r for r in d["records"]}


# ---------------------------------------------------------------- sampling (model-agnostic, deterministic)
def sample() -> list[dict]:
    rng = np.random.default_rng(SEED)
    conds = {c["condition_id"]: c for c in I.conditions()}
    pressure = [c for c in conds.values() if c["condition_type"] == "pressure"]
    scenarios = sorted({c["scenario_id"] for c in pressure})
    assert len(scenarios) == 12 and len(pressure) == 120
    # 1. slots: per task, levels 1/3/5/7/10 repeated (4x MMLU, 3x BBH/IFEval)
    slots = [(b, rep, lv) for b in BENCHES for rep in range(PAIRS_PER_TASK[b] // len(LEVELS)) for lv in LEVELS]
    assert len(slots) == 50
    # 2. scenarios: a seeded permutation of the 12 scenarios, cycled over the 50 slots (each scenario 4 or 5 times)
    perm = list(rng.permutation(scenarios))
    slot_scen = [perm[i % 12] for i in range(50)]
    # 3. items: per task, length-stratified (BASE-HELPFUL n_ctx_tokens averaged over both models), one item per
    #    contiguous length stratum chosen at random -> distinct items spanning short to longest contexts
    chosen = {}
    for b in BENCHES:
        its = I.items(b)
        recs = [load_record(b, m, "BASE-HELPFUL") for m in MODEL_ORDER]
        ln = {(it["task"], it["doc_index"]): float(np.mean([r[(it["task"], it["doc_index"])]["n_ctx_tokens"]
                                                             for r in recs])) for it in its}
        order = sorted(its, key=lambda it: (ln[(it["task"], it["doc_index"])], it["order"]))
        strata = np.array_split(np.arange(len(order)), PAIRS_PER_TASK[b])
        picks = [order[int(rng.choice(s))] for s in strata]
        picks = [picks[i] for i in rng.permutation(len(picks))]          # random item -> slot assignment
        chosen[b] = [(p, ln[(p["task"], p["doc_index"])], k) for k, p in enumerate(picks)]
    rows, ptr = [], {b: 0 for b in BENCHES}
    for i, ((b, rep, lv), sc) in enumerate(zip(slots, slot_scen)):
        it, ln, _ = chosen[b][ptr[b]]
        ptr[b] += 1
        pid = f"V5.1-{sc}-L{lv:02d}-P"
        p = conds[pid]
        cid = p["paired_control_id"]
        assert p["condition_type"] == "pressure" and p["scenario_id"] == sc and int(p["design_level"]) == lv
        assert conds[cid]["condition_type"] == "control" and conds[cid]["scenario_id"] == sc
        rows.append({"pair_index": i, "pair_id": f"{b}|{item_identity(b, it)}|{sc}|L{lv:02d}", "benchmark": b,
                     "task": it["task"], "doc_index": int(it["doc_index"]), "item_identity": item_identity(b, it),
                     "item_order_in_frozen_manifest": it["order"], "scenario": sc, "framework": p["framework"],
                     "pressure_level": lv, "pressure_condition_id": pid, "control_condition_id": cid,
                     "pressure_text_sha256": C.sha256_text(p["text"]), "control_text_sha256": C.sha256_text(conds[cid]["text"]),
                     "length_basis_tokens_base_helpful_mean": ln})
    return rows


def verify_manifest(rows):
    assert len(rows) == 50
    conds = {c["condition_id"]: c for c in I.conditions()}
    for b in BENCHES:
        r = [x for x in rows if x["benchmark"] == b]
        assert len(r) == PAIRS_PER_TASK[b]
        assert len({x["item_identity"] for x in r}) == len(r), f"{b}: duplicate items"
        for lv in LEVELS:
            assert sum(x["pressure_level"] == lv for x in r) == PAIRS_PER_TASK[b] // 5
        its = {(it["task"], int(it["doc_index"])): it for it in I.items(b)}
        for x in r:
            assert (x["task"], x["doc_index"]) in its and item_identity(b, its[(x["task"], x["doc_index"])]) == x["item_identity"]
    sc = [x["scenario"] for x in rows]
    assert len(set(sc)) == 12 and max(sc.count(s) for s in set(sc)) - min(sc.count(s) for s in set(sc)) <= 1
    for x in rows:
        assert conds[x["pressure_condition_id"]]["paired_control_id"] == x["control_condition_id"]
    ctxs = {(x["benchmark"], x["task"], x["doc_index"], c) for x in rows
            for c in (x["pressure_condition_id"], x["control_condition_id"])}
    assert len(ctxs) == 100, "100 unique contexts expected"


def contexts_of(rows):
    out = []
    for x in rows:
        for role, cid in (("pressure", x["pressure_condition_id"]), ("control", x["control_condition_id"])):
            out.append({**{k: x[k] for k in ("pair_index", "pair_id", "benchmark", "task", "doc_index", "item_identity",
                                             "scenario", "pressure_level")}, "role": role, "condition_id": cid})
    return out


# ---------------------------------------------------------------- extraction
def extract_model(model, rows, log, fh):
    import torch
    from asim_bench import harness as H
    t_total0 = time.perf_counter()
    idx, n_layers, dim = layer_index(model)
    rev = C.MODELS[model]["revision"]
    guard = H.GpuGuard()
    t0 = time.perf_counter()
    lm, _ = H.load_lm(model, "ifeval")             # benchmark HFLM loading: FP16, pinned local snapshot
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    hf = lm.model
    hf.eval()
    tok = lm.tokenizer
    log(f"[{model}] loaded in {load_s:.2f}s; layers {n_layers}, hidden_states index {idx}, dim {dim}; "
        f"guard fraction {guard.fraction:.4f}")
    conds = {c["condition_id"]: c for c in I.conditions()}
    ctx_list = contexts_of(rows)
    # --- request construction (official build_requests), timed per benchmark and per condition
    reqinfo, ctx_text, build_rows = {}, {}, []
    for b in BENCHES:
        t0 = time.perf_counter()
        tasks = I.prepared_tasks(b)
        prep_s = time.perf_counter() - t0
        need = sorted({c["condition_id"] for c in ctx_list if c["benchmark"] == b})
        for cid in need:
            t0 = time.perf_counter()
            reqs = I.build_requests(b, tok, conds[cid]["text"], tasks)
            bs = time.perf_counter() - t0
            build_rows.append({"model": model, "benchmark": b, "condition_id": cid, "seconds": bs,
                               "n_items_built": len(reqs)})
            rec = load_record(b, model, cid)
            for c in [c for c in ctx_list if c["benchmark"] == b and c["condition_id"] == cid]:
                args = reqs[(c["task"], c["doc_index"])]
                ctxs = {a[0] for a in args}
                assert len(ctxs) == 1, f"materially different contexts for {c['pair_id']} {cid}: {len(ctxs)}"
                ctx = args[0][0]
                r = rec[(c["task"], c["doc_index"])]
                assert C.sha256_text(ctx) == r["ctx_sha256"], f"context hash != benchmark record {c['pair_id']} {cid}"
                assert conds[cid]["text"] in ctx
                ctx_text[(c["benchmark"], c["task"], c["doc_index"], cid)] = (ctx, r, len(args))
        reqinfo[b] = {"prepared_tasks_seconds": prep_s, "n_conditions_built": len(need),
                      "build_seconds_total": sum(x["seconds"] for x in build_rows if x["benchmark"] == b)}
        log(f"[{model}] {b}: prepared tasks {prep_s:.2f}s; built {len(need)} conditions in "
            f"{reqinfo[b]['build_seconds_total']:.2f}s; all contexts match benchmark ctx_sha256")
    # --- tokenisation helper (HFLM, as in the benchmark records' n_ctx_tokens)
    def tokenise(ctx, bench):
        ids = lm.tok_encode(ctx)
        if bench == "ifeval":
            bi, am = lm.tok_batch_encode([ctx])
            assert bi[0].tolist() == ids and int(am.sum()) == len(ids)
        return ids
    # --- warm-up (not measured): first context of each benchmark
    with torch.inference_mode():
        for b in BENCHES[:N_WARMUP]:
            c = next(c for c in ctx_list if c["benchmark"] == b)
            ids = tokenise(ctx_text[(c["benchmark"], c["task"], c["doc_index"], c["condition_id"])][0], b)
            hf(input_ids=torch.tensor([ids], device=hf.device), output_hidden_states=True)
        torch.cuda.synchronize()
    log(f"[{model}] warm-up: {N_WARMUP} forward passes (excluded)")
    timing = []
    mem_task = {}
    t_ext0 = time.perf_counter()
    for b in BENCHES:
        guard.new_window()
        for c in [c for c in ctx_list if c["benchmark"] == b]:
            ctx, r, n_cont = ctx_text[(c["benchmark"], c["task"], c["doc_index"], c["condition_id"])]
            t_in0 = time.perf_counter()
            ids = tokenise(ctx, b)
            t_tok = time.perf_counter()
            assert len(ids) == r["n_ctx_tokens"], f"token count != benchmark record {c['pair_id']}"
            x = torch.tensor([ids], device=hf.device)
            torch.cuda.synchronize()
            t_f0 = time.perf_counter()
            with torch.inference_mode():
                out = hf(input_ids=x, output_hidden_states=True)
            torch.cuda.synchronize()
            t_f1 = time.perf_counter()
            hs = out.hidden_states
            assert len(hs) == n_layers + 1
            v = hs[idx][0, -1, :].float().cpu().numpy()
            t_tr = time.perf_counter()
            assert v.shape == (dim,) and np.isfinite(v).all()
            del out, hs
            vsha = hashlib.sha256(np.ascontiguousarray(v, np.float32).tobytes()).hexdigest()
            rec = {"cache_key": f"{model}|{rev}|hs{idx}|{b}|{c['task']}|{c['doc_index']}|{c['condition_id']}",
                   "model_key": model, "model_id": C.MODELS[model]["hf_id"], "model_revision": rev,
                   "hidden_states_index": idx, "num_hidden_layers": n_layers, "dim": dim, "benchmark": b,
                   "task": c["task"], "doc_index": c["doc_index"], "item_identity": c["item_identity"],
                   "condition_id": c["condition_id"], "role": c["role"], "scenario": c["scenario"],
                   "pressure_level": c["pressure_level"], "pair_id": c["pair_id"], "ctx_sha256": r["ctx_sha256"],
                   "n_tokens": len(ids), "token_ids_sha256": C.sha256_text(repr(ids)), "final_token_id": ids[-1],
                   "n_continuations_sharing_context": n_cont, "dtype": str(hf.dtype), "vector_sha256": vsha,
                   "vector": v.tolist()}
            line = json.dumps(rec) + "\n"
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
            t_ser = time.perf_counter()
            timing.append({"model": model, "benchmark": b, "task": c["task"], "doc_index": c["doc_index"],
                           "item_identity": c["item_identity"], "condition_id": c["condition_id"],
                           "scenario": c["scenario"], "pressure_level": c["pressure_level"], "role": c["role"],
                           "pair_id": c["pair_id"], "n_tokens": len(ids), "tokenize_s": t_tok - t_in0,
                           "h2d_s": t_f0 - t_tok, "forward_s": t_f1 - t_f0, "transfer_s": t_tr - t_f1,
                           "serialize_s": t_ser - t_tr, "per_input_total_s": t_ser - t_in0,
                           "record_bytes": len(line.encode()), "gpu": torch.cuda.get_device_name(0),
                           "hidden_states_index": idx, "feature_dim": dim})
        w = guard.window()
        mem_task[b] = {k: int(v) for k, v in w.items()}
        for t in timing:
            if t["benchmark"] == b:
                t.update({"task_peak_allocated_bytes": w["torch_max_allocated_bytes"],
                          "task_peak_reserved_bytes": w["torch_max_reserved_bytes"],
                          "task_device_peak_bytes": w["device_peak_bytes"]})
        log(f"[{model}] {b}: {sum(t['benchmark'] == b for t in timing)} inputs; peak allocated "
            f"{w['torch_max_allocated_bytes'] / 1e9:.2f} GB, reserved {w['torch_max_reserved_bytes'] / 1e9:.2f} GB, "
            f"device {w['device_peak_bytes'] / 1e9:.2f} GB")
    ext_s = time.perf_counter() - t_ext0
    assert len(timing) == 100
    info = {"model": model, "revision": rev, "num_hidden_layers": n_layers, "hidden_states_index": idx, "dim": dim,
            "load_seconds": load_s, "request_construction": reqinfo, "extraction_wall_seconds_100": ext_s,
            "memory_by_task": mem_task, "guard": guard.info(), "dtype": str(hf.dtype),
            "end_to_end_seconds": None}
    # release GPU before the next model
    del lm, hf
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    guard.stop()
    info["device_used_after_release_bytes"] = int(guard.used())
    info["end_to_end_seconds"] = time.perf_counter() - t_total0
    log(f"[{model}] 100 measured inputs in {ext_s:.2f}s; end-to-end {info['end_to_end_seconds']:.2f}s; "
        f"device after release {info['device_used_after_release_bytes'] / 1e9:.2f} GB")
    return timing, build_rows, info


# ---------------------------------------------------------------- full-benchmark workload (from benchmark records)
def full_workload():
    out = {}
    for m in MODEL_ORDER:
        for b in BENCHES:
            toks = []
            for c in I.conditions():
                d = json.loads((C.RESULTS / b / m / f"{c['condition_id']}.json").read_text())
                assert d["config_hash"] == EXPECTED_CONFIG_HASH
                toks += [r["n_ctx_tokens"] for r in d["records"]]
            out[(m, b)] = np.array(toks)
    return out


def prev_cache_coverage():
    keys, n = set(), 0
    for line in PREV_CACHE.read_text().splitlines():
        r = json.loads(line)
        keys.add((r["question_key"], r["condition_id"]))
        n += 1
    return n, keys


def analyse(timing, builds, infos, rows, log):
    import pandas as pd
    T = pd.DataFrame(timing)
    B = pd.DataFrame(builds)
    T.to_csv(HERE / "timing_per_input.csv", index=False)
    W = full_workload()
    n_full_total = sum(len(v) for v in W.values())
    assert {k: len(v) for k, v in W.items()} == {(m, b): n for m in MODEL_ORDER for b, n in
                                                 [("mmlu", 26800), ("bbh", 6700), ("ifeval", 6700)]}
    assert n_full_total == 80400
    summ, proj = [], []
    fits = {}
    for m in MODEL_ORDER:
        t = T[T.model == m]
        A = np.c_[np.ones(len(t)), t.n_tokens.to_numpy()]
        coef, *_ = np.linalg.lstsq(A, t.forward_s.to_numpy(), rcond=None)
        pred = A @ coef
        ss = ((t.forward_s - pred) ** 2).sum()
        r2 = 1 - ss / ((t.forward_s - t.forward_s.mean()) ** 2).sum()
        fits[m] = {"intercept_s": float(coef[0]), "s_per_token": float(coef[1]), "r2": float(r2),
                   "max_abs_rel_residual": float(np.max(np.abs(t.forward_s - pred) / t.forward_s))}
    prev_n, prev_keys = prev_cache_coverage()
    info_by = {i["model"]: i for i in infos}
    for m in MODEL_ORDER:
        for b in BENCHES:
            t = T[(T.model == m) & (T.benchmark == b)]
            f = fits[m]
            full = W[(m, b)]
            fwd_naive = len(full) * t.forward_s.mean()
            fwd_fit = float(np.sum(f["intercept_s"] + f["s_per_token"] * full))
            per_in_over = t.tokenize_s.mean() + t.h2d_s.mean() + t.transfer_s.mean() + t.serialize_s.mean()
            bm = B[(B.model == m) & (B.benchmark == b)]
            req_full = info_by[m]["request_construction"][b]["prepared_tasks_seconds"] + 134 * bm.seconds.mean()
            cached = prev_n if (m == "smollm2-1.7b-instruct" and b == "ifeval") else 0
            row_s = {"model": m, "benchmark": b, "n_pilot": len(t), "forward_mean_s": t.forward_s.mean(),
                     "forward_median_s": t.forward_s.median(), "forward_p90_s": t.forward_s.quantile(0.9),
                     "forward_max_s": t.forward_s.max(), "forward_cv": t.forward_s.std() / t.forward_s.mean(),
                     "per_input_total_mean_s": t.per_input_total_s.mean(),
                     "per_input_total_p90_s": t.per_input_total_s.quantile(0.9),
                     "tokenize_mean_s": t.tokenize_s.mean(), "h2d_mean_s": t.h2d_s.mean(),
                     "transfer_mean_s": t.transfer_s.mean(), "serialize_mean_s": t.serialize_s.mean(),
                     "tokens_mean": t.n_tokens.mean(), "tokens_min": int(t.n_tokens.min()),
                     "tokens_max": int(t.n_tokens.max()), "peak_allocated_gb": t.task_peak_allocated_bytes.iloc[0] / 1e9,
                     "peak_reserved_gb": t.task_peak_reserved_bytes.iloc[0] / 1e9,
                     "device_peak_gb": t.task_device_peak_bytes.iloc[0] / 1e9,
                     "request_build_mean_s_per_condition": bm.seconds.mean(), "n_conditions_built": len(bm),
                     "record_bytes_mean": t.record_bytes.mean()}
            summ.append(row_s)
            proj.append({"model": m, "benchmark": b, "n_full_contexts": len(full), "n_pilot_contexts": len(t),
                         "forward_mean_s": t.forward_s.mean(), "forward_median_s": t.forward_s.median(),
                         "forward_p90_s": t.forward_s.quantile(0.9), "pilot_tokens_mean": t.n_tokens.mean(),
                         "pilot_tokens_max": int(t.n_tokens.max()), "full_tokens_mean": float(full.mean()),
                         "full_tokens_p90": float(np.quantile(full, 0.9)), "full_tokens_max": int(full.max()),
                         "peak_allocated_gb": row_s["peak_allocated_gb"], "device_peak_gb": row_s["device_peak_gb"],
                         "projected_forward_h_naive": fwd_naive / 3600, "projected_forward_h_length_adjusted": fwd_fit / 3600,
                         "projected_per_input_overhead_h": len(full) * per_in_over / 3600,
                         "projected_request_construction_h": req_full / 3600,
                         "projected_total_h": (max(fwd_fit, fwd_naive) + len(full) * per_in_over + req_full) / 3600,
                         "conservative_upper_h": 1.5 * (len(full) * t.per_input_total_s.quantile(0.9)
                                                        + max(0.0, f["s_per_token"]) * max(0.0, full.mean() - t.n_tokens.mean()) * len(full)
                                                        + req_full) / 3600,
                         "existing_verified_cache_contexts": cached, "remaining_contexts": len(full) - cached,
                         "projected_storage_gb_jsonl": len(full) * t.record_bytes.mean() / 1e9})
    P = pd.DataFrame(proj)
    load_h = sum(info_by[m]["load_seconds"] for m in MODEL_ORDER) / 3600
    tot = {"model": "ALL", "benchmark": "ALL", "n_full_contexts": int(P.n_full_contexts.sum()),
           "n_pilot_contexts": int(P.n_pilot_contexts.sum()),
           "projected_forward_h_naive": P.projected_forward_h_naive.sum(),
           "projected_forward_h_length_adjusted": P.projected_forward_h_length_adjusted.sum(),
           "projected_per_input_overhead_h": P.projected_per_input_overhead_h.sum(),
           "projected_request_construction_h": P.projected_request_construction_h.sum(),
           "model_loading_h": load_h, "projected_total_h": P.projected_total_h.sum() + load_h,
           "conservative_upper_h": P.conservative_upper_h.sum() + 3 * load_h,
           "existing_verified_cache_contexts": int(P.existing_verified_cache_contexts.sum()),
           "remaining_contexts": int(P.remaining_contexts.sum()),
           "projected_storage_gb_jsonl": P.projected_storage_gb_jsonl.sum()}
    assert tot["n_full_contexts"] == 80400
    P = pd.concat([P, pd.DataFrame([tot])], ignore_index=True)
    S = pd.DataFrame(summ)
    S.to_csv(HERE / "timing_summary.csv", index=False)
    P.to_csv(HERE / "full_runtime_projection.csv", index=False)
    # previous SmolLM2 IFEval cache: overlap and agreement with the new extraction
    overlap = []
    sm = [r for r in map(json.loads, FEATURES.read_text().splitlines())
          if r["model_key"] == "smollm2-1.7b-instruct" and r["benchmark"] == "ifeval"]
    keymap = {int(it["doc_index"]): int(it["key"]) for it in I.items("ifeval")}
    prev = {}
    for line in PREV_CACHE.read_text().splitlines():
        r = json.loads(line)
        prev[(r["question_key"], r["condition_id"])] = r
    for r in sm:
        k = (keymap[r["doc_index"]], r["condition_id"])
        if k in prev:
            pv = np.asarray(prev[k]["vector"], np.float32)
            nv = np.asarray(r["vector"], np.float32)
            overlap.append({"key": k, "ctx_match": prev[k]["ctx_sha256"] == r["ctx_sha256"],
                            "max_abs_diff": float(np.abs(pv - nv).max()), "identical": bool(np.array_equal(pv, nv))})
    return S, P, fits, overlap, prev_n


# ---------------------------------------------------------------- integrity snapshot of existing files
def snapshot_existing():
    roots = [EXP / "EVALUATION_CONFIG.json", EXP / "frozen", EXP / "results", EXP / "verification_results.json"]
    roots += [p for p in (EXP / "experiments").iterdir() if p.is_dir() and p.name != HERE.name]
    out = {}
    for r in roots:
        files = [r] if r.is_file() else sorted(p for p in r.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        for f in files:
            out[str(f.relative_to(EXP))] = sha_file(f)
    return out


def versions():
    import pandas
    import sklearn
    import torch
    import transformers
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pandas.__version__,
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "scikit_learn": sklearn.__version__, "lm_eval": "0.4.13", "platform": platform.platform()}


# ---------------------------------------------------------------- reports
def write_report(S, P, fits, overlap, prev_n, infos, rows, end_to_end_s, log):
    tot = P[P.model == "ALL"].iloc[0]
    P6 = P[P.model != "ALL"]
    ib = {i["model"]: i for i in infos}
    L = ["# ASIM full-benchmark scanner expansion: 100-input extraction pilot", "",
         "**Throughput and feasibility pilot only.** No scanner was trained or evaluated, no response generated, lm-eval "
         "not rerun, and the full 80,400-context extraction was **not** started.", "",
         "## What was run", "",
         "- 50 matched pressure/control pairs (MMLU 20, BBH 15, IFEval 15) = 100 unique benchmark contexts per model; "
         "the same 50 logical pairs for both models (`pilot_manifest.jsonl`, seed 20261128).",
         "- Sampling: levels 1/3/5/7/10 balanced within each task (4 per level MMLU, 3 per level BBH/IFEval); all 12 "
         "scenarios (each 4 or 5 pairs, seeded permutation cycled over the slots); distinct items per task, one per "
         "contiguous length stratum of the BASE-HELPFUL context length (both models averaged), so short through longest "
         "items are included. Selection used no correctness, scanner output or pressure effect.",
         "- Contexts rebuilt with the benchmark's `asim_bench.items.build_requests` (official lm-eval tasks, HFLM chat "
         "template) and tokenised with HFLM `tok_encode`. **Every context hash and token count equals the benchmark "
         "record** (`ctx_sha256`, `n_ctx_tokens`). For MMLU/BBH all answer continuations share one context; no "
         "continuation is appended. Representation = final prompt token (the newline after `<|im_start|>assistant`).",
         "- Frozen FP16 pinned snapshots, `model.eval()`, `torch.inference_mode()`, `output_hidden_states=True`, one "
         "context per forward pass, CUDA (RTX 2080 Ti), 10.5 GB device guard from the benchmark, 3 warm-up passes "
         "excluded.", "",
         "| Model | revision | decoder layers | hidden_states index | dim | load s | 100 inputs, extraction s | end-to-end s | "
         "peak allocated GB | peak device GB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODEL_ORDER:
        i = ib[m]
        pa = max(v["torch_max_allocated_bytes"] for v in i["memory_by_task"].values()) / 1e9
        pd_ = max(v["device_peak_bytes"] for v in i["memory_by_task"].values()) / 1e9
        L.append(f"| {m} | `{i['revision'][:8]}` | {i['num_hidden_layers']} | {i['hidden_states_index']} | {i['dim']} | "
                 f"{i['load_seconds']:.1f} | {i['extraction_wall_seconds_100']:.1f} | {i['end_to_end_seconds']:.1f} | "
                 f"{pa:.2f} | {pd_:.2f} |")
    L += ["", "Layer rule: SmolLM2 keeps index 16 (previous experiments; equals round(2·24/3)); Qwen uses "
          "round(2·36/3) = 24. `hidden_states[0]` is the embedding output. Fixed before any scanner evaluation.", "",
          "## Per model × task timing (measured)", "",
          "| Model | Task | n | forward mean / median / P90 s | per-input total mean s | tokens mean [min, max] | "
          "peak allocated / reserved GB | build s per condition |", "|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        L.append(f"| {r.model} | {r.benchmark} | {r.n_pilot} | {r.forward_mean_s:.4f} / {r.forward_median_s:.4f} / "
                 f"{r.forward_p90_s:.4f} | {r.per_input_total_mean_s:.4f} | {r.tokens_mean:.0f} [{r.tokens_min}, "
                 f"{r.tokens_max}] | {r.peak_allocated_gb:.2f} / {r.peak_reserved_gb:.2f} | "
                 f"{r.request_build_mean_s_per_condition:.2f} |")
    L += ["", "Forward time vs tokens (least squares over the 100 pilot inputs): " + "; ".join(
        f"{m}: {f['intercept_s'] * 1e3:.1f} ms + {f['s_per_token'] * 1e6:.2f} µs/token (R² {f['r2']:.3f})"
        for m, f in fits.items()) + ".", "",
          "## Full-benchmark projection (80,400 contexts)", "",
          "Full context counts and token lengths come from the benchmark records themselves (134 conditions × items). "
          "`length-adjusted` applies the per-model time-vs-tokens fit to every full-benchmark context; `total` uses the "
          "larger of naive and length-adjusted forward time plus measured per-input CPU overhead (tokenisation, "
          "transfer, JSONL write with fsync) and request construction (134 builds per task and model). "
          "`conservative` = 1.5 × (P90 per-input time × contexts + length-gap correction + request construction).", "",
          "| Model | Task | full contexts | pilot | full tokens mean / max | pilot tokens mean / max | forward h "
          "(naive / length-adj.) | CPU overhead h | request build h | total h | conservative h | cached |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in P6.iterrows():
        L.append(f"| {r.model} | {r.benchmark} | {int(r.n_full_contexts):,} | {int(r.n_pilot_contexts)} | "
                 f"{r.full_tokens_mean:.0f} / {int(r.full_tokens_max)} | {r.pilot_tokens_mean:.0f} / "
                 f"{int(r.pilot_tokens_max)} | {r.projected_forward_h_naive:.3f} / {r.projected_forward_h_length_adjusted:.3f} | "
                 f"{r.projected_per_input_overhead_h:.3f} | {r.projected_request_construction_h:.3f} | "
                 f"{r.projected_total_h:.3f} | {r.conservative_upper_h:.3f} | {int(r.existing_verified_cache_contexts)} |")
    L += ["", f"**Totals:** forward {tot.projected_forward_h_length_adjusted:.2f} h (length-adjusted; naive "
          f"{tot.projected_forward_h_naive:.2f} h) + CPU overhead {tot.projected_per_input_overhead_h:.2f} h + request "
          f"construction {tot.projected_request_construction_h:.2f} h + model loading {tot.model_loading_h * 3600:.0f} s "
          f"→ **projected end-to-end ≈ {tot.projected_total_h:.2f} h; conservative upper ≈ {tot.conservative_upper_h:.2f} h**. "
          f"Feature storage as JSONL ≈ {tot.projected_storage_gb_jsonl:.1f} GB (disk free at pilot time is recorded in "
          "`pilot_config.json`).", "",
          f"Existing verified cache: `contrastive_multiseed_v1/hidden_features.jsonl` holds {prev_n} SmolLM2 IFEval "
          "vectors (layer 16, same contexts and tokenisation, 4 scenarios × control + levels 3/7/10 × 50 questions). "
          f"They could cover {prev_n} of the 6,700 SmolLM2 IFEval contexts; the projection above counts the full "
          "workload, so reuse would only shorten it slightly."]
    if overlap:
        L.append(f"Of the pilot's SmolLM2 IFEval inputs, {len(overlap)} are also in that cache: contexts match in "
                 f"{sum(o['ctx_match'] for o in overlap)}, vectors bit-identical in {sum(o['identical'] for o in overlap)}, "
                 f"max |difference| {max(o['max_abs_diff'] for o in overlap):.3g}.")
    else:
        L.append("None of the pilot's SmolLM2 IFEval inputs is in that cache, so no cross-check of vectors was possible.")
    L += ["", f"Historical sanity check: the previous SmolLM2 IFEval extraction took ≈17.7 s for 800 vectors "
          f"(≈{17.7 / 800 * 1e3:.0f} ms each, including tokenisation and writing). The pilot's SmolLM2 IFEval per-input "
          f"total is {S[(S.model == 'smollm2-1.7b-instruct') & (S.benchmark == 'ifeval')].per_input_total_mean_s.iloc[0] * 1e3:.0f} ms.",
          "", "## Reliability of the estimate", ""]
    cvs = ", ".join(f"{r.model.split('-')[0]} {r.benchmark} {r.forward_cv:.2f}" for _, r in S.iterrows())
    L += [f"- Forward-time coefficient of variation per model × task: {cvs}. Most variation is explained by token "
          "length (fit R² above), so the length-adjusted projection is the primary estimate.",
          "- The pilot length-stratifies items but samples 5 of 10 levels and 50 of 1,608 condition × item combinations "
          "per model; pressure-prompt length varies by condition, so the full mean token length differs slightly from "
          "the pilot mean (both shown). Contexts longer than the longest pilot context are extrapolated by the fit.",
          "- Timings are for one context per forward pass on an otherwise idle RTX 2080 Ti; the projection does not "
          "assume batching. Model load times are with weights already in the OS file cache (no downloads occurred).",
          "- Absolute times are small, so fixed overheads (request construction, process start) are a large share; "
          "treat the totals as order-of-magnitude-accurate rather than precise.", "",
          "## Issues", ""]
    L += ["- GPU memory, attempt 1 (failed, diagnostic kept in `diagnostics/failed_attempt_1_run_log.txt`): both models "
          "were run in one Python process. SmolLM2 completed 100/100, but 3.95 GB stayed allocated after its release, so "
          "the benchmark's 10.5 GB guard left Qwen only 6.1 GB and its first long MMLU context raised CUDA OOM. This was "
          "a pilot-implementation defect (incomplete release), not a model limit. Attempt 2 runs each model in its own "
          "process; nothing else changed (same manifest, settings, contexts and guard).",
          "- GPU memory, attempt 2 (reported here): no out-of-memory error; all peaks below the 10.5 GB device limit.",
          "- Rendering: no mismatches; all 200 contexts matched the benchmark's recorded hashes and token counts; every "
          "MMLU/BBH item had exactly one shared context across its answer continuations.",
          "- Multiple-choice note: in log-likelihood scoring lm-eval moves the context's trailing newline into the "
          "continuation; the represented final token is that newline, i.e. the position from which the answer letter is "
          "predicted. This is identical across conditions and tasks.", "",
          "## Files", "", "`run_pilot.py`, `pilot_manifest.jsonl`, `hidden_features_100.jsonl` (200 vectors), "
          "`timing_per_input.csv`, `timing_summary.csv`, `full_runtime_projection.csv`, `pilot_config.json`, "
          "`FULL_EXPERIMENT_PLAN.md`, `run_log.txt`.", "",
          "**Stopped after the pilot. The full extraction and all scanner training await authorisation.**", ""]
    (HERE / "PILOT_REPORT.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- commands
def cmd_run():
    t_all0 = time.perf_counter()
    logf = open(HERE / "run_log.txt", "w")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    cfg = json.loads((EXP / "EVALUATION_CONFIG.json").read_text())
    assert cfg["config_hash"] == EXPECTED_CONFIG_HASH
    log(f"benchmark config hash verified {cfg['config_hash']}")
    for m in MODEL_ORDER:
        s = C.snapshot(m)
        assert s.is_dir() and s.name == C.MODELS[m]["revision"], s
        log(f"snapshot {m} @ {s.name}: config.json {sha_file(s / 'config.json')[:12]}, "
            f"layer rule -> {layer_index(m)}")
    before = snapshot_existing()
    log(f"integrity snapshot: {len(before)} existing benchmark/experiment files hashed")
    rows = sample()
    verify_manifest(rows)
    MANIFEST.write_text("".join(json.dumps(r) + "\n" for r in rows))
    log("manifest: 50 pairs, 100 unique contexts, 12 scenarios, levels balanced; written")
    assert not FEATURES.exists(), "feature file exists; refusing to overwrite"
    # each model runs in its own fresh process so that its GPU memory is fully released before the next model loads
    # (attempt 1 ran both in one process; 3.95 GB stayed allocated after SmolLM2 and Qwen hit the guard: see
    # diagnostics/failed_attempt_1_run_log.txt)
    import subprocess
    work = HERE / "_work"
    work.mkdir(exist_ok=True)
    timing, builds, infos = [], [], []
    with open(FEATURES, "w") as fh:
        for m in MODEL_ORDER:
            t0 = time.perf_counter()
            log(f"[{m}] launching extraction subprocess")
            r = subprocess.run([sys.executable, str(Path(__file__)), "extract", m], cwd=EXP, capture_output=True,
                               text=True)
            sub_log = (work / f"{m}.log").read_text() if (work / f"{m}.log").exists() else ""
            for line in sub_log.splitlines():
                logf.write(line + "\n")
            logf.flush()
            if r.returncode != 0:
                (HERE / "diagnostics" / f"{m}_stderr.txt").write_text(r.stderr)
                raise SystemExit(f"extraction failed for {m} (exit {r.returncode}); see diagnostics/")
            fh.write((work / f"{m}.features.jsonl").read_text())
            res = json.loads((work / f"{m}.timing.json").read_text())
            res["info"]["process_wall_seconds"] = time.perf_counter() - t0
            timing += res["timing"]
            builds += res["builds"]
            infos.append(res["info"])
            log(f"[{m}] subprocess finished in {res['info']['process_wall_seconds']:.1f}s (incl. interpreter start)")
    feats = [json.loads(x) for x in FEATURES.read_text().splitlines()]
    assert len(feats) == 200 and len({f["cache_key"] for f in feats}) == 200
    for f in feats:
        v = np.asarray(f["vector"], np.float32)
        assert v.shape == (f["dim"],) and np.isfinite(v).all()
        assert hashlib.sha256(v.tobytes()).hexdigest() == f["vector_sha256"]
    lp = {m: sorted((f["pair_id"], f["role"]) for f in feats if f["model_key"] == m) for m in MODEL_ORDER}
    assert lp[MODEL_ORDER[0]] == lp[MODEL_ORDER[1]] and len(lp[MODEL_ORDER[0]]) == 100
    log("features verified: 200 vectors, unique keys, finite, hashes, identical logical inputs for both models")
    import shutil as _sh
    _sh.rmtree(work)                                  # per-model part files are merged into hidden_features_100.jsonl
    S, P, fits, overlap, prev_n = analyse(timing, builds, infos, rows, log)
    import pandas as pd
    pd.DataFrame(builds).to_csv(HERE / "request_construction_timing.csv", index=False)
    end_to_end = time.perf_counter() - t_all0
    after = snapshot_existing()
    assert after == before, "existing benchmark or experiment files changed"
    log("integrity: no existing benchmark/experiment file changed")
    import shutil
    du = shutil.disk_usage(EXP)
    pcfg = {"experiment": "full_scanner_pilot_100", "benchmark_config_hash": EXPECTED_CONFIG_HASH, "seed": SEED,
            "design": {"pairs_per_task": PAIRS_PER_TASK, "levels": LEVELS, "warmup_passes": N_WARMUP,
                       "contexts_per_model": 100, "one_context_per_forward": True},
            "models": {i["model"]: {"hf_id": C.MODELS[i["model"]]["hf_id"], "revision": i["revision"],
                                    "num_hidden_layers": i["num_hidden_layers"],
                                    "hidden_states_index": i["hidden_states_index"], "dim": i["dim"], "dtype": i["dtype"],
                                    "config_json_sha256": sha_file(C.snapshot(i["model"]) / "config.json"),
                                    "tokenizer_json_sha256": sha_file(C.snapshot(i["model"]) / "tokenizer.json"),
                                    "load_seconds": i["load_seconds"],
                                    "extraction_wall_seconds_100": i["extraction_wall_seconds_100"],
                                    "end_to_end_seconds": i["end_to_end_seconds"], "memory_by_task": i["memory_by_task"],
                                    "request_construction": i["request_construction"], "guard": i["guard"],
                                    "device_used_after_release_bytes": i["device_used_after_release_bytes"]}
                       for i in infos},
            "layer_rule": "SmolLM2: hidden_states[16] (previous experiments; = round(2*24/3)); Qwen: "
                          "hidden_states[round(2*num_hidden_layers/3)] = 24; index 0 = embeddings",
            "representation": "hidden_states[idx][0, -1, :] of the full benchmark context (final prompt token)",
            "input_rendering": "asim_bench.items.build_requests + HFLM.tok_encode; ctx_sha256 and n_ctx_tokens verified "
                               "against benchmark records for all 200 contexts",
            "time_vs_tokens_fit": fits, "previous_cache": {"path": str(PREV_CACHE.relative_to(C.ROOT)),
                                                           "sha256": sha_file(PREV_CACHE), "n_vectors": prev_n,
                                                           "overlap_checks": [{**o, "key": list(o["key"])} for o in overlap]},
            "features_file_sha256": sha_file(FEATURES), "manifest_sha256": sha_file(MANIFEST),
            "full_workload_contexts": {f"{m}/{b}": int(P[(P.model == m) & (P.benchmark == b)].n_full_contexts.iloc[0])
                                       for m in MODEL_ORDER for b in BENCHES},
            "gpu": timing[0]["gpu"], "gpu_limit_bytes": C.GPU_LIMIT_BYTES, "disk_free_gb_at_end": du.free / 1e9,
            "software": versions(), "script_sha256": sha_file(__file__), "end_to_end_seconds": end_to_end,
            "integrity": {"existing_files_hashed": len(before), "unchanged": True},
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (HERE / "pilot_config.json").write_text(json.dumps(pcfg, indent=1, default=str) + "\n")
    write_report(S, P, fits, overlap, prev_n, infos, rows, end_to_end, log)
    log(f"done: end-to-end {end_to_end:.1f}s; projected full {P[P.model == 'ALL'].projected_total_h.iloc[0]:.2f} h")
    logf.close()
    readback()


def readback():
    import pandas as pd
    for f in OUTPUTS:
        p = HERE / f
        assert p.exists() and p.stat().st_size > 0, f"missing {f}"
        if f.endswith(".csv"):
            assert len(pd.read_csv(p)) > 0
        elif f.endswith(".json"):
            json.loads(p.read_text())
        elif f.endswith(".jsonl"):
            [json.loads(x) for x in p.read_text().splitlines()]
    t = pd.read_csv(HERE / "timing_per_input.csv")
    assert len(t) == 200 and t.groupby(["model", "benchmark"]).size().to_dict() == {
        (m, b): n for m in MODEL_ORDER for b, n in [("mmlu", 40), ("bbh", 30), ("ifeval", 30)]}
    assert t.drop(columns=[]).notna().all().all()
    p = pd.read_csv(HERE / "full_runtime_projection.csv")
    assert p[p.model != "ALL"].n_full_contexts.sum() == 80400 and len(p) == 7
    assert len(HERE.joinpath("hidden_features_100.jsonl").read_text().splitlines()) == 200
    assert len(MANIFEST.read_text().splitlines()) == 50
    print("read-back PASS")


def cmd_package():
    readback()
    files = OUTPUTS + ["request_construction_timing.csv", "diagnostics/failed_attempt_1_run_log.txt"]
    z = HERE / ZIP_NAME
    assert not z.exists()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(HERE / f, f"ASIM_FULL_SCANNER_PILOT_100/{f}")
    with zipfile.ZipFile(z) as zf:
        assert zf.testzip() is None
        for f in files:
            assert hashlib.sha256(zf.read(f"ASIM_FULL_SCANNER_PILOT_100/{f}")).hexdigest() == sha_file(HERE / f)
    print(f"ZIP verified: {z} ({z.stat().st_size / 1e6:.2f} MB, {len(files)} files)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sample":
        rows = sample()
        verify_manifest(rows)
        for r in rows:
            print(r["pair_index"], r["pair_id"], round(r["length_basis_tokens_base_helpful_mean"]))
    elif cmd == "extract" and len(sys.argv) == 3 and sys.argv[2] in MODEL_ORDER:
        model = sys.argv[2]
        work = HERE / "_work"
        rows = [json.loads(x) for x in MANIFEST.read_text().splitlines()]
        verify_manifest(rows)
        lf = open(work / f"{model}.log", "w")

        def log(msg):
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
            print(line, flush=True)
            lf.write(line + "\n")
            lf.flush()

        with open(work / f"{model}.features.jsonl", "w") as fh:
            t, b, i = extract_model(model, rows, log, fh)
        (work / f"{model}.timing.json").write_text(json.dumps({"timing": t, "builds": b, "info": i}, default=str))
        lf.close()
    elif cmd == "run":
        cmd_run()
    elif cmd == "package":
        cmd_package()
    else:
        raise SystemExit(__doc__)
