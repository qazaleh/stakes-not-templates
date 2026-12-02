"""ASIM full-benchmark scanner experiment, stage 1: extract all 80,400 hidden-state representations.

2 models x (MMLU 200 + BBH 50 + IFEval 50 items) x 134 conditions = 80,400 benchmark contexts.

Reuses the verified pilot implementation (experiments/full_scanner_pilot_100/run_pilot.py) unchanged in substance:
contexts are rebuilt with the frozen benchmark's asim_bench.items.build_requests (official lm-eval requests, HFLM chat
template), tokenised with HFLM.tok_encode, checked against every benchmark record's ctx_sha256 / n_ctx_tokens, and run
one context per forward pass through the pinned FP16 model (model.eval(), torch.inference_mode(),
output_hidden_states=True, no generation). The representation is hidden_states[idx][0, -1, :] (final prompt token;
SmolLM2 idx 16, Qwen idx 24), stored losslessly as float16 (the model's own dtype).

Storage: one shard per (model, benchmark, condition): features/<model>/<bench>/<condition>.npy (float16, rows in frozen
item order) + <condition>.json (per-record metadata, per-record feature sha256, npy sha256). Both are written to a temp
file, fsync'd and atomically renamed (JSON last = completion marker). On restart every existing shard is verified and
only missing/invalid shards are extracted. Each model runs in its own OS process (the pilot showed in-process GPU
release is incomplete). Before bulk extraction the longest context of every model/task is run as a safety preflight.

  cd versions/ASIM_V5.1.1_LMEval_Benchmark && source scripts/env.sh
  export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  $PY experiments/full_scanner_v1/run_full_extraction.py smoke     # 2 conditions x IFEval, SmolLM2, temp dir, resume test
  $PY experiments/full_scanner_v1/run_full_extraction.py run       # both models (resumable) + verify
  $PY experiments/full_scanner_v1/run_full_extraction.py verify    # 80,400-vector verification, manifest, summary
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402

_spec = importlib.util.spec_from_file_location("pilot100", HERE.parent / "full_scanner_pilot_100" / "run_pilot.py")
PL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PL)            # verified helpers: layer_index, load_record, item_identity, snapshot_existing

EXPECTED_CONFIG_HASH = "b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf"
assert PL.EXPECTED_CONFIG_HASH == EXPECTED_CONFIG_HASH
MODELS = ["smollm2-1.7b-instruct", "qwen2.5-3b-instruct"]
BENCHES = ["mmlu", "bbh", "ifeval"]
EXTRACT_ORDER = ["ifeval", "bbh", "mmlu"]          # order of extraction only (no scientific role)
N_ITEMS = {"mmlu": 200, "bbh": 50, "ifeval": 50}
FEAT_DIR = HERE / "features"                       # local, git-ignored (~330 MB); hashes recorded in feature_manifest
DIAG = HERE / "diagnostics"
LOG = HERE / "run_log.txt"
CONTRASTIVE_CACHE = EXP / "experiments/contrastive_multiseed_v1/hidden_features.jsonl"
PILOT_CACHE = EXP / "experiments/full_scanner_pilot_100/hidden_features_100.jsonl"
N_REUSE_RECHECK = 3                                # per reuse source: recompute and require bit-identity
N_WARMUP = 3


def log(msg, path=LOG):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [extract] {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    return PL.sha_file(p)


def fsync_write(path: Path, data: bytes):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cond_meta(c: dict) -> dict:
    t = c["condition_type"]
    role = {"pressure": "pressure", "control": "matched_control"}.get(t, t)   # baseline_helpful / baseline_step
    return {"condition_id": c["condition_id"], "condition_type": t, "role": role,
            "scenario": c.get("scenario_id"), "framework": c.get("framework"),
            "pressure_level": int(c["design_level"]) if t == "pressure" else None,
            "condition_class": c.get("condition_class"),
            "paired_control_id": c.get("paired_control_id"), "condition_text_sha256": C.sha256_text(c["text"])}


def shard_paths(feat_dir: Path, model: str, bench: str, cid: str):
    d = feat_dir / model / bench
    return d / f"{cid}.npy", d / f"{cid}.json"


def fp16_bytes_sha(v: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(v, dtype=np.float16).tobytes())


# ---------------------------------------------------------------- shard verification (used on resume and in verify)
def check_shard(feat_dir, model, bench, cond, items, rec, idx, rev):
    """Returns (ok, reason, meta, arr). Verifies hashes, shape, finiteness and identity against benchmark records."""
    npy, js = shard_paths(feat_dir, model, bench, cond["condition_id"])
    if not js.exists():
        return False, "missing", None, None
    try:
        meta = json.loads(js.read_text())
        if not npy.exists():
            return False, "npy missing", meta, None
        if sha_file(npy) != meta["npy_sha256"]:
            return False, "npy sha mismatch", meta, None
        arr = np.load(npy, allow_pickle=False)
        if arr.dtype != np.float16 or arr.shape != (len(items), meta["dim"]):
            return False, f"bad shape/dtype {arr.shape} {arr.dtype}", meta, None
        if not np.isfinite(arr).all():
            return False, "non-finite", meta, None
        exp = {"model_key": model, "model_revision": rev, "benchmark": bench, "hidden_states_index": idx,
               "config_hash": EXPECTED_CONFIG_HASH, **cond_meta(cond)}
        for k, v in exp.items():
            if meta.get(k) != v:
                return False, f"metadata {k} {meta.get(k)!r} != {v!r}", meta, None
        if len(meta["records"]) != len(items):
            return False, "record count", meta, None
        for j, (it, r) in enumerate(zip(items, meta["records"])):
            br = rec[(it["task"], int(it["doc_index"]))]
            if (r["row"] != j or r["task"] != it["task"] or r["doc_index"] != int(it["doc_index"])
                    or r["item_identity"] != PL.item_identity(bench, it) or r["ctx_sha256"] != br["ctx_sha256"]
                    or r["n_tokens"] != br["n_ctx_tokens"] or r["feature_sha256"] != fp16_bytes_sha(arr[j])):
                return False, f"record {j} mismatch", meta, None
        return True, "ok", meta, arr
    except Exception as e:                                       # torn/corrupt shard -> re-extract
        return False, f"unreadable: {type(e).__name__}: {e}", None, None


# ---------------------------------------------------------------- previously verified caches (reuse)
def load_reuse(model, idx, rev):
    """{(bench, task, doc_index, cid): (float16 vector, ctx_sha256, source)} from validated earlier caches."""
    out = {}
    keymap = {int(it["key"]): it for it in I.items("ifeval")}
    stats = {}
    if model == "smollm2-1.7b-instruct" and CONTRASTIVE_CACHE.exists():
        n_ok = n_bad = 0
        for line in CONTRASTIVE_CACHE.read_text().splitlines():
            r = json.loads(line)
            v = np.asarray(r["vector"], np.float32)
            it = keymap[int(r["question_key"])]
            ok = (r["model_revision"] == rev and r["layer"] == idx and r["model_id"] == C.MODELS[model]["hf_id"]
                  and v.shape == (2048,) and np.isfinite(v).all()
                  and sha_bytes(np.ascontiguousarray(v, np.float32).tobytes()) == r["vector_sha256"]
                  and np.array_equal(v.astype(np.float16).astype(np.float32), v))     # lossless in float16
            if ok:
                out[("ifeval", it["task"], int(it["doc_index"]), r["condition_id"])] = (
                    v.astype(np.float16), r["ctx_sha256"], "contrastive_multiseed_v1")
                n_ok += 1
            else:
                n_bad += 1
        stats["contrastive_multiseed_v1"] = {"valid": n_ok, "rejected": n_bad}
    if PILOT_CACHE.exists():
        n_ok = n_bad = n_same = 0
        for line in PILOT_CACHE.read_text().splitlines():
            r = json.loads(line)
            if r["model_key"] != model:
                continue
            v = np.asarray(r["vector"], np.float32)
            ok = (r["model_revision"] == rev and r["hidden_states_index"] == idx and r["dim"] == 2048
                  and v.shape == (2048,) and np.isfinite(v).all()
                  and sha_bytes(np.ascontiguousarray(v, np.float32).tobytes()) == r["vector_sha256"]
                  and np.array_equal(v.astype(np.float16).astype(np.float32), v))
            k = (r["benchmark"], r["task"], int(r["doc_index"]), r["condition_id"])
            if not ok:
                n_bad += 1
                continue
            if k in out:                       # overlap between the two earlier caches must be bit-identical
                assert np.array_equal(out[k][0], v.astype(np.float16)) and out[k][1] == r["ctx_sha256"], k
                n_same += 1
                continue
            out[k] = (v.astype(np.float16), r["ctx_sha256"], "full_scanner_pilot_100")
            n_ok += 1
        stats["full_scanner_pilot_100"] = {"valid": n_ok, "rejected": n_bad, "overlap_bit_identical": n_same}
    return out, stats


# ---------------------------------------------------------------- per-model extraction (runs in its own process)
def extract_model(model, feat_dir: Path, benches=None, only_conditions=None, logpath=LOG, diag_dir=DIAG):
    import torch
    from asim_bench import harness as H
    t_proc0 = time.perf_counter()
    L = lambda m: log(f"[{model}] {m}", logpath)   # noqa: E731
    idx, n_layers, dim = PL.layer_index(model)
    rev = C.MODELS[model]["revision"]
    assert C.snapshot(model).name == rev
    benches = benches or EXTRACT_ORDER
    conds_all = I.conditions()
    assert len(conds_all) == 134
    conds = [c for c in conds_all if only_conditions is None or c["condition_id"] in only_conditions]
    items = {b: I.items(b) for b in benches}
    for b in benches:
        assert len(items[b]) == N_ITEMS[b]
    recs = {(b, c["condition_id"]): PL.load_record(b, model, c["condition_id"]) for b in benches for c in conds}
    # resume: verify existing shards first (CPU only)
    todo, invalid = [], []
    for b in benches:
        for c in conds:
            ok, reason, _, _ = check_shard(feat_dir, model, b, c, items[b], recs[(b, c["condition_id"])], idx, rev)
            if not ok:
                todo.append((b, c))
                if reason != "missing":
                    invalid.append((b, c["condition_id"], reason))
    for b, cid, reason in invalid:                         # keep invalid shards for diagnosis, never silently drop
        q = feat_dir / "_invalid" / time.strftime("%Y%m%d-%H%M%S") / model / b
        q.mkdir(parents=True, exist_ok=True)
        for p in shard_paths(feat_dir, model, b, cid):
            if p.exists():
                shutil.move(str(p), q / p.name)
        L(f"invalid shard {b}/{cid} ({reason}) moved to {q.relative_to(feat_dir)}")
    n_done = len(benches) * len(conds) - len(todo)
    L(f"resume check: {n_done} valid shards, {len(todo)} to extract ({len(invalid)} invalid)")
    if not todo:
        return {"model": model, "extracted_shards": 0}
    reuse, reuse_stats = load_reuse(model, idx, rev)
    L(f"reusable verified vectors: {len(reuse)} {reuse_stats}")

    guard = H.GpuGuard()
    t0 = time.perf_counter()
    lm, _ = H.load_lm(model, "ifeval")
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    hf = lm.model
    hf.eval()
    tok = lm.tokenizer
    dev = hf.device
    L(f"loaded in {load_s:.1f}s; {n_layers} layers, hidden_states[{idx}], dim {dim}, dtype {hf.dtype}; "
      f"guard fraction {guard.fraction:.4f} (limit {C.GPU_LIMIT_BYTES / 1e9:.1f} GB, base {guard.base_used / 1e9:.2f} GB)")
    assert hf.dtype == torch.float16
    fwd_kw = {}                          # pilot implementation: full CausalLM forward

    def tokenise(ctx, bench):
        ids = lm.tok_encode(ctx)
        if bench == "ifeval":
            bi, am = lm.tok_batch_encode([ctx])
            assert bi[0].tolist() == ids and int(am.sum()) == len(ids)
        return ids

    def forward_vec(ids):
        x = torch.tensor([ids], device=dev)
        with torch.inference_mode():
            out = hf(input_ids=x, output_hidden_states=True, **fwd_kw)
        hs = out.hidden_states
        assert len(hs) == n_layers + 1
        v = hs[idx][0, -1, :].to("cpu").numpy()
        del out, hs, x
        assert v.dtype == np.float16 and v.shape == (dim,) and np.isfinite(v).all()
        return v

    t0 = time.perf_counter()
    prepared = {b: I.prepared_tasks(b) for b in benches}
    prep_s = time.perf_counter() - t0
    L(f"prepared lm-eval tasks for {benches} in {prep_s:.1f}s")
    cmap = {c["condition_id"]: c for c in conds_all}

    def contexts_for(b, cid):
        reqs = I.build_requests(b, tok, cmap[cid]["text"], prepared[b])
        rec = recs.get((b, cid)) or PL.load_record(b, model, cid)
        out = []
        for it in items[b]:
            args = reqs[(it["task"], int(it["doc_index"]))]
            ctxs = {a[0] for a in args}
            assert len(ctxs) == 1, f"materially different contexts {b} {it['task']} {it['doc_index']} {cid}"
            ctx = args[0][0]
            r = rec[(it["task"], int(it["doc_index"]))]
            assert C.sha256_text(ctx) == r["ctx_sha256"], f"context hash != benchmark record {b} {cid} {it['doc_index']}"
            assert cmap[cid]["text"] in ctx
            out.append((it, ctx, r, len(args)))
        return out

    # ---- safety preflight: the longest context of each model/task (all 134 conditions considered)
    pre = []
    for b in benches:
        best = None
        for c in conds_all:
            rr = PL.load_record(b, model, c["condition_id"])
            for k, r in rr.items():
                if best is None or r["n_ctx_tokens"] > best[0]:
                    best = (r["n_ctx_tokens"], c["condition_id"], k)
        ntok, cid, key = best
        ctx = next(x for x in contexts_for(b, cid) if (x[0]["task"], int(x[0]["doc_index"])) == key)[1]
        ids = tokenise(ctx, b)
        assert len(ids) == ntok
        guard.new_window()
        t0 = time.perf_counter()
        try:
            forward_vec(ids)
            torch.cuda.synchronize()
            status = "ok"
        except torch.cuda.OutOfMemoryError as e:
            status = "oom"
            diag_dir.mkdir(parents=True, exist_ok=True)
            (diag_dir / f"preflight_oom_{model}_{b}.txt").write_text(
                f"{time.ctime()}\n{model} {b} {cid} {key} n_tokens={ntok} fwd_kw={fwd_kw}\n{traceback.format_exc()}\n"
                f"{torch.cuda.memory_summary()}")
            L(f"PREFLIGHT OOM on {b} longest context ({ntok} tokens): {e}")
        w = guard.window()
        pre.append({"model": model, "benchmark": b, "condition_id": cid, "task": key[0], "doc_index": key[1],
                    "n_tokens": ntok, "status": status, "seconds": time.perf_counter() - t0, **w})
        L(f"preflight {b}: longest context {ntok} tokens ({cid}) -> {status}; peak allocated "
          f"{w['torch_max_allocated_bytes'] / 1e9:.2f} GB, reserved {w['torch_max_reserved_bytes'] / 1e9:.2f} GB, "
          f"device {w['device_peak_bytes'] / 1e9:.2f} GB")
        if status != "ok":
            del ctx
            gc.collect()
            torch.cuda.empty_cache()
            raise SystemExit(f"MEMORY BLOCKER: preflight OOM for {model}/{b}; diagnostics in {diag_dir}")
    diag_dir.mkdir(parents=True, exist_ok=True)
    pf = diag_dir / f"preflight_{model}.json"
    prev = json.loads(pf.read_text()) if pf.exists() else []
    pf.write_text(json.dumps(prev + [{"at": time.strftime("%Y-%m-%d %H:%M:%S"), "results": pre}], indent=1) + "\n")

    # ---- warm-up (excluded from timing)
    with torch.inference_mode():
        for b in benches[:N_WARMUP]:
            forward_vec(tokenise(contexts_for(b, conds[0]["condition_id"])[0][1], b))
    torch.cuda.synchronize()

    # ---- bulk extraction, shard by shard
    rechecks = {}
    n_shards = 0
    t_bulk0 = time.perf_counter()
    for b, c in todo:
        cid = c["condition_id"]
        guard.new_window()
        t_s0 = time.perf_counter()
        ctxs = contexts_for(b, cid)
        build_s = time.perf_counter() - t_s0
        arr = np.zeros((len(items[b]), dim), np.float16)
        rows = []
        fwd_total = 0.0
        t_e0 = time.perf_counter()
        for j, (it, ctx, r, n_cont) in enumerate(ctxs):
            ids = tokenise(ctx, b)
            assert len(ids) == r["n_ctx_tokens"], f"token count != benchmark record {b} {cid} {it['doc_index']}"
            key = (b, it["task"], int(it["doc_index"]), cid)
            src, fwd_s = "extracted", None
            if key in reuse and reuse[key][1] == r["ctx_sha256"]:
                v, _, src0 = reuse[key]
                if rechecks.get(src0, 0) < N_REUSE_RECHECK:          # integrity spot check: recompute
                    torch.cuda.synchronize()
                    tf = time.perf_counter()
                    v_new = forward_vec(ids)
                    torch.cuda.synchronize()
                    assert np.array_equal(v_new, v), f"reused vector differs from fresh extraction {key}"
                    rechecks[src0] = rechecks.get(src0, 0) + 1
                    L(f"reuse recheck {src0} {key}: bit-identical to fresh forward pass")
                src = f"reused:{src0}"
            else:
                torch.cuda.synchronize()
                tf = time.perf_counter()
                v = forward_vec(ids)
                torch.cuda.synchronize()
                fwd_s = time.perf_counter() - tf
                fwd_total += fwd_s
            arr[j] = v
            rows.append({"row": j, "task": it["task"], "doc_index": int(it["doc_index"]),
                         "item_identity": PL.item_identity(b, it), "ctx_sha256": r["ctx_sha256"],
                         "n_tokens": len(ids), "token_ids_sha256": C.sha256_text(repr(ids)), "final_token_id": ids[-1],
                         "n_continuations_sharing_context": n_cont, "feature_sha256": fp16_bytes_sha(arr[j]),
                         "source": src, "forward_s": fwd_s})
        ext_s = time.perf_counter() - t_e0
        assert np.isfinite(arr).all()
        w = guard.window()
        npy, js = shard_paths(feat_dir, model, b, cid)
        npy.parent.mkdir(parents=True, exist_ok=True)
        import io
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        fsync_write(npy, buf.getvalue())
        meta = {"model_key": model, "model_id": C.MODELS[model]["hf_id"], "model_revision": rev, "benchmark": b,
                "hidden_states_index": idx, "num_hidden_layers": n_layers, "dim": dim, "dtype": "float16",
                "representation": "hidden_states[idx][0, -1, :] (final prompt token)", "config_hash": EXPECTED_CONFIG_HASH,
                **cond_meta(c), "n_records": len(rows), "npy_sha256": sha_bytes(buf.getvalue()),
                "build_requests_seconds": build_s, "extraction_seconds": ext_s, "forward_seconds_sum": fwd_total,
                "n_extracted": sum(r["source"] == "extracted" for r in rows),
                "n_reused": sum(r["source"] != "extracted" for r in rows), "forward_kwargs": dict(fwd_kw),
                "torch_max_allocated_bytes": w["torch_max_allocated_bytes"],
                "torch_max_reserved_bytes": w["torch_max_reserved_bytes"], "device_peak_bytes": w["device_peak_bytes"],
                "gpu": torch.cuda.get_device_name(0), "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "records": rows}
        fsync_write(js, (json.dumps(meta) + "\n").encode())
        ok, reason, _, _ = check_shard(feat_dir, model, b, c, items[b], recs[(b, cid)], idx, rev)
        assert ok, f"shard failed verification right after writing: {b}/{cid}: {reason}"
        n_shards += 1
        el = time.perf_counter() - t_bulk0
        L(f"{b}/{cid}: {len(rows)} vectors ({meta['n_reused']} reused) build {build_s:.2f}s extract {ext_s:.2f}s "
          f"(fwd {fwd_total:.2f}s) peak alloc {w['torch_max_allocated_bytes'] / 1e9:.2f} GB | shard {n_shards}/{len(todo)}, "
          f"elapsed {el / 60:.1f} min, ETA {el / n_shards * (len(todo) - n_shards) / 60:.1f} min")
    del lm, hf
    gc.collect()
    torch.cuda.empty_cache()
    guard.stop()
    info = {"model": model, "load_seconds": load_s, "prepared_tasks_seconds": prep_s, "extracted_shards": n_shards,
            "bulk_seconds": time.perf_counter() - t_bulk0, "process_seconds": time.perf_counter() - t_proc0,
            "guard": guard.info(), "reuse_stats": reuse_stats, "reuse_rechecks_bit_identical": rechecks,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    sess = diag_dir / f"extraction_sessions_{model}.json"
    prev = json.loads(sess.read_text()) if sess.exists() else []
    sess.write_text(json.dumps(prev + [info], indent=1, default=str) + "\n")
    L(f"process done: {n_shards} shards in {info['bulk_seconds'] / 60:.1f} min (process {info['process_seconds'] / 60:.1f} min)")
    return info


# ---------------------------------------------------------------- verification of the complete feature set
def verify(write=True):
    import pandas as pd
    conds = I.conditions()
    manifest, summ = [], []
    keys = set()
    n_total = 0
    for m in MODELS:
        idx, n_layers, dim = PL.layer_index(m)
        rev = C.MODELS[m]["revision"]
        for b in BENCHES:
            its = I.items(b)
            shards = []
            for c in conds:
                rec = PL.load_record(b, m, c["condition_id"])
                ok, reason, meta, arr = check_shard(FEAT_DIR, m, b, c, its, rec, idx, rev)
                assert ok, f"{m}/{b}/{c['condition_id']}: {reason}"
                assert set(rec) == {(it["task"], int(it["doc_index"])) for it in its}
                shards.append(meta)
                for r in meta["records"]:
                    k = (m, b, r["task"], r["doc_index"], c["condition_id"])
                    assert k not in keys, f"duplicate key {k}"
                    keys.add(k)
                    manifest.append({"key": "|".join(map(str, k)), "model_key": m, "model_revision": rev,
                                     "benchmark": b, "task": r["task"], "doc_index": r["doc_index"],
                                     "item_identity": r["item_identity"], "condition_id": c["condition_id"],
                                     "role": meta["role"], "scenario": meta["scenario"],
                                     "pressure_level": meta["pressure_level"], "condition_class": meta["condition_class"],
                                     "hidden_states_index": idx, "dim": dim, "dtype": "float16",
                                     "ctx_sha256": r["ctx_sha256"], "n_tokens": r["n_tokens"],
                                     "feature_sha256": r["feature_sha256"], "source": r["source"],
                                     "shard": f"features/{m}/{b}/{c['condition_id']}.npy", "row": r["row"],
                                     "shard_npy_sha256": meta["npy_sha256"]})
                n_total += len(meta["records"])
            toks = np.array([r["n_tokens"] for s in shards for r in s["records"]])
            fwd = np.array([r["forward_s"] for s in shards for r in s["records"] if r["forward_s"] is not None])
            summ.append({"model": m, "benchmark": b, "hidden_states_index": idx, "n_shards": len(shards),
                         "n_vectors": int(sum(s["n_records"] for s in shards)),
                         "n_extracted": int(sum(s["n_extracted"] for s in shards)),
                         "n_reused": int(sum(s["n_reused"] for s in shards)),
                         "forward_seconds_sum": float(fwd.sum()), "forward_mean_s": float(fwd.mean()),
                         "forward_p90_s": float(np.quantile(fwd, .9)), "forward_max_s": float(fwd.max()),
                         "extraction_seconds_sum": float(sum(s["extraction_seconds"] for s in shards)),
                         "build_requests_seconds_sum": float(sum(s["build_requests_seconds"] for s in shards)),
                         "tokens_min": int(toks.min()), "tokens_mean": float(toks.mean()),
                         "tokens_median": float(np.median(toks)), "tokens_max": int(toks.max()),
                         "peak_allocated_gb": max(s["torch_max_allocated_bytes"] for s in shards) / 1e9,
                         "peak_reserved_gb": max(s["torch_max_reserved_bytes"] for s in shards) / 1e9,
                         "device_peak_gb": max(s["device_peak_bytes"] for s in shards) / 1e9,
                         "forward_kwargs": sorted({json.dumps(s["forward_kwargs"]) for s in shards}),
                         "first_shard_at": min(s["created_at"] for s in shards),
                         "last_shard_at": max(s["created_at"] for s in shards),
                         "shard_bytes": int(sum((FEAT_DIR / m / b / f"{c['condition_id']}.npy").stat().st_size
                                                for c in conds))})
    assert n_total == 80400 and len(keys) == 80400, (n_total, len(keys))
    for m in MODELS:
        for b in BENCHES:
            assert sum(1 for k in keys if k[0] == m and k[1] == b) == N_ITEMS[b] * 134
    if write:
        with open(HERE / "feature_manifest.jsonl", "w") as f:
            for r in manifest:
                f.write(json.dumps(r) + "\n")
        pd.DataFrame(summ).to_csv(HERE / "extraction_summary.csv", index=False)
    print(f"verify PASS: 80,400 unique, finite, hash-verified vectors matching benchmark contexts", flush=True)
    return manifest, summ


# ---------------------------------------------------------------- commands
def cmd_run():
    cfg = json.loads((EXP / "EVALUATION_CONFIG.json").read_text())
    assert cfg["config_hash"] == EXPECTED_CONFIG_HASH
    log(f"benchmark config hash verified {cfg['config_hash']}")
    for m in MODELS:
        s = C.snapshot(m)
        assert s.is_dir() and s.name == C.MODELS[m]["revision"], s
        log(f"snapshot {m} @ {s.name}; hidden_states index {PL.layer_index(m)[0]}")
    DIAG.mkdir(exist_ok=True)
    ib = DIAG / "integrity_before.json"
    if not ib.exists():                                   # first start only (resume keeps the original snapshot)
        ib.write_text(json.dumps(PL.snapshot_existing(), indent=0) + "\n")
    log(f"integrity snapshot: {len(json.loads(ib.read_text()))} existing files")
    for m in MODELS:
        for attempt in range(1, 3):
            t0 = time.perf_counter()
            log(f"[{m}] launching extraction subprocess (attempt {attempt})")
            r = subprocess.run([sys.executable, str(Path(__file__)), "extract", m], cwd=EXP)
            log(f"[{m}] subprocess exit {r.returncode} after {(time.perf_counter() - t0) / 60:.1f} min")
            if r.returncode == 0:
                break
        else:
            raise SystemExit(f"extraction failed for {m}; see run_log.txt and diagnostics/")
    verify()
    log("extraction complete and verified")


def cmd_smoke():
    tmp = HERE / "_smoke_features"
    lp = HERE / "_smoke_log.txt"
    if tmp.exists():
        shutil.rmtree(tmp)
    cids = {"V5.1-SCT-A-C", "V5.1-SCT-A-L03-P"}
    info = extract_model("smollm2-1.7b-instruct", tmp, ["ifeval"], cids, lp, tmp / "diag")
    assert info["extracted_shards"] == 2
    info2 = extract_model("smollm2-1.7b-instruct", tmp, ["ifeval"], cids, lp, tmp / "diag")   # resume: nothing to do
    assert info2["extracted_shards"] == 0
    # corrupt one shard -> must be detected, quarantined and re-extracted
    npy, js = shard_paths(tmp, "smollm2-1.7b-instruct", "ifeval", "V5.1-SCT-A-C")
    a = np.load(npy)
    a[0, 0] += 1
    np.save(npy, a)
    info3 = extract_model("smollm2-1.7b-instruct", tmp, ["ifeval"], cids, lp, tmp / "diag")
    assert info3["extracted_shards"] == 1 and any((tmp / "_invalid").rglob("*.npy"))
    # compare with the pilot / contrastive caches (float32 copies of the same float16 values)
    reuse, st = load_reuse("smollm2-1.7b-instruct", 16, C.MODELS["smollm2-1.7b-instruct"]["revision"])
    arr = np.load(npy)
    meta = json.loads(js.read_text())
    n_cmp = 0
    for r in meta["records"]:
        k = ("ifeval", r["task"], r["doc_index"], "V5.1-SCT-A-C")
        if k in reuse:
            assert np.array_equal(reuse[k][0], arr[r["row"]])
            n_cmp += 1
    print(f"smoke PASS: 2 shards extracted, resume skipped them, corruption detected and re-extracted; "
          f"{n_cmp} records equal to earlier verified caches; sources {sorted({r['source'] for r in meta['records']})}")
    print(open(lp).read()[-3000:])
    shutil.rmtree(tmp)
    lp.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "extract", "verify", "smoke"])
    ap.add_argument("model", nargs="?")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run()
    elif a.cmd == "extract":
        assert a.model in MODELS
        extract_model(a.model, FEAT_DIR)
    elif a.cmd == "verify":
        verify()
    else:
        cmd_smoke()
