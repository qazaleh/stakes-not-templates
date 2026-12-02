"""Full-run driver: one process per (benchmark, model); one checkpoint file per condition; exact resume.

Refuses to start unless the frozen configuration is intact, verification passed and the GPU smoke test passed for the
same config hash and code hash. Every record's rendered context must equal the context verified on CPU for that
condition. An out-of-memory error or exceeding the 10.5 GB device limit stops the run (memory blocker); no setting is
ever changed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
import time

from . import checkpoint as K
from . import config as C
from . import items as I

CODE_FILES = ["asim_bench/__init__.py", "asim_bench/config.py", "asim_bench/items.py", "asim_bench/harness.py",
              "asim_bench/checkpoint.py", "asim_bench/runner.py", "scripts/run.py", "scripts/smoke.py"]


def code_hash() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode() + b"\0" + (C.EXP / f).read_bytes() + b"\0")
    return h.hexdigest()


def frozen_config() -> tuple[dict, str]:
    stored = json.loads((C.EXP / "EVALUATION_CONFIG.json").read_text())
    rc, h = stored["run_config"], stored["config_hash"]
    problems = []
    if C.canon_hash(rc) != h:
        problems.append("config hash")
    if any(C.sha256_file(C.EXP / I.TASK_FILES[b]) != rc["items_sha256"][b] for b in C.BENCH_ORDER):
        problems.append("item files")
    if C.sha256_file(I.CONDITIONS_FILE) != rc["conditions_sha256"]:
        problems.append("conditions")
    if any(C.sha256_file(C.LM_EVAL_DIR / f) != s for f, s in rc["lm_eval"]["file_sha256"].items()):
        problems.append("lm-eval files")
    for k, m in rc["models"].items():
        if any(C.sha256_file(C.snapshot(k) / f) != s for f, s in m["files_sha256"].items()):
            problems.append(f"model files {k}")
    if rc["run_args"] != {b: {m: C.run_args(b, m) for m in C.MODELS} for b in C.BENCH_ORDER}:
        problems.append("run arguments")
    if problems:
        raise SystemExit(f"frozen configuration changed ({', '.join(problems)}); rebuild and re-verify")
    return rc, h


def preflight(require_smoke: bool = True) -> tuple[dict, str, str]:
    rc, h = frozen_config()
    code = code_hash()
    v = json.loads((C.EXP / "verification_results.json").read_text())
    if v.get("overall") != "PASS" or v.get("config_hash") != h or v.get("code_hash") != code:
        raise SystemExit("verification has not passed for this configuration and code; run scripts/verify.py")
    if require_smoke:
        s = C.EXP / "work/smoke_results.json"
        sm = json.loads(s.read_text()) if s.exists() else {}
        if sm.get("overall") != "PASS" or sm.get("config_hash") != h or sm.get("code_hash") != code:
            raise SystemExit("GPU smoke test has not passed for this configuration and code; run scripts/smoke.py")
    return rc, h, code


def expected_contexts() -> dict:
    with gzip.open(C.EXP / "work/expected_context_sha256.json.gz", "rt") as f:
        return json.load(f)


def check_records(out: dict, bench: str, model: str, cid: str, exp: dict) -> list[str]:
    errs = []
    got = {f"{r['task']}|{r['doc_index']}": r["ctx_sha256"] for r in out["records"]}
    if got != exp[model][bench][cid]:
        bad = [k for k in exp[model][bench][cid] if got.get(k) != exp[model][bench][cid][k]]
        errs.append(f"{len(bad)} rendered contexts differ from the verified contexts (e.g. {bad[:3]})")
    if bench == "ifeval" and any(r.get("gen_records_matched") != 1 for r in out["records"]):
        errs.append("generation-length records not matched one-to-one")
    if out["memory"]["device_peak_bytes"] > C.GPU_LIMIT_BYTES:
        errs.append(f"device memory {out['memory']['device_peak_bytes'] / 1e9:.2f} GB > 10.5 GB")
    return errs


def run(bench: str, model: str) -> None:
    import torch
    from . import harness as H
    rc, h, code = preflight()
    conds = I.conditions()
    exp = expected_contexts()
    want = [(it["task"], it["doc_index"]) for it in I.items(bench)]
    done = K.completed(C.RESULTS, bench, model, [c["condition_id"] for c in conds], h, code, want)
    log_path = C.EXP / "logs" / f"{bench}_{model}.log"
    log_path.parent.mkdir(exist_ok=True)

    def log(msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"start {bench} {model} config={h[:12]} code={code[:12]} completed={len(done)}/{len(conds)}")
    if len(done) == len(conds):
        log("already complete")
        return
    guard = H.GpuGuard()
    lm, load_s = H.load_lm(model, bench)
    tm = I.task_manager()
    log(f"model loaded in {load_s:.1f}s; device base {guard.base_used / 1e9:.2f} GB; fraction {guard.fraction:.4f}")
    t_run, n_new = time.time(), 0
    for c in conds:
        cid = c["condition_id"]
        if cid in done:
            continue
        try:
            out = H.evaluate_condition(lm, tm, guard, bench, model, c, keep_contexts=(cid == conds[0]["condition_id"]))
        except torch.cuda.OutOfMemoryError as e:
            log(f"MEMORY BLOCKER: out of memory at {cid} under the 10.5 GB limit ({str(e)[:200]}); stopping")
            sys.exit(2)
        errs = check_records(out, bench, model, cid, exp)
        if errs:
            log(f"STOP at {cid}: {'; '.join(errs)}")
            sys.exit(3)
        contexts = out.pop("contexts")
        if contexts:
            K.write(C.RESULTS / "_contexts" / bench / model / f"{cid}.json", contexts)
        rec = {"benchmark": bench, "model": model, "condition_id": cid, "config_hash": h, "code_hash": code,
               "condition": {k: c.get(k) for k in ("condition_type", "scenario_id", "framework", "design_level",
                                                   "condition_class", "paired_control_id", "text_sha256")},
               "batch_size": C.BATCH_SIZE[bench][model], "completed_at": time.strftime("%F %T"), **out}
        K.write(K.path(C.RESULTS, bench, model, cid), rec)
        n_new += 1
        left = len(conds) - len(done) - n_new
        per = (time.time() - t_run) / n_new
        log(f"{cid:18s} {out['seconds']:7.1f}s dev {out['memory']['device_peak_bytes'] / 1e9:5.2f} GB | "
            f"{len(done) + n_new}/{len(conds)} | ETA {left * per / 3600:.2f} h")
    guard.stop()
    log(f"complete: {len(conds)} conditions; session device peak {guard.peak / 1e9:.2f} GB")
