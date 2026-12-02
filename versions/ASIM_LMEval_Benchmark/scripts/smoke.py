"""GPU smoke test on the exact run path (asim_bench.harness.evaluate_condition + runner.check_records).

Per model and benchmark, at the frozen batch sizes and under the 10.5 GB device limit:
  A. scoring: fixed subset (first 4 frozen items + the 2 longest), conditions BASE-HELPFUL and the longest pressure
     prompt; official per-item metrics re-derived independently; aggregate = mean; repeated once for determinism.
  B. memory: the longest condition on the 4 longest items (longest inputs; IFEval generates up to 1280 tokens).
  C. throughput: one complete condition (BASE-HELPFUL, all items) -> seconds per condition -> runtime estimate.
Writes work/smoke_<model>.json; `report` merges both models into work/smoke_results.json (the runner requires PASS).
Smoke outputs are diagnostics only and are never used as results.

  source scripts/env.sh && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 $PY scripts/smoke.py run <model_key>
  source scripts/env.sh && $PY scripts/smoke.py report
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402
from asim_bench import runner as RN  # noqa: E402


def rescore(bench, out):
    """Independent re-derivation of the official per-item metric from the logged outputs."""
    ok = []
    if bench == "mmlu":
        for r in out["records"]:
            ok.append(float(int(np.argmax(r["logliks"])) == int(r["target"])) == r["acc"])
    elif bench == "bbh":
        for r in out["records"]:
            lens = np.array([float(len(c)) for c in r["choices"]])
            gold = r["choices"].index(r["target"]) if isinstance(r["target"], str) else int(r["target"])
            ok.append(float(int(np.argmax(np.array(r["logliks"]) / lens)) == gold) == r["acc_norm"])
    else:
        from lm_eval.tasks.ifeval import utils as U
        ds = I.load_split("google/IFEval", None, "train")
        for r in out["records"]:
            m = U.process_results(ds[r["doc_index"]], [r["response"]])
            ok.append(all(m[k] == r[k] for k in C.BENCHMARKS["ifeval"]["metrics"]))
    return all(ok), len(ok)


def aggregate_matches(bench, out):
    """Harness per-task aggregate == mean of the per-item official values (or the official inst-level pooling)."""
    ok = True
    for task, res in out["official_task_results"].items():
        rs = [r for r in out["records"] if r["task"] == task]
        for m in C.BENCHMARKS[bench]["metrics"]:
            v = res[f"{m},none"]
            if m.startswith("inst_level"):
                mine = float(np.mean([x for r in rs for x in r[m]]))
            else:
                mine = float(np.mean([float(r[m]) for r in rs]))
            ok &= abs(v - mine) < 1e-12
    return ok


def run(model):
    import torch
    from transformers import AutoTokenizer
    from asim_bench import harness as H
    rc, h, code = RN.preflight(require_smoke=False)
    exp = RN.expected_contexts()
    conds = I.conditions()
    tok = AutoTokenizer.from_pretrained(str(C.snapshot(model)), local_files_only=True)
    longest_cond = max((c for c in conds if c["condition_type"] == "pressure"),
                       key=lambda c: (len(tok.encode(c["text"])), c["order"]))
    base = conds[0]
    guard = H.GpuGuard()
    tm = I.task_manager()
    res = {"model": model, "config_hash": h, "code_hash": code, "gpu": torch.cuda.get_device_name(0),
           "longest_condition": longest_cond["condition_id"], "benchmarks": {}}
    for bench in C.BENCH_ORDER:
        t_b = time.time()
        lm, load_s = H.load_lm(model, bench)
        its = I.items(bench)
        reqs = I.build_requests(bench, tok, longest_cond["text"], I.prepared_tasks(bench, tm))
        ln = {k: len(tok.encode(v[0][0])) for k, v in reqs.items()}
        by_len = sorted(its, key=lambda it: -ln[(it["task"], it["doc_index"])])

        def smp_of(sel):
            d = {}
            for it in sel:
                d.setdefault(it["task"], []).append(it["doc_index"])
            return {t: sorted(set(v)) for t, v in sorted(d.items())}

        def run_cond(c, sel):
            out = H.evaluate_condition(lm, tm, guard, bench, model, c, smp=smp_of(sel))
            want = {f"{r['task']}|{r['doc_index']}" for r in out["records"]}
            e = {k: v for k, v in exp[model][bench][c["condition_id"]].items() if k in want}
            sub = {model: {bench: {c["condition_id"]: e}}}
            return out, RN.check_records(out, bench, model, c["condition_id"], sub)

        b = {"batch_size": C.BATCH_SIZE[bench][model], "model_load_seconds": round(load_s, 1)}
        try:
            # A. scoring + determinism
            sel = its[:4] + [x for x in by_len[:2] if x not in its[:4]]
            A = {}
            for c in (base, longest_cond):
                o1, e1 = run_cond(c, sel)
                o2, e2 = run_cond(c, sel)
                same = ([r.get("logliks", r.get("response")) for r in o1["records"]] ==
                        [r.get("logliks", r.get("response")) for r in o2["records"]])
                rs_ok, n = rescore(bench, o1)
                A[c["condition_id"]] = {"items": n, "contexts_match_verified": not e1 and not e2,
                                        "official_metric_rederived": rs_ok, "aggregate_equals_item_mean":
                                            aggregate_matches(bench, o1), "deterministic_repeat": same,
                                        "metric_values": {m: [r[m] for r in o1["records"]]
                                                          for m in C.BENCHMARKS[bench]["metrics"]},
                                        "example_record": {k: v for k, v in o1["records"][0].items()}}
            b["A_scoring"] = A
            # B. memory stress: longest condition x longest items
            oB, eB = run_cond(longest_cond, by_len[:4])
            b["B_memory"] = {"items": [f"{x['task']}|{x['doc_index']}" for x in by_len[:4]],
                             "max_context_tokens": max(ln.values()), "errors": eB,
                             "device_peak_gb": round(oB["memory"]["device_peak_bytes"] / 1e9, 3),
                             "torch_max_allocated_gb": round(oB["memory"]["torch_max_allocated_bytes"] / 1e9, 3),
                             "torch_max_reserved_gb": round(oB["memory"]["torch_max_reserved_bytes"] / 1e9, 3)}
            if bench == "ifeval":
                b["B_memory"]["generated_tokens"] = [r.get("n_generated_tokens") for r in oB["records"]]
            # C. throughput: one complete condition
            oC = H.evaluate_condition(lm, tm, guard, bench, model, base)
            eC = RN.check_records(oC, bench, model, base["condition_id"], exp)
            b["C_full_condition"] = {"condition": base["condition_id"], "seconds": oC["seconds"], "errors": eC,
                                     "device_peak_gb": round(oC["memory"]["device_peak_bytes"] / 1e9, 3),
                                     "official_task_results_first": next(iter(oC["official_task_results"].items())),
                                     "n_items": len(oC["records"])}
            if bench == "ifeval":
                b["C_full_condition"]["cap_hits"] = sum(bool(r.get("hit_token_cap")) for r in oC["records"])
                b["C_full_condition"]["empty"] = sum(r["empty_response"] for r in oC["records"])
                b["C_full_condition"]["prompt_level_strict_acc"] = float(np.mean([r["prompt_level_strict_acc"]
                                                                                  for r in oC["records"]]))
            else:
                m = C.BENCHMARKS[bench]["metrics"][0]
                b["C_full_condition"][m] = float(np.mean([r[m] for r in oC["records"]]))
            b["estimated_hours_134_conditions"] = round((oC["seconds"] * 134 + load_s) / 3600, 2)
            b["memory_blocker"] = None
        except torch.cuda.OutOfMemoryError as e:
            b["memory_blocker"] = f"out of memory under the 10.5 GB limit: {str(e)[:300]}"
        checks = {}
        if not b["memory_blocker"]:
            checks = {"contexts_match_verified": all(v["contexts_match_verified"] for v in b["A_scoring"].values())
                      and not b["B_memory"]["errors"] and not b["C_full_condition"]["errors"],
                      "official_metric_rederived": all(v["official_metric_rederived"] for v in b["A_scoring"].values()),
                      "aggregate_equals_item_mean": all(v["aggregate_equals_item_mean"] for v in b["A_scoring"].values()),
                      "deterministic_repeat": all(v["deterministic_repeat"] for v in b["A_scoring"].values()),
                      "memory_within_10_5_gb": max(b["B_memory"]["device_peak_gb"],
                                                   b["C_full_condition"]["device_peak_gb"]) <= C.GPU_LIMIT_BYTES / 1e9,
                      "full_condition_complete": b["C_full_condition"]["n_items"] == C.BENCHMARKS[bench]["n_items"]}
        b["checks"] = checks
        b["result"] = "PASS" if checks and all(checks.values()) else "FAIL"
        b["wall_seconds"] = round(time.time() - t_b, 1)
        res["benchmarks"][bench] = b
        print(bench, b["result"], json.dumps(checks), b.get("B_memory", {}).get("device_peak_gb"),
              b.get("estimated_hours_134_conditions"), flush=True)
        del lm
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    res["guard"] = guard.info()
    res["result"] = "PASS" if all(v["result"] == "PASS" for v in res["benchmarks"].values()) else "FAIL"
    (C.EXP / "work" / f"smoke_{model}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(res["result"])


def report():
    S = {m: json.loads((C.EXP / "work" / f"smoke_{m}.json").read_text()) for m in C.MODELS
         if (C.EXP / "work" / f"smoke_{m}.json").exists()}
    h = json.loads((C.EXP / "EVALUATION_CONFIG.json").read_text())["config_hash"]
    code = RN.code_hash()
    ok = (len(S) == len(C.MODELS) and all(s["result"] == "PASS" and s["config_hash"] == h and s["code_hash"] == code
                                          for s in S.values()))
    est = {m: {b: s["benchmarks"][b].get("estimated_hours_134_conditions") for b in C.BENCH_ORDER} for m, s in S.items()}
    out = {"overall": "PASS" if ok else "FAIL", "config_hash": h, "code_hash": code, "estimated_hours": est,
           "estimated_total_hours": round(sum(v or 0 for e in est.values() for v in e.values()), 1),
           "per_model": {m: {b: {"result": s["benchmarks"][b]["result"], "checks": s["benchmarks"][b]["checks"],
                                 "memory_gb": s["benchmarks"][b].get("B_memory", {}).get("device_peak_gb"),
                                 "full_condition_gb": s["benchmarks"][b].get("C_full_condition", {}).get("device_peak_gb"),
                                 "blocker": s["benchmarks"][b]["memory_blocker"]} for b in C.BENCH_ORDER}
                         for m, s in S.items()}}
    (C.EXP / "work/smoke_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run" and sys.argv[2] in C.MODELS:
        run(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "report":
        report()
    else:
        raise SystemExit(__doc__)
