"""GPU side: one official simple_evaluate call per condition, with the device-memory limit enforced and measured.

Nothing here changes how the harness formats, generates or scores. The only additions are
  - torch.cuda.set_per_process_memory_fraction so that this process cannot push total device use above 10.5e9 bytes
    (an OOM is then reported as a memory blocker; no setting is ever reduced);
  - a background sampler of device-level memory (cudaMemGetInfo);
  - for generate_until, a pass-through wrapper around HFLM._model_generate that records, per sequence, how many
    tokens were generated and whether it ended with EOS or at max_gen_toks. Inputs and outputs are passed unchanged.
"""
from __future__ import annotations

import threading
import time

from . import config as C
from . import items as I


class GpuGuard:
    def __init__(self):
        import torch
        self.torch = torch
        self.dev = torch.device("cuda:0")
        torch.cuda.init()
        torch.zeros(1, device=self.dev)                       # create the CUDA context first
        free, total = torch.cuda.mem_get_info(self.dev)
        self.total, self.base_used = total, total - free
        self.fraction = (C.GPU_LIMIT_BYTES - self.base_used) / total
        if self.fraction <= 0:
            raise SystemExit(f"MEMORY BLOCKER: {self.base_used / 1e9:.2f} GB already in use on the device")
        torch.cuda.set_per_process_memory_fraction(self.fraction, self.dev)
        self.peak = self.window_peak = self.base_used
        self._stop = False
        self._t = threading.Thread(target=self._sample, daemon=True)
        self._t.start()

    def used(self) -> int:
        free, total = self.torch.cuda.mem_get_info(self.dev)
        return total - free

    def _sample(self):
        while not self._stop:
            try:
                u = self.used()
                self.peak, self.window_peak = max(self.peak, u), max(self.window_peak, u)
            except Exception:
                pass
            time.sleep(0.05)

    def new_window(self):
        self.torch.cuda.synchronize(self.dev)
        self.torch.cuda.reset_peak_memory_stats(self.dev)
        self.window_peak = self.used()

    def window(self) -> dict:
        self.torch.cuda.synchronize(self.dev)
        u = self.used()
        self.window_peak, self.peak = max(self.window_peak, u), max(self.peak, u)
        return {"device_peak_bytes": self.window_peak,
                "torch_max_allocated_bytes": self.torch.cuda.max_memory_allocated(self.dev),
                "torch_max_reserved_bytes": self.torch.cuda.max_memory_reserved(self.dev)}

    def info(self) -> dict:
        return {"total_bytes": self.total, "base_used_bytes": self.base_used, "fraction": self.fraction,
                "limit_bytes": C.GPU_LIMIT_BYTES, "device_peak_bytes": self.peak}

    def stop(self):
        self._stop = True


def load_lm(model_key: str, bench: str):
    from lm_eval.models.huggingface import HFLM
    t0 = time.time()
    lm = HFLM(pretrained=str(C.snapshot(model_key)), batch_size=C.BATCH_SIZE[bench][model_key], **C.HFLM_ARGS)
    return lm, time.time() - t0


class GenLog:
    """Pass-through recorder of generated-token counts (generate_until only)."""

    def __init__(self, lm, max_gen_toks: int):
        self.lm, self.max_gen, self.rows = lm, max_gen_toks, []
        gc = lm.model.generation_config
        eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
        self.eos = {int(x) for x in eos if x is not None} | {int(lm.tokenizer.eos_token_id)}
        self._orig = lm._model_generate
        lm._model_generate = self._wrapped

    def _wrapped(self, context, max_length, stop, **kw):
        out = self._orig(context=context, max_length=max_length, stop=stop, **kw)
        am = kw.get("attention_mask")
        L = context.shape[1]
        for i in range(context.shape[0]):
            ids = context[i][am[i].bool()].tolist() if am is not None else context[i].tolist()
            gen = out[i, L:].tolist()
            n, ended = len(gen), False
            for j, t in enumerate(gen):
                if t in self.eos:
                    n, ended = j, True
                    break
            self.rows.append({"ctx_sha256": C.sha256_text(repr(ids)), "n_generated_tokens": n, "ended_with_eos": ended,
                              "hit_token_cap": (not ended) and len(gen) >= self.max_gen})
        return out

    def ctx_key(self, context: str) -> str:
        ids, _ = self.lm.tok_batch_encode([context])
        return C.sha256_text(repr(ids[0].tolist()))


def _args(s):
    a = s["arguments"]
    if isinstance(a, dict):
        return [tuple(v[k] for k in sorted(v)) for _, v in sorted(a.items(), key=lambda kv: int(kv[0].split("_")[-1]))]
    return [tuple(x) for x in a]


def evaluate_condition(lm, tm, guard: GpuGuard, bench: str, model_key: str, cond: dict, smp=None,
                       keep_contexts: bool = False) -> dict:
    """One official simple_evaluate call. Returns the official aggregate results and compact per-item records."""
    from lm_eval import simple_evaluate
    smp = smp or I.samples(bench)
    genlog = GenLog(lm, C.BENCHMARKS[bench]["max_gen_toks"]) if bench == "ifeval" else None
    guard.new_window()
    t0 = time.time()
    try:
        res = simple_evaluate(model=lm, tasks=sorted(smp), samples=smp, system_instruction=cond["text"],
                              task_manager=tm, verbosity="ERROR", **C.run_args(bench, model_key))
    finally:
        if genlog:
            lm._model_generate = genlog._orig
    secs = time.time() - t0
    mem = guard.window()
    by_item = {(it["task"], it["doc_index"]): it for it in I.items(bench)}
    recs, contexts = [], {}
    glog = {}
    if genlog:
        for r in genlog.rows:
            glog.setdefault(r["ctx_sha256"], []).append(r)
    for task in sorted(smp):
        for s in sorted(res["samples"][task], key=lambda x: x["doc_id"]):
            di = I.doc_index(bench, task, s["doc_id"], s["doc"], smp, is_position=False)
            args = _args(s)
            ctxs = {a[0] for a in args}
            assert len(ctxs) == 1, "one context per document expected"
            ctx = args[0][0]
            if keep_contexts:
                contexts[f"{task}|{di}"] = {"context": ctx, "continuations": [a[1] for a in args]
                                                          if C.BENCHMARKS[bench]["output_type"] == "multiple_choice"
                                                          else None}
            r = {"task": task, "doc_index": di, "harness_doc_id": int(s["doc_id"]), "ctx_sha256": C.sha256_text(ctx),
                 "n_ctx_tokens": len(lm.tok_encode(ctx))}
            it = by_item[(task, di)]
            if C.BENCHMARKS[bench]["output_type"] == "multiple_choice":
                conts = [a[1] for a in args]
                ll = [float(x[0][0]) for x in s["resps"]]
                greedy = [bool(x[0][1]) for x in s["resps"]]
                r.update({"target": s["target"], "choices": conts, "logliks": ll, "is_greedy": greedy})
                for m in C.BENCHMARKS[bench]["metrics"]:
                    r[m] = float(s[m])
                if bench == "mmlu":
                    r["qid"] = it["qid"]
            else:
                resp = s["filtered_resps"][0] if isinstance(s["filtered_resps"], list) else s["filtered_resps"]
                g = glog.get(genlog.ctx_key(ctx), [])
                r.update({"key": it["key"], "response": resp, "empty_response": not str(resp).strip(),
                          "gen_records_matched": len(g),
                          **({k: g[0][k] for k in ("n_generated_tokens", "ended_with_eos", "hit_token_cap")} if g else {})})
                for m in C.BENCHMARKS[bench]["metrics"]:
                    v = s[m]
                    r[m] = [bool(x) for x in v] if isinstance(v, list) else bool(v)
            recs.append(r)
    official = {t: {k: v for k, v in res["results"][t].items() if not k.startswith("alias")} for t in sorted(smp)}
    return {"records": recs, "official_task_results": official, "seconds": round(secs, 2), "memory": mem,
            "n_samples": sum(len(v) for v in smp.values()),
            "harness_configs_sha256": C.canon_hash({t: res["configs"][t] for t in sorted(smp)}),
            "harness_configs": {t: res["configs"][t] for t in sorted(smp)[:1]},
            "lm_eval_version": res.get("lm_eval_version"), "contexts": contexts if keep_contexts else None}
