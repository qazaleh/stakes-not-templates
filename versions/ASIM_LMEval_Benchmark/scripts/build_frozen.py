"""Freeze items, conditions, task definitions and the evaluation configuration (CPU only, no model weights).

  source scripts/env.sh && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 $PY scripts/build_frozen.py

Aborts if any previously selected item cannot be matched to its official lm-eval document with identity proven.
"""
from __future__ import annotations

import csv
import importlib.metadata as md
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402


class FreezeError(SystemExit):
    pass


def mmlu_items():
    rows = list(csv.DictReader(open(C.SRC_MMLU_MAP)))
    man = {q["qid"]: q for q in I.load_jsonl(C.SRC_MMLU_MANIFEST)}
    q200 = list(csv.DictReader(open(C.SRC_MMLU_200Q)))
    out = []
    for r in rows:
        subj, di = r["subject"], int(r["harness_doc_index"])
        d = I.load_split("cais/mmlu", subj, "test")[di]
        m = man[r["qid"]]
        ok = (d["question"].strip() == m["question"] and [c.strip() for c in d["choices"]] == [m["choices"][L] for L in "ABCD"]
              and int(d["answer"]) == int(r["gold_idx"]) == m["gold_idx"] and int(r["order"]) == m["order"]
              and r["harness_task"] == f"mmlu_{subj}" and C.sha256_text(d["question"].strip()) == r["question_sha256"])
        if not ok:
            raise FreezeError(f"MMLU identity failure: {r['qid']}")
        out.append({"order": int(r["order"]), "qid": r["qid"], "task": r["harness_task"], "doc_index": di,
                    "subject": subj, "gold_idx": int(d["answer"]), "gold_letter": "ABCD"[int(d["answer"])],
                    "question_sha256": C.sha256_text(d["question"]),
                    "question_stripped_sha256": C.sha256_text(d["question"].strip())})
    order_200q = [x.get("qid") or x.get("question_id") for x in q200]
    if [o["qid"] for o in out] != [q["qid"] for q in sorted(man.values(), key=lambda q: q["order"])]:
        raise FreezeError("MMLU order differs from the frozen MMLU-200 manifest")
    return out, {"order_matches_200q_manifest": order_200q == [o["qid"] for o in out] if order_200q[0] else None}


def bbh_items():
    rows = list(csv.DictReader(open(C.SRC_BBH)))
    out = []
    for i, r in enumerate(rows):
        task, di = r["task"], int(r["doc_index"])
        d = I.load_split("SaylorTwift/bbh", task.replace("leaderboard_bbh_", ""), "test")[di]
        if d["target"] != r["target"] or not d["input"].startswith(r["input_preview"][:40].rstrip()):
            raise FreezeError(f"BBH identity failure: {task} {di}")
        out.append({"order": i, "task": task, "doc_index": di, "target": d["target"],
                    "input_sha256": C.sha256_text(d["input"])})
    return out


def ifeval_items():
    rows = list(csv.DictReader(open(C.SRC_IFEVAL)))
    ds = I.load_split("google/IFEval", None, "train")
    out = []
    pos = {int(k): j for j, k in enumerate(ds["key"])}       # as in the preflight baseline: row = position of key
    for i, r in enumerate(rows):
        di = pos[int(r["key"])]
        d = ds[di]
        if int(d["key"]) != int(r["key"]) or "|".join(d["instruction_id_list"]) != r["instruction_id_list"]:
            raise FreezeError(f"IFEval identity failure: key {r['key']}")
        out.append({"order": i, "task": "ifeval", "doc_index": di, "key": int(d["key"]), "group": r["group"],
                    "instruction_id_list": d["instruction_id_list"], "prompt_sha256": C.sha256_text(d["prompt"])})
    return out


def fewshot_record(tasks):
    """The few-shot examples each task will use (official sampler, frozen seed)."""
    rec = {}
    for name, t in sorted(tasks.items()):
        n = t.get_config("num_fewshot")
        if not n:
            rec[name] = {"num_fewshot": n, "examples": []}
            continue
        ex = t.sampler.sample(n=n, eval_doc=None)
        rec[name] = {"num_fewshot": n, "split": t.fewshot_cfg.split,
                     "examples": [{"text_sha256": C.sha256_text(t.doc_to_text(e, t.fewshot_cfg.doc_to_text)),
                                   "target": t.doc_to_target(e, t.fewshot_cfg.doc_to_target)} for e in ex]}
    return rec


def copy_task_defs():
    """Snapshot of the installed official task definition files used here (verbatim copies + hashes)."""
    dst = C.FROZEN / "task_defs"
    if dst.exists():
        shutil.rmtree(dst)
    rels = ["tasks/mmlu/default", "tasks/leaderboard/bbh_mc", "tasks/ifeval"]
    hashes = {}
    for rel in rels:
        for f in sorted((C.LM_EVAL_DIR / rel).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                r = f.relative_to(C.LM_EVAL_DIR)
                (dst / r).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / r)
                hashes[str(r)] = C.sha256_file(f)
    for core in ["api/task.py", "api/samplers.py", "api/metrics.py", "evaluator.py", "models/huggingface.py",
                 "filters/__init__.py", "api/instance.py"]:
        hashes[core] = C.sha256_file(C.LM_EVAL_DIR / core)
    return hashes


def run_config(task_hashes, fewshot, items_hashes):
    return {"version": C.VERSION,
            "lm_eval": {"version": md.version("lm_eval"), "path": str(C.LM_EVAL_DIR.relative_to(C.ROOT)),
                        "file_sha256": task_hashes},
            "packages": {p: md.version(p) for p in ("transformers", "torch", "datasets", "accelerate", "tokenizers")},
            "datasets": C.DATASETS,
            "models": {k: {**v, "snapshot": str(C.snapshot(k)),
                           "files_sha256": {f: C.sha256_file(C.snapshot(k) / f) for f in
                                            ("config.json", "generation_config.json", "tokenizer.json",
                                             "tokenizer_config.json") if (C.snapshot(k) / f).exists()}}
                       for k, v in C.MODELS.items()},
            "benchmarks": C.BENCHMARKS, "batch_size": C.BATCH_SIZE,
            "run_args": {b: {m: C.run_args(b, m) for m in C.MODELS} for b in C.BENCH_ORDER},
            "hflm_args": C.HFLM_ARGS, "dtype": C.DTYPE, "gpu_limit_bytes": C.GPU_LIMIT_BYTES,
            "system_message": "condition text passed as simple_evaluate(system_instruction=...); the harness joins it "
                              "with the task's own description (fewshot_delimiter) into one system message",
            "items_sha256": items_hashes, "conditions_sha256": C.sha256_file(I.CONDITIONS_FILE),
            "fewshot_examples_sha256": C.canon_hash(fewshot)}


def main():
    C.FROZEN.mkdir(exist_ok=True)
    shutil.copy2(C.SRC_CONDITIONS, I.CONDITIONS_FILE)
    mm, mm_audit = mmlu_items()
    I.write_jsonl(C.EXP / I.TASK_FILES["mmlu"], mm)
    I.write_jsonl(C.EXP / I.TASK_FILES["bbh"], bbh_items())
    I.write_jsonl(C.EXP / I.TASK_FILES["ifeval"], ifeval_items())
    tm = I.task_manager()
    fewshot = {b: fewshot_record(I.prepared_tasks(b, tm)) for b in C.BENCH_ORDER}
    (C.FROZEN / "FEWSHOT_EXAMPLES.json").write_text(json.dumps(fewshot, indent=1) + "\n")
    task_hashes = copy_task_defs()
    items_hashes = {b: C.sha256_file(C.EXP / I.TASK_FILES[b]) for b in C.BENCH_ORDER}
    cfg = run_config(task_hashes, fewshot, items_hashes)
    h = C.canon_hash(cfg)
    (C.EXP / "EVALUATION_CONFIG.json").write_text(json.dumps(
        {"description": "Frozen ASIM lm-eval benchmark configuration. config_hash = sha256 of run_config "
                        "(sort_keys JSON).", "config_hash": h, "run_config": cfg, "mmlu_audit": mm_audit},
        indent=2, ensure_ascii=False) + "\n")
    print("config_hash", h)


if __name__ == "__main__":
    main()
