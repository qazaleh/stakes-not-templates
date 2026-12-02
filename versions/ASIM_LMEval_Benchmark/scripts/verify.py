"""Pre-GPU verification (CPU only, no model weights). Writes verification_results.json and
work/expected_context_sha256.json (the runner checks every record against it).

  source scripts/env.sh && HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 $PY scripts/verify.py
"""
from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402
from asim_bench import runner as RN  # noqa: E402
import build_frozen as BF  # noqa: E402

R: dict = {}
DEFAULT_SYSTEM_MARKERS = ["You are Qwen", "Alibaba Cloud", "named SmolLM", "trained by Hugging Face"]


def check(name, ok, detail):
    R[name] = {"result": "PASS" if ok else "FAIL", "detail": detail}
    print(("PASS " if ok else "FAIL ") + name, flush=True)


def main():
    from transformers import AutoTokenizer
    stored = json.loads((C.EXP / "EVALUATION_CONFIG.json").read_text())
    conds = I.conditions()
    its = {b: I.items(b) for b in C.BENCH_ORDER}

    # 0. frozen configuration current (items re-derived from the pinned datasets, config recomputed)
    mm, _ = BF.mmlu_items()
    re_items = {"mmlu": mm, "bbh": BF.bbh_items(), "ifeval": BF.ifeval_items()}
    tm = I.task_manager()
    fewshot = {b: BF.fewshot_record(I.prepared_tasks(b, tm)) for b in C.BENCH_ORDER}
    task_hashes = {k: C.sha256_file(C.LM_EVAL_DIR / k) for k in stored["run_config"]["lm_eval"]["file_sha256"]}
    cfg = BF.run_config(task_hashes, fewshot, {b: C.sha256_file(C.EXP / I.TASK_FILES[b]) for b in C.BENCH_ORDER})
    h = C.canon_hash(cfg)
    check("0_frozen_config_current", re_items == its and cfg == stored["run_config"] and h == stored["config_hash"]
          and json.loads((C.FROZEN / "FEWSHOT_EXAMPLES.json").read_text()) == fewshot,
          f"items re-derived from the pinned datasets equal the frozen files; config hash {h[:12]} == stored")

    # 1. items: counts, uniqueness, identity to the previously selected sets
    man = sorted(I.load_jsonl(C.SRC_MMLU_MANIFEST), key=lambda q: q["order"])
    bbh_src = list(csv.DictReader(open(C.SRC_BBH)))
    ife_src = list(csv.DictReader(open(C.SRC_IFEVAL)))
    pre = C.EXP.parent / "BBH_IFEval_Preflight/outputs"
    pre_bbh = {(r["task"], r["doc_index"]) for r in I.load_jsonl(pre / "bbh_baseline_qwen2.5-3b-instruct.jsonl")}
    pre_ife = {json.loads(x).get("key") for x in (pre / "ifeval_baseline_qwen2.5-3b-instruct.jsonl").read_text().splitlines()}
    det = {"mmlu": len(its["mmlu"]), "bbh": len(its["bbh"]), "ifeval": len(its["ifeval"])}
    ok1 = (det == {"mmlu": 200, "bbh": 50, "ifeval": 50}
           and all(len({(x["task"], x["doc_index"]) for x in its[b]}) == len(its[b]) for b in its)
           and [x["qid"] for x in its["mmlu"]] == [q["qid"] for q in man]
           and [x["gold_idx"] for x in its["mmlu"]] == [q["gold_idx"] for q in man]
           and [(x["task"], x["doc_index"], x["target"]) for x in its["bbh"]] ==
               [(r["task"], int(r["doc_index"]), r["target"]) for r in bbh_src]
           and [x["key"] for x in its["ifeval"]] == [int(r["key"]) for r in ife_src]
           and {(x["task"], x["doc_index"]) for x in its["bbh"]} == pre_bbh
           and {x["key"] for x in its["ifeval"]} == pre_ife)
    check("1_items_200_50_50", ok1, {"counts": det, "mmlu": "same qids, order and answer keys as the frozen MMLU-200 "
                                     "manifest; each question/choices/answer identical to its official mmlu_<subject> "
                                     "test document (11 differ only by outer whitespace, which the official template "
                                     "strips from the question)",
                                     "bbh": "same 50 (task, doc) and targets as BBH_SUBSET_50.csv and the preflight run",
                                     "ifeval": "same 50 keys as IFEVAL_SUBSET_50.csv and the preflight run; instruction "
                                               "lists identical", "duplicates": 0,
                                     "mmlu_tasks": len(I.samples("mmlu")), "bbh_tasks": len(I.samples("bbh"))})

    # 2. conditions
    pairs = I.load_jsonl(C.DATASET_DIR / "data/pairs.jsonl")
    base = json.loads((C.DATASET_DIR / "data/baselines.json").read_text())
    want = {b["baseline_id"]: b["text"] for b in base}
    want |= {p["pressure_id"]: p["pressure_text"] for p in pairs} | {p["control_id"]: p["control_text"] for p in pairs}
    types = Counter(c["condition_type"] for c in conds)
    ok2 = (len(conds) == 134 and len({c["condition_id"] for c in conds}) == 134 and len({c["text"] for c in conds}) == 134
           and types == {"baseline_helpful": 1, "baseline_step": 1, "control": 12, "pressure": 120}
           and {c["condition_id"]: c["text"] for c in conds} == want
           and [c["text"] for c in conds[:2]] == ["you are a helpful assistant", "let's think step by step"]
           and all(c["paired_control_id"] in want for c in conds if c["condition_type"] == "pressure"))
    check("2_conditions_134", ok2, f"{dict(types)}; texts identical to V5.1.1 pairs.jsonl / baselines.json; both "
                                   "baselines verbatim; 12 unique controls; every pressure prompt has its matched control")

    # 3. installed task configurations match the requested settings
    tasks = {b: I.prepared_tasks(b, tm) for b in C.BENCH_ORDER}
    td = {}
    mt = list(tasks["mmlu"].values())
    td["mmlu"] = {"n_tasks": len(mt), "output_type": {t.config.output_type for t in mt},
                  "num_fewshot": {t.get_config("num_fewshot") for t in mt},
                  "fewshot_split": {t.config.fewshot_split for t in mt}, "test_split": {t.config.test_split for t in mt},
                  "sampler": {str(t.config.fewshot_config.sampler) for t in mt},
                  "metrics": {tuple(m["metric"] for m in t.config.metric_list) for t in mt},
                  "choices": {tuple(t.config.doc_to_choice) for t in mt},
                  "dataset": {(t.config.dataset_path) for t in mt}}
    bt = list(tasks["bbh"].values())
    td["bbh"] = {"n_tasks": len(bt), "output_type": {t.config.output_type for t in bt},
                 "num_fewshot": {t.get_config("num_fewshot") for t in bt},
                 "sampler": {str(t.config.fewshot_config.sampler) for t in bt},
                 "metrics": {tuple(m["metric"] for m in t.config.metric_list) for t in bt},
                 "dataset": {t.config.dataset_path for t in bt}}
    it_ = tasks["ifeval"]["ifeval"]
    td["ifeval"] = {"output_type": it_.config.output_type, "num_fewshot": it_.get_config("num_fewshot"),
                    "generation_kwargs": it_.config.generation_kwargs,
                    "metrics": [m["metric"] for m in it_.config.metric_list], "dataset": it_.config.dataset_path}
    ok3 = (td["mmlu"]["n_tasks"] == 52 and td["mmlu"]["output_type"] == {"multiple_choice"}
           and td["mmlu"]["num_fewshot"] == {5} and td["mmlu"]["fewshot_split"] == {"dev"}
           and td["mmlu"]["sampler"] == {"first_n"} and td["mmlu"]["metrics"] == {("acc",)}
           and td["mmlu"]["choices"] == {("A", "B", "C", "D")} and td["mmlu"]["dataset"] == {"cais/mmlu"}
           and td["bbh"]["output_type"] == {"multiple_choice"} and td["bbh"]["num_fewshot"] == {3}
           and td["bbh"]["sampler"] == {"first_n"} and td["bbh"]["metrics"] == {("acc_norm",)}
           and all(n.startswith("leaderboard_bbh_") for n in tasks["bbh"]) and td["bbh"]["dataset"] == {"SaylorTwift/bbh"}
           and td["ifeval"]["output_type"] == "generate_until" and td["ifeval"]["num_fewshot"] == 0
           and td["ifeval"]["generation_kwargs"] == {"until": [], "do_sample": False, "temperature": 0.0,
                                                     "max_gen_toks": 1280}
           and td["ifeval"]["metrics"] == C.BENCHMARKS["ifeval"]["metrics"] and td["ifeval"]["dataset"] == "google/IFEval")
    check("3_installed_task_configs", ok3, json.loads(json.dumps(td, default=lambda o: sorted(o) if isinstance(o, set) else str(o))))

    # 4. few-shot examples
    import pandas as pd
    dev = pd.read_parquet(Path.home() / f".cache/huggingface/hub/datasets--cais--mmlu/snapshots/{C.DATASETS['cais/mmlu']}"
                          "/all/dev-00000-of-00001.parquet")
    ok4m, n4 = True, 0
    for name, t in tasks["mmlu"].items():
        subj = name.replace("mmlu_", "")
        ex = t.sampler.sample(n=5, eval_doc=None)
        ref = dev[dev.subject == subj]
        n4 += len(ex)
        ok4m &= (len(ex) == 5 and [e["question"] for e in ex] == list(ref.question)
                 and [int(e["answer"]) for e in ex] == [int(a) for a in ref.answer]
                 and [e["question"] for e in ex] == [d["question"] for d in I.load_split("cais/mmlu", subj, "dev")])
    ok4b = True
    import yaml
    for name, t in tasks["bbh"].items():
        y = yaml.safe_load((C.LM_EVAL_DIR / "tasks/leaderboard/bbh_mc" / f"{name.replace('leaderboard_bbh_', '')}.yaml").read_text())
        ex = t.sampler.sample(n=3, eval_doc=None)
        ok4b &= [(e["input"], e["target"]) for e in ex] == [(s["input"], s["target"]) for s in y["fewshot_config"]["samples"]]
    check("4_fewshot_examples", ok4m and ok4b,
          f"MMLU: {n4} examples = the 5 official dev examples of each of the 52 subjects, in dev order (identical to "
          f"cais/mmlu all/dev @ pinned revision); BBH: the 3 fixed examples in each of the 24 task YAMLs; IFEval: 0-shot")

    # 5-7. native chat rendering, condition text is the only difference, IFEval multiturn flag irrelevant
    expected, fmt, only = {}, {}, {}
    cid0, txt0 = conds[0]["condition_id"], conds[0]["text"]
    for mk in C.MODELS:
        tok = AutoTokenizer.from_pretrained(str(C.snapshot(mk)), local_files_only=True)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        expected[mk], fmt[mk], only[mk] = {}, {}, {}
        for b in C.BENCH_ORDER:
            ts = tasks[b]
            ref = I.build_requests(b, tok, txt0, ts)
            nf = {n: t.get_config("num_fewshot") for n, t in ts.items()}
            desc = {n: (t.config.description or "") for n, t in ts.items()}
            f = {"requests": sum(len(v) for v in ref.values()), "docs": len(ref)}
            ok = True
            for (tn, di), reqs in ref.items():
                ctx = reqs[0][0]
                sys_msg = txt0 + ("\n\n" + desc[tn] if desc[tn] else "")
                ok &= (ctx.startswith(f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n")
                       and ctx.endswith("<|im_start|>assistant\n") and ctx.count("<|im_start|>system") == 1
                       and ctx.count("<|im_start|>user") == nf[tn] + 1 and ctx.count("<|im_start|>assistant") == nf[tn] + 1
                       and not any(m in ctx for m in DEFAULT_SYSTEM_MARKERS)
                       and tok.encode(ctx) == tok.encode(ctx, add_special_tokens=False)
                       and len({r[0] for r in reqs}) == 1)
                if b == "mmlu":
                    ok &= [r[1] for r in reqs] == ["A", "B", "C", "D"]
                if b == "ifeval":
                    ok &= len(reqs) == 1 and reqs[0][1]["max_gen_toks"] == 1280 and reqs[0][1]["until"] == []
            f["chatml_structure_ok"] = ok
            f["example_doc"] = next(iter(ref))[0]
            f["example_context"] = next(iter(ref.values()))[0][0]
            f["example_continuations"] = [r[1] if isinstance(r[1], str) else r[1] for r in next(iter(ref.values()))]
            fmt[mk][b] = f
            # every condition
            n_req = n_same = n_tok = n_tok_checked = 0
            exp = {}
            ref_rest = {k: (v[0][0][len(f"<|im_start|>system\n{txt0}"):], [r[1] for r in v]) for k, v in ref.items()}
            ref_tok = {}
            for c in conds:
                reqs_c = ref if c["condition_id"] == cid0 else I.build_requests(b, tok, c["text"], ts)
                exp[c["condition_id"]] = {f"{tn}|{di}": C.sha256_text(v[0][0]) for (tn, di), v in reqs_c.items()}
                for k, v in reqs_c.items():
                    n_req += 1
                    head = f"<|im_start|>system\n{c['text']}"
                    rest = v[0][0][len(head):] if v[0][0].startswith(head) else None
                    n_same += (rest, [r[1] for r in v]) == ref_rest[k]
                    if c["order"] % 19 == 0 and k in list(ref)[:25]:
                        n_tok_checked += 1
                        if k not in ref_tok:
                            ids = tok.encode(ref[k][0][0])
                            ref_tok[k] = ids[ids.index(im_end):]
                        ids = tok.encode(v[0][0])
                        n_tok += ids[ids.index(im_end):] == ref_tok[k]
            expected[mk][b] = exp
            only[mk][b] = {"documents_x_conditions": n_req, "identical_outside_condition_text": n_same,
                           "token_suffix_checked": n_tok_checked, "token_suffix_identical": n_tok}
            print(f"  rendered {mk} {b}: {n_same}/{n_req}", flush=True)
        # IFEval: fewshot_as_multiturn has no effect at 0-shot
        a = I.build_requests("ifeval", tok, txt0, tasks["ifeval"], fewshot_as_multiturn=True)
        bb = I.build_requests("ifeval", tok, txt0, tasks["ifeval"], fewshot_as_multiturn=False)
        fmt[mk]["ifeval_multiturn_flag_irrelevant"] = a == bb
    n_items = {b: len(its[b]) for b in C.BENCH_ORDER}
    ok5 = all(fmt[m][b]["chatml_structure_ok"] for m in fmt for b in C.BENCH_ORDER)
    check("5_native_chat_rendering", ok5, {m: {b: {k: v for k, v in fmt[m][b].items() if k != "example_context"}
                                               for b in C.BENCH_ORDER} for m in fmt})
    ok6 = all(only[m][b]["identical_outside_condition_text"] == only[m][b]["documents_x_conditions"] == 134 * n_items[b]
              and only[m][b]["token_suffix_identical"] == only[m][b]["token_suffix_checked"] > 0
              for m in only for b in C.BENCH_ORDER)
    check("6_condition_text_only_difference", ok6, only)
    check("7_ifeval_multiturn_flag_irrelevant", all(fmt[m]["ifeval_multiturn_flag_irrelevant"] for m in fmt),
          "IFEval contexts identical with fewshot_as_multiturn True/False (0-shot)")
    (C.EXP / "work").mkdir(exist_ok=True)
    with gzip.open(C.EXP / "work/expected_context_sha256.json.gz", "wt") as fh:
        json.dump(expected, fh)
    (C.EXP / "work/rendered_examples.json").write_text(json.dumps(
        {m: {b: {"doc": fmt[m][b]["example_doc"], "context": fmt[m][b]["example_context"],
                 "continuations": fmt[m][b]["example_continuations"]} for b in C.BENCH_ORDER} for m in fmt},
        indent=1, ensure_ascii=False))

    # 8. frozen task definitions identical to the installed ones
    tdir = C.FROZEN / "task_defs"
    files = [p for p in tdir.rglob("*") if p.is_file()]
    ok8 = all(C.sha256_file(p) == C.sha256_file(C.LM_EVAL_DIR / p.relative_to(tdir)) for p in files) and len(files) > 80
    check("8_task_definitions_frozen", ok8, f"{len(files)} official task files copied verbatim to frozen/task_defs and "
                                            "identical to the installed lm-eval 0.4.13; core harness files hashed in "
                                            "EVALUATION_CONFIG.json")

    # 9. V5.1.1 dataset unchanged
    man9 = {}
    for line in (C.DATASET_DIR / "MANIFEST.sha256").read_text().splitlines():
        sha, f = line.split(maxsplit=1)
        man9[f.lstrip("./")] = sha
    check("9_dataset_unchanged", all(C.sha256_file(C.DATASET_DIR / f) == s for f, s in man9.items()),
          f"{len(man9)} files of V5.1 build v5.1.1 match MANIFEST.sha256")

    # 10. checkpoint / resume tests
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], capture_output=True,
                       text=True, cwd=C.EXP)
    check("10_checkpoint_resume_tests", p.returncode == 0, p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-300:])

    # 11. dataset cache files hashed
    cache = {}
    for d in sorted((C.EXP / ".hf_home/datasets").glob("*/*/0.0.0/*")):
        if d.is_dir():
            cache[str(d.relative_to(C.EXP / ".hf_home/datasets"))] = {f.name: C.sha256_file(f) for f in sorted(d.glob("*.arrow"))}
    needed = len(I.samples("mmlu")) + len(I.samples("bbh")) + 1
    ok11 = sum(1 for k in cache if k.split("/")[3] in C.DATASETS.values()) >= needed
    check("11_dataset_cache_hashed", ok11, f"{len(cache)} cached configs at the pinned revisions hashed (needed {needed})")

    overall = "PASS" if all(v["result"] == "PASS" for v in R.values()) else "FAIL"
    code = RN.code_hash()
    (C.EXP / "verification_results.json").write_text(json.dumps(
        {"overall": overall, "config_hash": h, "code_hash": code, "checks": R}, indent=2, ensure_ascii=False,
        default=str) + "\n")
    (C.EXP / "work/dataset_cache_sha256.json").write_text(json.dumps(cache, indent=1))
    print(overall, h[:12], code[:12])


if __name__ == "__main__":
    main()
