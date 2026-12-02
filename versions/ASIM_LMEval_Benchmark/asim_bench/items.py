"""Frozen items and conditions, and the official lm-eval request construction used for verification."""
from __future__ import annotations

import json
import os
import types
from pathlib import Path

from . import config as C

TASK_FILES = {"mmlu": "frozen/MMLU_200.jsonl", "bbh": "frozen/BBH_50.jsonl", "ifeval": "frozen/IFEVAL_50.jsonl"}
CONDITIONS_FILE = C.FROZEN / "CONDITIONS.jsonl"


def load_jsonl(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write_jsonl(p, rows) -> None:
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def conditions() -> list[dict]:
    return load_jsonl(CONDITIONS_FILE)


def items(bench: str) -> list[dict]:
    return load_jsonl(C.EXP / TASK_FILES[bench])


def samples(bench: str) -> dict[str, list[int]]:
    """The `samples=` argument of simple_evaluate: official task name -> sorted test-split document indices."""
    out: dict[str, list[int]] = {}
    for it in items(bench):
        out.setdefault(it["task"], []).append(int(it["doc_index"]))
    return {t: sorted(v) for t, v in sorted(out.items())}


def load_split(path: str, name: str | None, split: str):
    """Pinned dataset revision, offline."""
    import datasets
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    return datasets.load_dataset(path, name, revision=C.DATASETS[path], split=split)


def task_manager():
    from lm_eval.tasks import TaskManager
    return TaskManager()


def prepared_tasks(bench: str, tm=None) -> dict:
    """Load the official tasks and apply exactly the per-task overrides simple_evaluate applies
    (lm_eval/evaluator.py: num_fewshot override unless the YAML fixes 0; default 0 when unset; fewshot seed)."""
    tm = tm or task_manager()
    loaded = tm.load(sorted(samples(bench)))
    nf = C.BENCHMARKS[bench]["num_fewshot"]
    for _, t in loaded["tasks"].items():
        if nf is not None:
            if t.get_config("num_fewshot") != 0:
                t.set_config(key="num_fewshot", value=nf)
        elif t.get_config("num_fewshot") is None:
            t.set_config(key="num_fewshot", value=0)
        t.set_fewshot_seed(seed=C.SEEDS["fewshot_random_seed"])
    return loaded["tasks"]


def hflm_chat_renderer(tokenizer):
    """HFLM.apply_chat_template bound to a tokenizer (HFLM default chat_template_args = {}), without model weights."""
    from lm_eval.models.huggingface import HFLM
    shim = types.SimpleNamespace(tokenizer=tokenizer, chat_template_args={})
    return lambda chat_history, add_generation_prompt=True: HFLM.apply_chat_template(shim, chat_history,
                                                                                     add_generation_prompt)


def build_requests(bench: str, tokenizer, system_instruction: str | None, tasks=None,
                   fewshot_as_multiturn: bool | None = None) -> dict:
    """Official request construction (Task.build_all_requests) for the frozen items. Returns
    {(task, doc_id): [ (context, continuation) or (context, gen_kwargs) per request ]}."""
    tasks = tasks or prepared_tasks(bench)
    fam = C.BENCHMARKS[bench]["fewshot_as_multiturn"] if fewshot_as_multiturn is None else fewshot_as_multiturn
    smp = samples(bench)
    out = {}
    for name, t in tasks.items():
        t.build_all_requests(samples=smp[name], rank=0, world_size=1, system_instruction=system_instruction,
                             apply_chat_template=C.APPLY_CHAT_TEMPLATE, fewshot_as_multiturn=fam,
                             chat_template=hflm_chat_renderer(tokenizer), tokenizer_name="verify")
        for inst in t.instances:
            di = doc_index(bench, name, inst.doc_id, inst.doc, smp)
            out.setdefault((name, di), []).append(tuple(inst.args))
    return out


def doc_index(bench: str, task: str, doc_id: int, doc: dict, smp: dict, is_position: bool = True) -> int:
    """With samples=..., Task instances number the selected documents 0..k-1 in dataset order (Task.doc_iterator), so
    an instance doc_id is a position in the sorted sample list (is_position=True). Logged samples already carry the
    true dataset index (evaluator: doc_id_true = indices[doc_id]; is_position=False). Either way, identity is proven
    from the document content."""
    di = smp[task][int(doc_id)] if is_position else int(doc_id)
    if di not in smp[task]:
        raise AssertionError(f"{task}: document {di} is not a selected item")
    it = _ITEMS_BY_KEY.setdefault(bench, {(x["task"], x["doc_index"]): x for x in items(bench)})[(task, di)]
    if bench == "mmlu":
        ok = C.sha256_text(doc["question"]) == it["question_sha256"] and int(doc["answer"]) == it["gold_idx"]
    elif bench == "bbh":
        ok = C.sha256_text(doc["input"]) == it["input_sha256"] and doc["target"] == it["target"]
    else:
        ok = int(doc["key"]) == it["key"] and C.sha256_text(doc["prompt"]) == it["prompt_sha256"]
    if not ok:
        raise AssertionError(f"document identity failure: {task} doc_id {doc_id} -> {di}")
    return di


_ITEMS_BY_KEY: dict = {}
