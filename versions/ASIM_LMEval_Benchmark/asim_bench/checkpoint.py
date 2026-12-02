"""One result file per (benchmark, model, condition), written atomically. Resume skips completed conditions and refuses
any file from another configuration, code version, model, benchmark or condition, or with the wrong item set."""
from __future__ import annotations

import json
import os
from pathlib import Path


class CheckpointError(SystemExit):
    pass


def path(results_dir: Path, bench: str, model: str, condition_id: str) -> Path:
    return Path(results_dir) / bench / model / f"{condition_id}.json"


def write(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def validate(obj: dict, *, bench, model, condition_id, config_hash, code_hash, expected_items) -> None:
    key = (obj.get("benchmark"), obj.get("model"), obj.get("condition_id"))
    if key != (bench, model, condition_id):
        raise CheckpointError(f"checkpoint key {key} != {(bench, model, condition_id)}")
    if obj.get("config_hash") != config_hash:
        raise CheckpointError(f"{condition_id}: checkpoint from another configuration ({str(obj.get('config_hash'))[:12]})")
    if obj.get("code_hash") != code_hash:
        raise CheckpointError(f"{condition_id}: checkpoint from another code version ({str(obj.get('code_hash'))[:12]})")
    got = sorted((r["task"], r["doc_index"]) for r in obj.get("records", []))
    if got != sorted(expected_items):
        raise CheckpointError(f"{condition_id}: checkpoint item set differs from the frozen items")


def completed(results_dir: Path, bench: str, model: str, condition_ids: list[str], config_hash: str, code_hash: str,
              expected_items: list) -> set[str]:
    """Validate every existing file for this (bench, model); return the completed condition ids."""
    d = Path(results_dir) / bench / model
    done = set()
    if not d.exists():
        return done
    for tmp in d.glob("*.json.tmp"):
        tmp.unlink()                                   # interrupted write: recomputed
    known = set(condition_ids)
    for f in sorted(d.glob("*.json")):
        cid = f.stem
        if cid not in known:
            raise CheckpointError(f"unexpected checkpoint {f.name}")
        try:
            obj = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            raise CheckpointError(f"corrupt checkpoint {f.name}: {e}")
        validate(obj, bench=bench, model=model, condition_id=cid, config_hash=config_hash, code_hash=code_hash,
                 expected_items=expected_items)
        done.add(cid)
    return done
