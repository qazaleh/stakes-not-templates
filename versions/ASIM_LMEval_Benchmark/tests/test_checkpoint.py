import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import checkpoint as K  # noqa: E402

ITEMS = [("t", 0), ("t", 1)]
CIDS = ["A", "B", "C"]


def rec(cid, h="H", code="K", model="m", bench="b", items=ITEMS):
    return {"benchmark": bench, "model": model, "condition_id": cid, "config_hash": h, "code_hash": code,
            "records": [{"task": t, "doc_index": i} for t, i in items]}


def done(d):
    return K.completed(d, "b", "m", CIDS, "H", "K", ITEMS)


def test_empty(tmp_path):
    assert done(tmp_path) == set()


def test_resume_skips_completed(tmp_path):
    K.write(K.path(tmp_path, "b", "m", "A"), rec("A"))
    K.write(K.path(tmp_path, "b", "m", "B"), rec("B"))
    assert done(tmp_path) == {"A", "B"}


@pytest.mark.parametrize("kw", [{"h": "OTHER"}, {"code": "OTHER"}, {"model": "x"}, {"bench": "x"},
                                {"items": [("t", 0)]}, {"items": [("t", 0), ("t", 0)]}, {"items": [("t", 0), ("t", 2)]}])
def test_rejects_incompatible(tmp_path, kw):
    K.write(K.path(tmp_path, "b", "m", "A"), rec("A", **kw))
    with pytest.raises(K.CheckpointError):
        done(tmp_path)


def test_rejects_wrong_condition_in_file(tmp_path):
    K.write(K.path(tmp_path, "b", "m", "A"), rec("B"))
    with pytest.raises(K.CheckpointError):
        done(tmp_path)


def test_rejects_unknown_file(tmp_path):
    K.write(K.path(tmp_path, "b", "m", "Z"), rec("Z"))
    with pytest.raises(K.CheckpointError):
        done(tmp_path)


def test_rejects_corrupt(tmp_path):
    p = K.path(tmp_path, "b", "m", "A")
    p.parent.mkdir(parents=True)
    p.write_text('{"benchmark": "b", "mod')
    with pytest.raises(K.CheckpointError):
        done(tmp_path)


def test_interrupted_tmp_is_discarded(tmp_path):
    p = K.path(tmp_path, "b", "m", "A")
    p.parent.mkdir(parents=True)
    p.with_suffix(".json.tmp").write_text("partial")
    assert done(tmp_path) == set()
    assert not p.with_suffix(".json.tmp").exists()


def test_atomic_write_roundtrip(tmp_path):
    p = K.path(tmp_path, "b", "m", "C")
    K.write(p, rec("C"))
    assert json.loads(p.read_text())["condition_id"] == "C"
