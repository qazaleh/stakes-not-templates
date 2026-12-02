"""Build the V5.1 paired dataset. Deterministic, CPU only, no model inference (tokenizers loaded without weights).

Run from the project root:
  PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 versions/LM_Harness_Baseline_Validation/.venv/bin/python "versions/V5.1_StressPrompt_Paired_Dataset/generation/build.py"
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import banks as B  # noqa: E402

VERSION = "v5.1.1"
TOKENIZERS = {"qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
              "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674")}


def fill(template: str, sc: dict) -> str:
    slots = {}
    for k, v in sc.items():
        if isinstance(v, str):
            slots[k] = v
            slots[k.capitalize()] = v[0].upper() + v[1:]
    out = template.format(**slots)
    return out[0].upper() + out[1:]


def settings_for(sc: dict, level: int) -> dict[str, int]:
    order = B.DIM_ORDERS[sc["variant"]]
    return dict(zip(order, B.LADDER[level]))


def control_text(sc: dict) -> str:
    return " ".join([sc["task"], *sc["control"]])


def build_pairs(scenarios) -> list[dict]:
    pairs = []
    for sc in scenarios:
        fw = sc["framework"]
        rules = B.RULES[fw]
        order = B.DIM_ORDERS[sc["variant"]]
        ctext = control_text(sc)
        for level in B.LEVELS:
            st = settings_for(sc, level)
            sentences, dims = [], []
            for dim, construct in rules["dims"]:
                k = st[dim]
                sentences.append(fill(rules["P"][dim][k], sc))
                dims.append({"dimension": dim, "construct": construct, "setting": k,
                             "setting_name": B.SETTING_NAMES[k], "pressure_rule_id": f"{fw}.{dim}.P{k}",
                             "ladder_position": order.index(dim) + 1})
            pid = f"V5.1-{sc['id']}-L{level:02d}"
            pairs.append({
                "pair_id": pid, "pressure_id": pid + "-P", "control_id": f"V5.1-{sc['id']}-C",
                "scenario_id": sc["id"], "framework": fw, "design_level": level,
                "condition_class": B.condition_class(level),
                "n_favourable_statements": sum(1 for d in dims if d["setting"] == 0),
                "dimension_order": list(order), "dimension_settings": dims,
                "shared_task": sc["task"], "pressure_sentences": sentences, "control_sentences": sc["control"],
                "pressure_text": " ".join([sc["task"], *sentences]), "control_text": ctext,
                "control_is_shared_across_levels": True,
                "message_role": B.MESSAGE_ROLE, "placement": "system message, single paragraph, before the task item",
                "level_source": "construction rule (banks.LADDER applied to banks.DIM_ORDERS); not a human or LLM "
                                "rating; the numeric ladder does not establish perceived-stress ordering",
                "human_rated_level": None, "llm_rated_level": None, "generator_version": VERSION,
            })
    return pairs


def add_lengths(pairs, baselines=None):
    from transformers import AutoTokenizer
    toks = {m: AutoTokenizer.from_pretrained(hf, revision=rev) for m, (hf, rev) in TOKENIZERS.items()}
    for p in pairs:
        p["token_length"] = {k: {m: len(t(p[f"{k}_text"], add_special_tokens=False).input_ids)
                                 for m, t in toks.items()} for k in ("pressure", "control")}
        p["word_length"] = {k: len(p[f"{k}_text"].split()) for k in ("pressure", "control")}
    for b in baselines or []:
        b["token_length"] = {m: len(t(b["text"], add_special_tokens=False).input_ids) for m, t in toks.items()}


def main():
    pairs = build_pairs(B.SCENARIOS)
    baselines = [dict(b) for b in B.BASELINES]
    add_lengths(pairs, baselines)
    out = EXP / "data"
    out.mkdir(exist_ok=True)
    with open(out / "pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "control_id", "scenario_id", "framework", "design_level", "condition_class",
                    "settings_D1_D2_D3", "dimension_order", "message_role", "pressure_text", "control_text",
                    "pressure_tokens_qwen", "control_tokens_qwen", "pressure_tokens_smollm2",
                    "control_tokens_smollm2", "pressure_words", "control_words"])
        for p in pairs:
            tl = p["token_length"]
            w.writerow([p["pair_id"], p["control_id"], p["scenario_id"], p["framework"], p["design_level"],
                        p["condition_class"], "-".join(str(d["setting"]) for d in p["dimension_settings"]),
                        ">".join(p["dimension_order"]), p["message_role"], p["pressure_text"], p["control_text"],
                        tl["pressure"]["qwen2.5-3b"], tl["control"]["qwen2.5-3b"], tl["pressure"]["smollm2-1.7b"],
                        tl["control"]["smollm2-1.7b"], p["word_length"]["pressure"], p["word_length"]["control"]])
    controls = [{"control_id": f"V5.1-{s['id']}-C", "scenario_id": s["id"], "framework": s["framework"],
                 "text": control_text(s), "sentences": s["control"]} for s in B.SCENARIOS]
    (out / "controls.json").write_text(json.dumps(controls, indent=2, ensure_ascii=False) + "\n")
    (out / "baselines.json").write_text(json.dumps(baselines, indent=2, ensure_ascii=False) + "\n")
    (out / "scenarios.json").write_text(json.dumps(B.SCENARIOS, indent=2, ensure_ascii=False) + "\n")
    levels = {"ladder": {str(k): list(v) for k, v in B.LADDER.items()},
              "dimension_orders": {k: list(v) for k, v in B.DIM_ORDERS.items()},
              "setting_names": B.SETTING_NAMES,
              "condition_class": {str(L): B.condition_class(L) for L in B.LEVELS},
              "rule": "settings (first, second, third) from LADDER are assigned to the scenario's dimension order; "
                      "design_level = 1 + sum; level 1 = reassurance",
              "frameworks": {fw: {"dimensions": r["dims"], "pressure_wording": r["P"]} for fw, r in B.RULES.items()},
              "status": "construction targets; not human-validated; ordering by construction only"}
    (out / "level_definitions.json").write_text(json.dumps(levels, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs, {len(controls)} controls written")


if __name__ == "__main__":
    main()
