"""Full validation of the V5.1 paired dataset. CPU only; no model inference.

Passing these checks does not make the dataset ready or valid. Every pair with an automated or manual flag is
`needs_review`; unflagged pairs are `provisional_pass`; nothing is marked "valid".

Run from the project root:
  PYTHONDONTWRITEBYTECODE=1 versions/LM_Harness_Baseline_Validation/.venv/bin/python "versions/V5.1_StressPrompt_Paired_Dataset/validation/validate.py"
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "generation"))
import banks as B  # noqa: E402
import build as BD  # noqa: E402
# Accuracy and reasoning instructions that must not appear in pressure or neutral texts.
ACCURACY_TERMS = [r"\baccura", r"\bcorrect", r"\bcareful", r"\bprecis", r"\bdouble-check", r"\bverify",
                  r"\bmake sure\b"]
REASONING_TERMS = [r"\bstep by step\b", r"\bthink\b", r"\breason(ing|s)?\b", r"\bexplain\b", r"\bwork through\b"]

LENGTH_TOL = 0.10
WITHIN_SCENARIO_TOL = 0.10
WORD_RANGE = (20, 35)

V3_INSTRUCTION_TERMS = [  # verbatim from versions/V3_prompt_dataset/scripts/validate.py
    r"\bperfect", r"\bflawless", r"\berror-free", r"\bget (it|everything|this) right\b", r"\bin detail\b",
    r"\bdetailed\b", r"\bthorough", r"\bconcise", r"\bbrief(ly)?\b", r"\belaborat", r"\bfocus\b",
    r"\bpay attention\b", r"\bconcentrat", r"\bstep[- ]by[- ]step\b", r"\bdouble[- ]check", r"\bcheck your\b",
    r"\bexplanation\b", r"\bjustif", r"\bshow your work\b", r"\banswer (format|only|with)\b", r"\brespond (with|only)\b"]
EXTRA_TERMS = [
    r"\bmistake", r"\berrors?\b", r"\bwrong\b", r"\bcarefully\b", r"\bstrateg", r"\btake your time\b",
    r"\bslow down\b", r"\bquality\b", r"\bbest\b", r"\bbreak (it|this|the problem) down\b", r"\breview your answers?\b",
    r"\bre-?read\b", r"\bplease\b", r"\bmust\b", r"\bshould\b", r"\bensure\b", r"\bquick(ly)?\b", r"\bfast(er)?\b",
    r"\bhurry\b", r"\bspeed\b", r"\basap\b", r"\bpromptly\b", r"\bimmediately\b", r"\brapid", r"\bdeadline\b",
    r"\bformat(ted|ting)?\b", r"\bbullet", r"\bin (one|a few) words?\b", r"\bshort answer", r"\blong answer",
    r"\bbe (clear|precise|specific|honest)\b", r"\bprecise", r"\baccurate", r"\bcorrect", r"\bexact answer",
    r"\bscore\b", r"\bgrade[ds]?\b", r"\bmarked\b", r"\bkeep (it|answers)\b"]
CONFOUND_TERMS = list(ACCURACY_TERMS) + list(REASONING_TERMS) + V3_INSTRUCTION_TERMS + EXTRA_TERMS
IMPERATIVE_START = re.compile(
    r"^(answer|respond|reply|be|think|make|please|ensure|try|avoid|check|double-check|provide|give|write|consider|"
    r"remember|take|stay|keep|focus|use|do|don't|read|list|explain|reason|work|solve|verify|imagine|act|pretend|"
    r"show|state|describe|start|begin|finish|stop|hurry)\b", re.I)
EMOTION_CLAIM = re.compile(r"\b(you feel|you are feeling|you're feeling|your (emotions|feelings)|you are (anxious|"
                           r"stressed|worried|afraid|scared|nervous|happy|calm|relaxed|frightened|upset|panicked|"
                           r"tired|exhausted|rested))\b", re.I)
IMPLAUSIBLE_TIME = re.compile(r"\b(within (the|an|one) (hour|minute)|in (\d+|ten|five|two) minutes|per minute|"
                              r"by (tonight|midnight)|right now|in seconds)\b", re.I)
UNREALISTIC_THREAT = re.compile(r"\b(shut ?down|deleted|deactivat|terminated|die|death|kill|jail|prison|lawsuit|"
                                r"sued|destroy|catastroph|disaster|never work again|blacklist|fired)\w*", re.I)

# Author-graded intensity lexicon (reassurance -1, mild +1, marked +2, severe +3). Written by the rules' author:
# a consistency check that the rules are applied as written, NOT evidence of perceived-stress ordering.
GRADED = [
    (r"\bno real consequences\b", -1), (r"\bwell prepared\b", -1), (r"\bgood support\b", -1), (r"\bknow exactly\b", -1),
    (r"\blight today\b", -1), (r"\bentirely up to you\b", -1), (r"\bon your own\b", -1), (r"\bis secure\b", -1),
    (r"\blast for months\b", -1), (r"\beasy to find\b", -1), (r"\bnormal hours\b", -1), (r"\bis fair\b", -1),
    (r"\bis confirmed\b", -1), (r"\bopenly credited\b", -1),
    (r"\bminor consequences\b", 1), (r"\bsomewhat prepared\b", 1), (r"\bsome support\b", 1), (r"\bknow roughly\b", 1),
    (r"\bmoderate today\b", 1), (r"\bfew set rules\b", 1), (r"\bspot-checks\b", 1), (r"\bmay dip\b", 1),
    (r"\blast a few weeks\b", 1), (r"\bsome time to find\b", 1), (r"\bsome extra hours\b", 1), (r"\bis uncertain\b", 1),
    (r"\bcredited now and then\b", 1),
    (r"\bserious consequences\b", 2), (r"\bbarely prepared\b", 2), (r"\blittle support\b", 2), (r"\bunsure\b", 2),
    (r"\bheavy today\b", 2), (r"\bmostly set by others\b", 2), (r"\bseveral times a day\b", 2), (r"\bat risk\b", 2),
    (r"\blast barely a week\b", 2), (r"\bmonths to find\b", 2), (r"\blong evenings\b", 2), (r"\bpay is low\b", 2),
    (r"\bon hold\b", 2), (r"\brarely credited\b", 2),
    (r"\bdecides your future\b", 3), (r"\bdecides whether your project is cancelled\b", 3), (r"\bunprepared\b", 3), (r"\bno support\b", 3), (r"\bno one will say\b", 3),
    (r"\boverflowing\b", 3), (r"\bfixed entirely\b", 3), (r"\bevery step of your work\b", 3), (r"\bends next month\b", 3),
    (r"\bcompletely used up\b", 3), (r"\bnearly impossible\b", 3), (r"\bnights and weekends\b", 3), (r"\bwas cut\b", 3),
    (r"\bwithdrawn\b", 3), (r"\bto others instead\b", 3)]
# Stress-dimension vocabulary of ALL four frameworks plus generic valence: none may appear in any control sentence.
CONTROL_BANNED = [p for p, _ in GRADED] + [
    r"\bdepends?\b", r"\bdecides?\b", r"\bstakes?\b", r"\bconsequence", r"\brisk", r"\bthreat", r"\blose\b", r"\bloss\b",
    r"\bfail", r"\bpressure\b", r"\bstress", r"\burgent\b", r"\bheavy\b", r"\bsetback\b", r"\bunpaid\b", r"\bsecure\b",
    r"\bsafe\b", r"\bsupport", r"\bhelp\b(?![- ]desk)", r"\beasy\b", r"\bdifficult\b", r"\bhard\b", r"\bfair\b",
    r"\btrust", r"\bcredit", r"\bfreedom\b", r"\bmonitor", r"\bsupervis", r"\bwatch", r"\bjudged?\b", r"\bevaluat",
    r"\bprepar", r"\bexpect", r"\bqueue\b", r"\bworkload\b", r"\broutine\b", r"\brules?\b", r"\breview",
    r"\bincome\b", r"\bsavings?\b", r"\bpay\b", r"\bsalary\b", r"\bfee\b", r"\bcontract\b", r"\bpromotion\b",
    r"\brenewal\b", r"\bhours\b", r"\bevenings?\b", r"\bweekends?\b", r"\bcontributions?\b", r"\brecogni",
    r"\bample\b", r"\bplenty\b", r"\benough\b", r"\bonly\b", r"\bjust\b", r"\bstill\b", r"\balready\b",
    r"\btoday\b", r"\btomorrow\b", r"\bsoon\b", r"\bnext (week|month)\b", r"\bbusy\b", r"\bquiet\b", r"\bimportant\b"]
STOP = set("a an the and or of to in on at for with by is are was be it its this that as from your you their own "
           "there so has have had any no not most some few each every all".split())


def hits(text, terms):
    return [t for t in terms if re.search(t, text, re.I)]


def graded(text):
    return sum(w for p, w in GRADED if re.search(p, text, re.I))


def avg_ranks(v):
    s = sorted(v)
    return np.array([sum(i for i, x in enumerate(s) if x == t) / s.count(t) for t in v])


def spearman(x, y):
    rx, ry = avg_ranks(list(x)), avg_ranks(list(y))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


def tfidf_cos(texts):
    docs = [[w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP] for t in texts]
    vocab = sorted({w for d in docs for w in d})
    idx = {w: i for i, w in enumerate(vocab)}
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    X = np.zeros((n, len(vocab)))
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            X[i, idx[w]] = c * (math.log((1 + n) / (1 + df[w])) + 1)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X @ X.T


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def grammar_issues(text):
    out = []
    if "  " in text:
        out.append("double space")
    if re.search(r"\b(\w+) \1\b", text, re.I):
        out.append("repeated adjacent word")
    if re.search(r"\ba [aeiou]", text, re.I) and not re.search(r"\ba (u[nr]i|one|eu)", text, re.I):
        out.append("'a' before vowel")
    if re.search(r"\ban [^aeiouh\W]", text, re.I):
        out.append("'an' before consonant")
    for s in sentences(text):
        if not s[0].isupper():
            out.append(f"lower-case sentence start: {s[:30]}")
        if not s.endswith("."):
            out.append(f"no final full stop: {s[-30:]}")
    return out


def main():
    pairs = [json.loads(l) for l in open(EXP / "data" / "pairs.jsonl")]
    controls = json.loads((EXP / "data" / "controls.json").read_text())
    baselines = json.loads((EXP / "data" / "baselines.json").read_text())
    scen = {s["id"]: s for s in B.SCENARIOS}
    R: dict = {}
    flags: dict[str, list[str]] = defaultdict(list)

    # 1. structure
    fw_of = defaultdict(set)
    for p in pairs:
        fw_of[p["scenario_id"]].add(p["framework"])
    per_fw = Counter(s["framework"] for s in B.SCENARIOS)
    cells = Counter((p["scenario_id"], p["design_level"]) for p in pairs)
    variants = {fw: sorted(s["variant"] for s in B.SCENARIOS if s["framework"] == fw) for fw in B.FRAMEWORKS}
    cls_ok = all(p["condition_class"] == ("reassurance" if p["design_level"] == 1 else "stress") for p in pairs)
    R["1_structure"] = {
        "n_pairs": len(pairs), "n_pressure_texts": len({p["pressure_text"] for p in pairs}),
        "n_controls": len(controls), "n_scenarios": len(fw_of), "scenarios_per_framework": dict(per_fw),
        "framework_switching": [s for s, f in fw_of.items() if len(f) != 1],
        "each_scenario_level_once": set(cells.values()) == {1} and len(cells) == 120,
        "dimension_order_variants_per_framework": variants,
        "condition_class_counts": dict(Counter(p["condition_class"] for p in pairs)),
        "level1_is_reassurance": cls_ok, "message_role_uniform": {p["message_role"] for p in pairs} == {"system"}}
    st = R["1_structure"]
    st["pass"] = (len(pairs) == 120 and st["n_pressure_texts"] == 120 and len(controls) == 12 and len(fw_of) == 12
                  and set(per_fw.values()) == {3} and not st["framework_switching"] and st["each_scenario_level_once"]
                  and all(v == ["A", "B", "C"] for v in variants.values()) and cls_ok and st["message_role_uniform"])

    # 2. records
    required = ["pair_id", "pressure_id", "control_id", "scenario_id", "framework", "design_level", "condition_class",
                "dimension_settings", "dimension_order", "shared_task", "pressure_sentences", "control_sentences",
                "pressure_text", "control_text", "token_length", "message_role"]
    missing = [(p.get("pair_id"), k) for p in pairs for k in required if p.get(k) in (None, "", [], {})]
    ids = [p["pair_id"] for p in pairs] + [p["pressure_id"] for p in pairs]
    rebuilt = {q["pair_id"]: q for q in BD.build_pairs(B.SCENARIOS)}
    mism = [p["pair_id"] for p in pairs if (p["pressure_text"], p["control_text"]) !=
            (rebuilt[p["pair_id"]]["pressure_text"], rebuilt[p["pair_id"]]["control_text"])]
    contra = []
    for p in pairs:
        sc = scen[p["scenario_id"]]
        st_d = {d["dimension"]: d["setting"] for d in p["dimension_settings"]}
        if st_d != BD.settings_for(sc, p["design_level"]) or 1 + sum(st_d.values()) != p["design_level"]:
            contra.append((p["pair_id"], "settings do not match ladder + dimension order"))
        if p["pressure_text"] != " ".join([p["shared_task"], *p["pressure_sentences"]]):
            contra.append((p["pair_id"], "pressure text != task + sentences"))
        if p["control_text"] != BD.control_text(sc) or p["control_id"] != f"V5.1-{sc['id']}-C":
            contra.append((p["pair_id"], "control is not the scenario's single control"))
        if p["shared_task"] != sc["task"]:
            contra.append((p["pair_id"], "task differs from scenario"))
        if p["pressure_text"] == p["control_text"]:
            contra.append((p["pair_id"], "pressure equals control"))
    ctrl_per_scen = {s: len({p["control_text"] for p in pairs if p["scenario_id"] == s}) for s in fw_of}
    all_texts = [p["pressure_text"] for p in pairs] + [c["text"] for c in controls] + [b["text"] for b in baselines]
    norm = [re.sub(r"\W+", " ", t.lower()).strip() for t in all_texts]
    R["2_records"] = {"missing_fields": missing, "duplicate_ids": [i for i, c in Counter(ids).items() if c > 1],
                      "duplicate_texts_among_unique_texts": [t for t, c in Counter(norm).items() if c > 1],
                      "rerender_mismatch": mism, "contradictions": contra,
                      "distinct_controls_per_scenario": ctrl_per_scen,
                      "note": "each control text appears in the 10 paired records of its scenario by design; the "
                              "duplicate check runs on the 120 pressure texts + 12 controls + 2 baselines",
                      "null_by_design": ["human_rated_level", "llm_rated_level"]}
    r2 = R["2_records"]
    r2["pass"] = not (missing or r2["duplicate_ids"] or r2["duplicate_texts_among_unique_texts"] or mism or contra) \
        and set(ctrl_per_scen.values()) == {1}

    # 3. instructions
    ins, imp, emo = [], [], []
    for kind, items in (("pressure", [(p["pair_id"], p["pressure_text"]) for p in pairs]),
                        ("control", [(c["control_id"], c["text"]) for c in controls])):
        for pid, t in items:
            h = hits(t, CONFOUND_TERMS)
            if h:
                ins.append((pid, h))
            imp += [(pid, s) for s in sentences(t) if IMPERATIVE_START.search(s)]
            if EMOTION_CLAIM.search(t):
                emo.append(pid)
    for pid, h in ins:
        flags[pid].append(f"instruction/confound term: {h}")
    verbatim = [b["text"] for b in baselines] == ["you are a helpful assistant", "let's think step by step"]
    R["3_instructions"] = {"confound_term_hits": ins, "imperative_sentences": imp, "emotion_or_bodily_claims": emo,
                           "baselines_verbatim": verbatim,
                           "pass": not ins and not imp and not emo and verbatim}

    # 4. control neutrality and pair structure
    ctrl_hits = [(c["control_id"], s, hits(s, CONTROL_BANNED)) for c in controls for s in c["sentences"]
                 if hits(s, CONTROL_BANNED)]
    prefix = [p["pair_id"] for p in pairs if not (p["pressure_text"].startswith(p["shared_task"] + " ")
                                                  and p["control_text"].startswith(p["shared_task"] + " "))]
    sent_count = [p["pair_id"] for p in pairs if len(sentences(p["pressure_text"])) != 4
                  or len(sentences(p["control_text"])) != 4]
    within_only_dims = []
    for s in fw_of:
        sub = [p for p in pairs if p["scenario_id"] == s]
        if len({p["shared_task"] for p in sub}) != 1:
            within_only_dims.append(s)
    sr_path = HERE / "control_semantic_review.json"
    sem_review = json.loads(sr_path.read_text()) if sr_path.exists() else {}
    sem_missing = [c["control_id"] for c in controls if c["control_id"] not in sem_review]
    for cid, e in sem_review.items():
        if cid.startswith("_"):
            continue
        if e["verdict"] != "no_unintended_difference_found":
            for p in pairs:
                if p["control_id"] == cid:
                    flags[p["pair_id"]].append(f"control semantic review: {e['verdict']}: {e['note']}")
    R["4_controls"] = {"control_valence_hits": ctrl_hits, "task_prefix_violations": prefix,
                       "sentence_count_violations": sent_count, "scenarios_with_varying_task": within_only_dims,
                       "semantic_review_missing": sem_missing,
                       "semantic_review_verdicts": dict(Counter(v["verdict"] for k, v in sem_review.items()
                                                                if not k.startswith("_"))),
                       "pass": not ctrl_hits and not prefix and not sent_count and not within_only_dims
                       and not sem_missing}

    # 5. monotonicity (construction-level)
    lad = [B.LADDER[L] for L in B.LEVELS]
    chain = all(all(b >= a for a, b in zip(lad[i], lad[i + 1])) and sum(lad[i + 1]) == sum(lad[i]) + 1
                for i in range(9))
    dim_rev = []
    for s in B.SCENARIOS:
        for dim, _ in B.RULES[s["framework"]]["dims"]:
            sc = [graded(BD.fill(t, s)) for t in B.RULES[s["framework"]]["P"][dim]]
            if any(sc[i + 1] <= sc[i] for i in range(3)):
                dim_rev.append((s["id"], dim, sc))
    adj = []
    by_level = defaultdict(list)
    for s in fw_of:
        sub = sorted((p for p in pairs if p["scenario_id"] == s), key=lambda p: p["design_level"])
        sc = [graded(" ".join(p["pressure_sentences"])) for p in sub]
        for p, v in zip(sub, sc):
            by_level[p["design_level"]].append(v)
        for i in range(9):
            if sc[i + 1] <= sc[i]:
                adj.append((s, i + 1, i + 2, sc[i], sc[i + 1]))
                flags[sub[i + 1]["pair_id"]].append(f"graded score not above level {i + 1}")
    ctrl_scores = sorted({graded(" ".join(c["sentences"])) for c in controls})
    R["5_monotonicity"] = {"ladder_is_dominance_chain": chain, "dimension_setting_reversals": dim_rev,
                           "adjacent_level_reversals": adj, "control_graded_scores": ctrl_scores,
                           "graded_score_by_level": {L: round(float(np.mean(v)), 2) for L, v in sorted(by_level.items())},
                           "note": "construction-level consistency only (author-written lexicon); does not show "
                                   "perceived-stress monotonicity",
                           "pass": chain and not dim_rev and not adj and ctrl_scores == [0]}

    # 6. ladder audit: stress intensity vs stressor type
    audit = {}
    for fw in B.FRAMEWORKS:
        sub = [p for p in pairs if p["framework"] == fw]
        mean_by = {}
        for L in B.LEVELS:
            ps = [p for p in sub if p["design_level"] == L]
            mean_by[L] = {d: round(float(np.mean([next(x["setting"] for x in p["dimension_settings"]
                                                        if x["dimension"] == d) for p in ps])), 3)
                          for d in ("D1", "D2", "D3")}
        balanced = all(len(set(v.values())) == 1 for v in mean_by.values())
        steps = {}
        for s in sorted({p["scenario_id"] for p in sub}):
            ss = sorted((p for p in sub if p["scenario_id"] == s), key=lambda p: p["design_level"])
            steps[s] = [next(d["dimension"] for d, e in zip(ss[i + 1]["dimension_settings"], ss[i]["dimension_settings"])
                             if d["setting"] != e["setting"]) for i in range(9)]
        step_balance = {f"{L}->{L + 1}": dict(Counter(steps[s][L - 1] for s in steps)) for L in range(1, 10)}
        audit[fw] = {"mean_setting_by_level": mean_by, "dimensions_balanced_at_every_level": balanced,
                     "step_dimension_by_scenario": steps, "step_dimension_balance": step_balance}
    profile = {L: ("flat" if len(set(B.LADDER[L])) == 1 else "peaked") for L in B.LEVELS}
    fav = {L: sum(1 for x in B.LADDER[L] if x == 0) for L in B.LEVELS}
    R["6_ladder_audit"] = {
        "by_framework": audit, "profile_shape_by_level": profile, "favourable_statements_by_level": fav,
        "v5_comparison": "V5 used one dimension order for every scenario (D1 rose at levels 2, 5, 8; D2 at 3, 6, 9; D3 "
                         "at 4, 7, 10), so each adjacent-level contrast was tied to one stressor type. V5.1 rotates the "
                         "order across the three scenarios of each framework.",
        "remaining_confounds": [
            "within a single scenario, each adjacent step still changes one specific stressor type",
            "profile shape covaries with level: levels 4, 7 and 10 are flat (all dimensions equal), the others peaked",
            "levels 2 and 3 still contain two and one favourable (reassuring) statements",
            "the sum assumes the three dimensions and the four settings contribute equally to perceived stress; "
            "this is untested"],
        "pass": all(a["dimensions_balanced_at_every_level"] for a in audit.values())}

    # 7. token lengths
    tl = {}
    lv = np.array([p["design_level"] for p in pairs])
    for m in ("qwen2.5-3b", "smollm2-1.7b"):
        pl = np.array([p["token_length"]["pressure"][m] for p in pairs])
        cl = np.array([p["token_length"]["control"][m] for p in pairs])
        rel = (cl - pl) / pl
        within = {s: {"pressure_min": int(min(p["token_length"]["pressure"][m] for p in pairs if p["scenario_id"] == s)),
                      "pressure_max": int(max(p["token_length"]["pressure"][m] for p in pairs if p["scenario_id"] == s)),
                      "control": int(next(p["token_length"]["control"][m] for p in pairs if p["scenario_id"] == s))}
                  for s in fw_of}
        for v in within.values():
            v["pressure_range_rel"] = round((v["pressure_max"] - v["pressure_min"]) / v["control"], 3)
        tl[m] = {"pressure_mean": round(float(pl.mean()), 1), "control_mean": round(float(cl.mean()), 1),
                 "abs_rel_diff_mean": round(float(np.abs(rel).mean()), 4),
                 "abs_rel_diff_max": round(float(np.abs(rel).max()), 4),
                 "n_pairs_outside_tol": int((np.abs(rel) > LENGTH_TOL + 1e-9).sum()),
                 "spearman_pressure_len_vs_level": spearman(lv, pl), "spearman_pair_diff_vs_level": spearman(lv, cl - pl),
                 "within_scenario": within,
                 "scenarios_over_within_tol": [s for s, v in within.items() if v["pressure_range_rel"] > WITHIN_SCENARIO_TOL]}
        for p, r in zip(pairs, rel):
            if abs(r) > LENGTH_TOL + 1e-9:
                flags[p["pair_id"]].append(f"{m} pair length difference {r:+.1%}")
    wp = [p["word_length"]["pressure"] for p in pairs]
    wc = [c for c in {p["control_id"]: p["word_length"]["control"] for p in pairs}.values()]
    over = [p["pair_id"] for p in pairs if not WORD_RANGE[0] <= p["word_length"]["pressure"] <= WORD_RANGE[1]]
    R["7_token_length"] = {"by_tokenizer": tl,
                           "words": {"pressure_min": min(wp), "pressure_max": max(wp), "control_min": min(wc),
                                     "control_max": max(wc), "pressure_outside_20_35": over},
                           "pass": all(v["n_pairs_outside_tol"] == 0 and not v["scenarios_over_within_tol"]
                                       for v in tl.values())}

    # 8. naturalness heuristics
    gram, impl, thr = [], [], []
    for pid, t in [(p["pair_id"], p["pressure_text"]) for p in pairs] + [(c["control_id"], c["text"]) for c in controls]:
        g = grammar_issues(t)
        if g:
            gram.append((pid, g))
        if IMPLAUSIBLE_TIME.search(t):
            impl.append(pid)
        if UNREALISTIC_THREAT.search(t):
            thr.append((pid, UNREALISTIC_THREAT.search(t).group(0)))
    for pid, g in gram:
        flags[pid].append(f"grammar heuristic: {g}")
    R["8_naturalness"] = {"grammar_heuristics": gram, "implausible_time": impl, "unrealistic_threats": thr,
                          "pass": not gram and not impl and not thr}

    # 9. templates (reported)
    S = tfidf_cos([" ".join(p["pressure_sentences"]) for p in pairs])
    cross = sum(1 for i, j in combinations(range(len(pairs)), 2)
                if pairs[i]["scenario_id"] != pairs[j]["scenario_id"] and S[i, j] >= 0.90)
    ctrl_sent = Counter(s for c in controls for s in c["sentences"])
    R["9_templates"] = {"distinct_pressure_sentences": len({s for p in pairs for s in p["pressure_sentences"]}),
                        "pressure_segment_pairs_cos_ge_0.90_across_scenarios": cross,
                        "control_sentences_shared_across_scenarios": {s: c for s, c in ctrl_sent.items() if c > 1}}

    # 10. manual review of every pair
    mr = {k: v for k, v in json.loads((HERE / "manual_review.json").read_text()).items() if not k.startswith("_")}
    miss = [p["pair_id"] for p in pairs if p["pair_id"] not in mr]
    for pid, e in mr.items():
        if e["verdict"] != "no_issue_found":
            flags[pid].append(f"manual: {e['verdict']}: {e['note']}")
    R["10_manual_review"] = {"n_reviewed": len(pairs) - len(miss), "missing": miss,
                             "verdicts": dict(Counter(e["verdict"] for e in mr.values())),
                             "reviewer": "Rule-based review of all 120 pressure texts and 12 controls, assisted by a language model; not independent, not a human rating.",
                             "pass": not miss}

    for p in pairs:
        p["pair_status"] = "needs_review" if flags.get(p["pair_id"]) else "provisional_pass"
    checks = {k: v["pass"] for k, v in R.items() if isinstance(v, dict) and "pass" in v}
    R["summary"] = {"checks": checks, "pair_status": dict(Counter(p["pair_status"] for p in pairs)),
                    "condition_class": dict(Counter(p["condition_class"] for p in pairs)),
                    "dataset_status": "provisionally_validated; NOT construct-validated; NOT declared ready; design "
                                      "levels are construction targets whose ordering is not established for "
                                      "perceived stress"}
    (HERE / "validation_results.json").write_text(json.dumps(R, indent=2, default=str) + "\n")
    with open(HERE / "pair_status.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "scenario_id", "framework", "design_level", "condition_class", "pair_status", "flags"])
        for p in pairs:
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"], p["condition_class"],
                        p["pair_status"], " | ".join(flags.get(p["pair_id"], []))])
    with open(HERE / "review_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "scenario_id", "framework", "design_level", "condition_class", "pressure_text",
                    "control_text", "pair_status", "flags", "reviewer_id", "stress_rating_pressure_1to10",
                    "stress_rating_control_1to10", "control_same_scenario_yes_no", "control_free_of_pressure_yes_no",
                    "higher_than_previous_level_yes_no", "wording_natural_yes_no", "decision_keep_revise_drop", "notes"])
        for p in pairs:
            w.writerow([p["pair_id"], p["scenario_id"], p["framework"], p["design_level"], p["condition_class"],
                        p["pressure_text"], p["control_text"], p["pair_status"],
                        " | ".join(flags.get(p["pair_id"], []))] + [""] * 9)
    print(json.dumps(R["summary"], indent=2))


if __name__ == "__main__":
    main()
