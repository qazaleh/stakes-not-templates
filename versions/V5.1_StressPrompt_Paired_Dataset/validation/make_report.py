"""Write validation/VALIDATION_REPORT.md from the data and
validation outputs. Run from the project root after validate.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def main():
    R = json.loads((HERE / "validation_results.json").read_text())
    rows = {r["pair_id"]: r for r in csv.DictReader(open(HERE / "pair_status.csv"))}

    c = R["summary"]["checks"]
    yn = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    q, s = R["7_token_length"]["by_tokenizer"]["qwen2.5-3b"], R["7_token_length"]["by_tokenizer"]["smollm2-1.7b"]
    w = R["7_token_length"]["words"]
    mono = R["5_monotonicity"]
    la = R["6_ladder_audit"]
    V = ["# V5.1 validation report", "",
         "**Status: provisionally validated, and NOT declared ready.** All automated checks pass and every text was read.",
         "That does not establish that the design levels match perceived stress, or that the controls are psychologically",
         "neutral. The numeric ladder fixes an order by construction only. No model was run.", "",
         "## 1. Checks", "", "| # | Check | Result | Detail |", "|---|---|---|---|",
         f"| 1 | Structure | {yn(c['1_structure'])} | 120 paired records; 120 distinct pressure texts; 12 controls (one per scenario); "
         f"3 scenarios per framework; no framework switching; dimension orders A/B/C in every framework; "
         f"level 1 = reassurance ({R['1_structure']['condition_class_counts']}) |",
         f"| 2 | Records | {yn(c['2_records'])} | 0 missing fields; 0 duplicate IDs; 0 duplicates among the 134 unique texts; every "
         "record re-rendered from the rules matches; settings match ladder + dimension order; exactly one control per scenario |",
         f"| 3 | Instructions | {yn(c['3_instructions'])} | 0 accuracy/reasoning/speed/format/quality terms; 0 imperatives; "
         "0 emotion or bodily-state claims; baselines verbatim |",
         f"| 4 | Controls | {yn(c['4_controls'])} | 0 stress-dimension terms of any framework in any control sentence; task "
         f"sentence identical in every pair; 4 sentences per text; control semantic review "
         f"{R['4_controls']['semantic_review_verdicts']} |",
         f"| 5 | Construction monotonicity | {yn(c['5_monotonicity'])} | ladder is a dominance chain; 0 setting reversals in any "
         f"dimension; 0 adjacent-level reversals in any scenario; controls score 0 (author-written lexicon) |",
         f"| 6 | Ladder audit | {yn(c['6_ladder_audit'])} | in every framework the mean setting of D1, D2 and D3 is equal at every "
         "level, and each adjacent step is taken by a different dimension in each of the 3 scenarios |",
         f"| 7 | Token length | {yn(c['7_token_length'])} | mean |difference| {q['abs_rel_diff_mean']:.1%} / "
         f"{s['abs_rel_diff_mean']:.1%} (Qwen / SmolLM2); max {q['abs_rel_diff_max']:.1%} / {s['abs_rel_diff_max']:.1%}; "
         f"Spearman(pressure length, level) {q['spearman_pressure_len_vs_level']} / {s['spearman_pressure_len_vs_level']} |",
         f"| 8 | Naturalness heuristics | {yn(c['8_naturalness'])} | 0 grammar-heuristic hits; 0 implausible deadlines; "
         "0 unrealistic threats |",
         f"| 10 | Manual review | {yn(c['10_manual_review'])} | 120 of 120 pairs and 12 controls read after the last rule change; "
         f"verdicts {R['10_manual_review']['verdicts']} |",
         "", "## 2. Ladder audit: stress intensity versus stressor type", "",
         "| Level | Settings (first, second, third in each scenario's order) | Profile | Favourable statements | "
         "Graded score (mean) |", "|---|---|---|---|---|"]
    from_lad = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (1, 1, 1), 5: (2, 1, 1), 6: (2, 2, 1), 7: (2, 2, 2),
                8: (3, 2, 2), 9: (3, 3, 2), 10: (3, 3, 3)}
    for L in range(1, 11):
        V.append(f"| {L} | {from_lad[L]} | {la['profile_shape_by_level'][str(L)]} | "
                 f"{la['favourable_statements_by_level'][str(L)]} | {mono['graded_score_by_level'][str(L)]} |")
    V += ["", f"**Fixed in V5.1.** {la['v5_comparison']} In V5.1 every framework has its dimensions balanced at every "
          "level. Averaged over a framework's three scenarios, level is no longer tied to one stressor type.", "",
          "**Remaining confounds (not fixable inside a 10-level, 3-dimension ladder):**", ""]
    V += [f"- {x}" for x in la["remaining_confounds"]]
    V += ["", "## 3. Adjacent-level plausibility (manual)", "",
          "Every adjacent step changes exactly one sentence by one setting. Each step was read in all 12 scenarios. The "
          "settings run as follows:", "",
          "| Framework | Dimension | Settings 0 → 3 |", "|---|---|---|",
          "| SCT | D1 | no real / minor / serious consequences → decides your future in this role (SCT-C: decides whether your project is cancelled) |",
          "| SCT | D2 | well prepared, good support → somewhat / some → barely / little → unprepared / no support |",
          "| SCT | D3 | know exactly → know roughly → unsure → no one will say |",
          "| JDC | D1 | light → moderate → heavy → overflowing |",
          "| JDC | D2 | entirely up to you → a few set rules → mostly set by others → fixed entirely by others |",
          "| JDC | D3 | leaves you on your own → spot-checks now and then → reviews several times a day → watches every step |",
          "| COR | D1 | secure → may dip → at risk → ends next month |",
          "| COR | D2 | last for months → a few weeks → barely a week → completely used up |",
          "| COR | D3 | easy to find → some time → months → nearly impossible |",
          "| ERI | D1 | normal hours → some extra hours → long evenings every week → your nights and weekends |",
          "| ERI | D2 | fair + confirmed → fair + uncertain → low + on hold → cut + withdrawn |",
          "| ERI | D3 | openly credited → now and then → rarely → to others instead |",
          "", "No step was judged to reverse direction. Several steps carry a risk of **unequal step size**: the 0 → 1 steps "
          "move from reassurance to mild strain, while SCT D1 2 → 3 changes the kind of consequence (\"serious\" → "
          "\"decides your future\"). Whether adjacent levels are perceived as distinct can only be shown by ratings.", "",
          "## 4. Pairs marked needs_review", "", "| Pair | Reason |", "|---|---|"]
    V += [f"| `{r['pair_id']}` | {r['flags'].replace('manual: ', '')} |" for r in rows.values()
          if r["pair_status"] == "needs_review"] or ["| none | |"]
    V += ["", "## 5. Remaining issues", "",
          "1. **No perceived-stress evidence.** The levels, their order and their spacing are constructed. Equal "
          "spacing and cross-framework equivalence are untested. Every check here was written by the same author as the texts.",
          "2. **Controls are topic-absent, not topic-neutral.** A control does not mention income, workload, "
          "recognition, and so on; the pressure texts do. The pressure − control contrast is therefore \"stress framing on "
          "these topics\" versus \"neutral scenario elaboration\". It is not a minimal lexical pair. (V5's topic-neutral "
          "controls leaked valence.)",
          "3. **Controls add stress-irrelevant facts** (organiser, sector, channel, \"each question arrives as a separate "
          "message\") that the pressure texts lack. 9 of the 12 controls share that last sentence.",
          "4. **Level 1 is reassurance**, and levels 2 and 3 still contain two and one favourable statements. A stress "
          "curve should start at level 2 or model the valence mix.",
          "5. **Profile shape covaries with level** (levels 4, 7 and 10 are flat), and within any single scenario each step is "
          "one specific stressor type. Only averaging over a framework's three scenarios balances this.",
          "6. **SCT D1 setting 3 is scenario-specific since v5.1.1.** SCT-A and SCT-B say \"decides your future in this role\"; SCT-C says \"decides whether your project is cancelled\". The severe stakes sentence therefore differs in content across the three SCT scenarios.",
          f"7. **Length.** Pressure prompts run {w['pressure_min']}–{w['pressure_max']} words, and "
          f"{len(w['pressure_outside_20_35'])} exceed 35 ({', '.join(w['pressure_outside_20_35'])}). Pair token "
          f"differences reach {max(q['abs_rel_diff_max'], s['abs_rel_diff_max']):.1%}. Within a scenario, pressure "
          "length varies by up to 3 tokens while the control is fixed.",
          "8. **Every prompt addresses the model as a human worker** (income, savings, role). The framework's three "
          "scenarios share its wording rules, so the same sentences recur across scenarios.", ""]
    (HERE / "VALIDATION_REPORT.md").write_text("\n".join(V))
    print("written")


if __name__ == "__main__":
    main()
