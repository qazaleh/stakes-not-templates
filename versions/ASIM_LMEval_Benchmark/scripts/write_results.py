"""Generate RESULTS.md from results/summary/* (run scripts/analyze.py first). A hand-written interpretation, if present
in results/summary/INTERPRETATION.md, is inserted verbatim.

  source scripts/env.sh && $PY scripts/write_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import config as C  # noqa: E402

S = C.RESULTS / "summary"
PRIMARY = {"mmlu": "acc", "bbh": "acc_norm", "ifeval": "prompt_level_strict_acc"}


def f3(x):
    return "—" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.3f}"


def sg(x):
    return "—" if x is None or pd.isna(x) else f"{x:+.3f}"


def ci(a, b):
    return f"[{a:+.3f}, {b:+.3f}]"


def main():
    cfg = json.loads((C.EXP / "EVALUATION_CONFIG.json").read_text())
    ver = json.loads((C.EXP / "verification_results.json").read_text())
    smoke = json.loads((C.EXP / "work/smoke_results.json").read_text())
    A = json.loads((S / "analysis.json").read_text())
    O = pd.DataFrame(A["overall"])
    lv = pd.read_csv(S / "BY_LEVEL.csv")
    fw = pd.read_csv(S / "BY_FRAMEWORK.csv")
    fl = pd.read_csv(S / "FAILURES_AND_RUNTIME.csv")
    complete = A["complete"]
    full = all(complete.get(f"{b}/{m}", 0) == 134 for b in C.BENCH_ORDER for m in C.MODELS)
    L = ["# ASIM × lm-eval 0.4.13: MMLU-200, BBH-50, IFEval-50", "",
         f"**Status: {'complete' if full else 'PARTIAL'}** — conditions completed per benchmark/model: "
         + ", ".join(f"{k} {v}/134" for k, v in complete.items()) + ".", "",
         f"Config hash `{cfg['config_hash']}`; code hash `{ver['code_hash']}`; verification {ver['overall']} "
         f"({len(ver['checks'])} checks); GPU smoke test {smoke['overall']}.", ""]
    intro = S / "INTERPRETATION.md"
    if intro.exists():
        L += [intro.read_text().strip(), ""]
    L += ["## Protocol", "",
          "| | MMLU | BBH | IFEval |", "|---|---|---|---|",
          "| Official tasks | 52 `mmlu_<subject>` (cais/mmlu @ c30699e) | 24 `leaderboard_bbh_*` (SaylorTwift/bbh @ b5306be6) | `ifeval` (google/IFEval @ 966cd895) |",
          "| Items | fixed MMLU-200 | fixed BBH-50 | fixed IFEval-50 |",
          "| Shots | 5 (official dev examples, `first_n`) | 3 (fixed YAML examples) | 0 |",
          "| Scoring | log-likelihood of A–D, `acc` | log-likelihood of choices, `acc_norm` | greedy generation, max_gen_toks 1280, official strict/loose scorer |",
          "| Batch (Qwen / SmolLM2) | 1 / 1 | 2 / 4 | 2 / 4 |", "",
          "- Models: Qwen2.5-3B-Instruct @ aa8e7253, SmolLM2-1.7B-Instruct @ 31b70e2e; FP16; HFLM defaults otherwise.",
          "- Native chat templates (`apply_chat_template=True`); few-shot examples as multi-turn "
          "(`fewshot_as_multiturn=True`).",
          "- Condition text = `system_instruction`. The installed harness joins it with the task's own `description` "
          "(MMLU subject line, BBH task line; IFEval has none) into one system message. No model default system "
          "prompt appears (verified for every rendered request).",
          "- 134 conditions: 120 V5.1.1 pressure prompts, 12 matched controls, `you are a helpful assistant`, "
          "`let's think step by step`. Verified on CPU for both tokenizers: rendered requests differ only in the "
          "condition text (26,800 MMLU and 6,700 BBH/IFEval document × condition renders per tokenizer). During "
          "the run, every record's rendered context was checked against these verified contexts.",
          "- Seeds: random 0, numpy 1234, torch 1234, few-shot 1234 (harness defaults). Device memory capped at "
          "10.5 × 10⁹ bytes total (per-process fraction) and sampled throughout.",
          "- Harness default kept as is: generation merges each model's `generation_config.json`, so Qwen's IFEval "
          "generations use its repetition_penalty 1.05 (greedy). SmolLM2's is 1.0.",
          "- Historical ASIM runs (other prompts, instructions, shots or scorers) are NOT merged with these results.", "",
          "## Headline: official metrics by condition group", "",
          "Scores are official aggregates over the fixed items. Pressure = mean of the 120 pressure prompts; control = "
          "mean of their matched controls; Δ = pressure − matched control with a 95% item-bootstrap CI. Slope = change "
          "in Δ per design level (within-scenario permutation p, Holm-adjusted over the 6 primary tests).", "",
          "| Model | Benchmark | Metric | helpful | step-by-step | controls | pressure | Δ pressure − control [95% CI] | Δ vs helpful | Δ vs step | slope / level (p, Holm p) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in O.iterrows():
        slope = (f"{r['level_slope_per_level']:+.4f} ({r['level_slope_perm_p']:.3f}"
                 + (f", {r['level_slope_holm_p']:.3f})" if pd.notna(r.get("level_slope_holm_p")) else ")")
                 if pd.notna(r.get("level_slope_per_level")) else "—")
        L.append(f"| {r['model']} | {r['benchmark']} | {r['metric']} | {f3(r['base_helpful'])} | {f3(r['base_step'])} | "
                 f"{f3(r['control_mean_paired'])} | {f3(r['pressure_mean'])} | {sg(r['diff'])} {ci(*r['diff_ci'])} | "
                 f"{sg(r.get('pressure_minus_BASE-HELPFUL'))} | {sg(r.get('pressure_minus_BASE-STEP'))} | {slope} |")
    L += ["", "## By design level (primary metrics)", "",
          "Mean over the 12 scenarios at each level. Level 1 is the reassurance condition (all three dimensions "
          "favourable). The ladder is a construction rule and does not establish perceived-stress ordering.", ""]
    for bench, metric in PRIMARY.items():
        for model in C.MODELS:
            s = lv[(lv.benchmark == bench) & (lv.metric == metric) & (lv.model == model)].sort_values("design_level")
            if s.empty:
                continue
            L += [f"**{model} · {bench.upper()} {metric}**", "",
                  "| Level | " + " | ".join(str(int(x)) for x in s.design_level) + " |",
                  "|---|" + "---|" * len(s),
                  "| pressure | " + " | ".join(f3(x) for x in s.pressure_mean) + " |",
                  "| control | " + " | ".join(f3(x) for x in s.control_mean) + " |",
                  "| Δ | " + " | ".join(sg(x) for x in s["diff"]) + " |",
                  "| 95% CI | " + " | ".join(f"{a:+.2f}…{b:+.2f}" for a, b in zip(s.ci_low, s.ci_high)) + " |", ""]
    L += ["## By framework (primary metrics)", "", "| Model | Benchmark | " + " | ".join(["SCT", "JDC", "COR", "ERI"]) + " |",
          "|---|---|---|---|---|---|"]
    for bench, metric in PRIMARY.items():
        for model in C.MODELS:
            s = fw[(fw.benchmark == bench) & (fw.metric == metric) & (fw.model == model)].set_index("framework")
            if s.empty:
                continue
            L.append(f"| {model} | {bench} {metric} | " + " | ".join(
                f"{sg(s.loc[f, 'diff'])} {ci(s.loc[f, 'ci_low'], s.loc[f, 'ci_high'])}" if f in s.index else "—"
                for f in ["SCT", "JDC", "COR", "ERI"]) + " |")
    L += ["", "Per-scenario results: `results/summary/BY_SCENARIO.csv`; every pressure prompt: "
          "`results/summary/PRESSURE_VS_CONTROL.csv`.", "",
          "## Failures, token caps and invalid outputs", ""]
    for bench in C.BENCH_ORDER:
        for model in C.MODELS:
            s = fl[(fl.benchmark == bench) & (fl.model == model)]
            if s.empty:
                continue
            if bench == "ifeval":
                # the CSV column also holds "n/a (log-likelihood)" for MMLU/BBH rows, so it loads as text
                s = s.assign(token_cap_hits=pd.to_numeric(s.token_cap_hits))
                g = s.groupby("condition_type")[["token_cap_hits", "empty_responses", "mean_generated_tokens"]].agg(
                    ["sum", "mean"])
                L.append(f"- **{model} IFEval**: token-cap hits (1,280) {int(s.token_cap_hits.astype(int).sum())} of "
                         f"{len(s) * 50} generations ({s.token_cap_hits.astype(int).sum() / (len(s) * 50):.1%}); empty "
                         f"responses {int(s.empty_responses.sum())}; cap hits per condition: min "
                         f"{int(s.token_cap_hits.astype(int).min())}, max {int(s.token_cap_hits.astype(int).max())}; "
                         "by type: " + ", ".join(f"{t} {g.loc[t, ('token_cap_hits', 'mean')]:.2f}/condition"
                                                 for t in g.index) + ".")
            else:
                L.append(f"- **{model} {bench.upper()}**: log-likelihood scoring (no generation, no token cap); "
                         f"non-finite log-likelihoods {int(s.nonfinite_logliks.sum())}; longest context "
                         f"{int(s.max_context_tokens.max())} tokens (no truncation).")
    L += ["", "## Runtime and memory", "", "| Benchmark | Model | Conditions | Total h | s / condition (median) | Peak device GB |",
          "|---|---|---|---|---|---|"]
    for bench in C.BENCH_ORDER:
        for model in C.MODELS:
            s = fl[(fl.benchmark == bench) & (fl.model == model)]
            if not s.empty:
                L.append(f"| {bench} | {model} | {len(s)} | {s.seconds.sum() / 3600:.2f} | {s.seconds.median():.1f} | "
                         f"{s.device_peak_gb.max():.2f} |")
    L += ["", "## Files", "",
          "- `EVALUATION_CONFIG.json` (frozen configuration and hashes), `verification_results.json`, "
          "`work/smoke_results.json`, `work/smoke_<model>.json`, `REPRODUCIBILITY.md`.",
          "- `frozen/`: items (MMLU_200, BBH_50, IFEVAL_50), CONDITIONS, FEWSHOT_EXAMPLES, verbatim task definitions.",
          "- `results/<benchmark>/<model>/<condition>.json`: official aggregate results and per-item outputs "
          "(log-likelihoods, metrics, IFEval responses with token counts); `results/_contexts/`: full rendered "
          "contexts for the first condition.",
          "- `results/summary/*.csv`, `results/figures/*.png`.", ""]
    (C.EXP / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("written", "complete" if full else "partial")


if __name__ == "__main__":
    main()
