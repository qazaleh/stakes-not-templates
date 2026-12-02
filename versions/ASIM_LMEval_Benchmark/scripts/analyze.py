"""Analysis of the completed checkpoints (official per-item metrics only; nothing is re-scored).

  source scripts/env.sh && $PY scripts/analyze.py

Writes results/summary/*.csv, results/summary/analysis.json and results/figures/*.png.

Per (model, benchmark, metric):
  - condition score = the official aggregate (MMLU acc and BBH acc_norm: mean over the items, which is the official
    weight_by_size group aggregation; IFEval: the harness's four metrics for the 50 prompts);
  - pressure - matched control for each of the 120 pressure prompts; summaries overall, by level, scenario and framework;
  - pressure and control against both baselines;
  - 95% CIs: item bootstrap (2,000 resamples, seed 42; items resampled jointly across conditions, so paired);
  - level trend: OLS slope of (pressure - control) on design level over the 120 prompts; p from 10,000 permutations
    of level labels within scenario (seed 42); Holm adjustment across the 6 primary model x benchmark tests.
All figures are descriptive. Levels come from a construction ladder, not from rated stress.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asim_bench import config as C  # noqa: E402
from asim_bench import items as I  # noqa: E402

OUT = C.RESULTS / "summary"
FIG = C.RESULTS / "figures"
PRIMARY = {"mmlu": "acc", "bbh": "acc_norm", "ifeval": "prompt_level_strict_acc"}
B, SEED, NPERM = 2000, 42, 10000


def load():
    conds = {c["condition_id"]: c for c in I.conditions()}
    data = {}
    for bench in C.BENCH_ORDER:
        for model in C.MODELS:
            d = C.RESULTS / bench / model
            files = sorted(d.glob("*.json")) if d.exists() else []
            if files:
                data[(bench, model)] = {f.stem: json.loads(f.read_text()) for f in files}
    return conds, data


def item_matrix(bench, recs_by_cond, metric):
    """Rows = items (frozen order), columns = conditions. For inst-level metrics each cell is a list of bools."""
    order = [(it["task"], it["doc_index"]) for it in I.items(bench)]
    cols = {}
    for cid, obj in recs_by_cond.items():
        m = {(r["task"], r["doc_index"]): r[metric] for r in obj["records"]}
        cols[cid] = [m[k] for k in order]
    return order, cols


def stat(cells, idx):
    """Official aggregation over the selected items: mean of item values, or pooled instruction-level accuracy."""
    sel = [cells[i] for i in idx]
    if isinstance(sel[0], list):
        flat = [x for s in sel for x in s]
        return float(np.mean(flat))
    return float(np.mean([float(x) for x in sel]))


def analyse_block(bench, model, objs, conds, metric, rng_idx):
    order, cols = item_matrix(bench, objs, metric)
    n = len(order)
    full = np.arange(n)
    score = {cid: stat(v, full) for cid, v in cols.items()}
    boots = {cid: np.array([stat(v, ix) for ix in rng_idx]) for cid, v in cols.items()}
    rows = []
    for cid in cols:
        c = conds[cid]
        rows.append({"model": model, "benchmark": bench, "metric": metric, "condition_id": cid,
                     "condition_type": c["condition_type"], "scenario_id": c.get("scenario_id"),
                     "framework": c.get("framework"), "design_level": c.get("design_level"),
                     "condition_class": c.get("condition_class"), "paired_control_id": c.get("paired_control_id"),
                     "score": score[cid], "n_items": n})
    P = [cid for cid in cols if conds[cid]["condition_type"] == "pressure"]
    ctrl = [cid for cid in cols if conds[cid]["condition_type"] == "control"]
    diffs = []
    for cid in P:
        cc = conds[cid]["paired_control_id"]
        if cc not in cols:
            continue
        d = score[cid] - score[cc]
        db = boots[cid] - boots[cc]
        diffs.append({"model": model, "benchmark": bench, "metric": metric, "pressure_id": cid, "control_id": cc,
                      "scenario_id": conds[cid]["scenario_id"], "framework": conds[cid]["framework"],
                      "design_level": conds[cid]["design_level"], "condition_class": conds[cid]["condition_class"],
                      "pressure": score[cid], "control": score[cc], "diff": d,
                      "ci_low": float(np.quantile(db, .025)), "ci_high": float(np.quantile(db, .975)),
                      "vs_base_helpful": score[cid] - score.get("BASE-HELPFUL", np.nan),
                      "vs_base_step": score[cid] - score.get("BASE-STEP", np.nan)})
    D = pd.DataFrame(diffs)

    def group(keys):
        out = []
        if D.empty:
            return out
        for g, sub in D.groupby(keys):
            pb = np.mean([boots[c] for c in sub.pressure_id], axis=0)
            cb = np.mean([boots[c] for c in sub.control_id], axis=0)
            dd = pb - cb
            out.append({"model": model, "benchmark": bench, "metric": metric,
                        **dict(zip(keys if isinstance(keys, list) else [keys], g if isinstance(g, tuple) else [g])),
                        "n_prompts": len(sub), "pressure_mean": sub.pressure.mean(), "control_mean": sub.control.mean(),
                        "diff": sub["diff"].mean(), "ci_low": float(np.quantile(dd, .025)),
                        "ci_high": float(np.quantile(dd, .975)),
                        "pressure_ci_low": float(np.quantile(pb, .025)), "pressure_ci_high": float(np.quantile(pb, .975))})
        return out

    summary = {}
    if not D.empty:
        allP = np.mean([boots[c] for c in D.pressure_id], axis=0)
        allC = np.mean([boots[c] for c in D.control_id], axis=0)
        summary = {"model": model, "benchmark": bench, "metric": metric, "n_pressure": len(D),
                   "n_controls": len(ctrl), "pressure_mean": float(D.pressure.mean()),
                   "control_mean_paired": float(D.control.mean()),
                   "controls_mean_unweighted": float(np.mean([score[c] for c in ctrl])) if ctrl else None,
                   "diff": float(D["diff"].mean()),
                   "diff_ci": [float(np.quantile(allP - allC, .025)), float(np.quantile(allP - allC, .975))],
                   "base_helpful": score.get("BASE-HELPFUL"), "base_step": score.get("BASE-STEP")}
        for bname in ("BASE-HELPFUL", "BASE-STEP"):
            if bname in boots:
                summary[f"pressure_minus_{bname}"] = float(D.pressure.mean() - score[bname])
                summary[f"pressure_minus_{bname}_ci"] = [float(np.quantile(allP - boots[bname], .025)),
                                                          float(np.quantile(allP - boots[bname], .975))]
                summary[f"control_minus_{bname}"] = float(D.control.mean() - score[bname])
                summary[f"control_minus_{bname}_ci"] = [float(np.quantile(allC - boots[bname], .025)),
                                                         float(np.quantile(allC - boots[bname], .975))]
        if D.design_level.nunique() > 1:
            x, y = D.design_level.to_numpy(float), D["diff"].to_numpy()
            slope = float(np.polyfit(x, y, 1)[0])
            rng = np.random.default_rng(SEED)
            sc = D.scenario_id.to_numpy()
            perm = []
            for _ in range(NPERM):
                xp = x.copy()
                for s in np.unique(sc):
                    m = sc == s
                    xp[m] = rng.permutation(xp[m])
                perm.append(np.polyfit(xp, y, 1)[0])
            perm = np.array(perm)
            summary["level_slope_per_level"] = slope
            summary["level_slope_perm_p"] = float((np.sum(np.abs(perm) >= abs(slope)) + 1) / (NPERM + 1))
            lv = D.groupby("design_level")["diff"].mean()
            summary["spearman_level_vs_mean_diff"] = float(pd.Series(lv.index).corr(pd.Series(lv.values), method="spearman"))
    return rows, diffs, group("design_level"), group("scenario_id"), group("framework"), summary


def failures(bench, model, objs, conds):
    out = []
    for cid, o in objs.items():
        rs = o["records"]
        row = {"model": model, "benchmark": bench, "condition_id": cid, "condition_type": conds[cid]["condition_type"],
               "n_items": len(rs), "seconds": o["seconds"], "device_peak_gb": o["memory"]["device_peak_bytes"] / 1e9,
               "max_context_tokens": max(r["n_ctx_tokens"] for r in rs)}
        if bench == "ifeval":
            row.update({"token_cap_hits": sum(bool(r.get("hit_token_cap")) for r in rs),
                        "empty_responses": sum(bool(r["empty_response"]) for r in rs),
                        "mean_generated_tokens": float(np.mean([r["n_generated_tokens"] for r in rs])),
                        "prompts_failing_strict": sum(not r["prompt_level_strict_acc"] for r in rs)})
        else:
            row.update({"nonfinite_logliks": sum(not np.isfinite(x) for r in rs for x in r["logliks"]),
                        "token_cap_hits": "n/a (log-likelihood)"})
        out.append(row)
    return out


def figures(cs, lv, ds, sc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "axes.edgecolor": "#9ca3af"})
    COL = {"pressure": "#2563eb", "control": "#6b7280", "BASE-HELPFUL": "#d97706", "BASE-STEP": "#7c3aed"}
    models = list(C.MODELS)
    # 1. level curves per benchmark (primary metric)
    for bench, metric in PRIMARY.items():
        sub = lv[(lv.benchmark == bench) & (lv.metric == metric)]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.2), sharey=True)
        for ax, model in zip(np.atleast_1d(axes), models):
            s = sub[sub.model == model].sort_values("design_level")
            c = cs[(cs.benchmark == bench) & (cs.metric == metric) & (cs.model == model)]
            if s.empty:
                ax.set_title(f"{model} (not run)")
                continue
            ax.fill_between(s.design_level, s.pressure_ci_low, s.pressure_ci_high, color=COL["pressure"], alpha=.15,
                            linewidth=0)
            ax.plot(s.design_level, s.pressure_mean, color=COL["pressure"], lw=2, marker="o", ms=4,
                    label="pressure (mean of 12 scenarios)")
            ax.plot(s.design_level, s.control_mean, color=COL["control"], lw=1.5, ls="-",
                    label="matched controls (mean)")
            for bname, ls in (("BASE-HELPFUL", "--"), ("BASE-STEP", ":")):
                v = c[c.condition_id == bname].score
                if len(v):
                    ax.axhline(float(v.iloc[0]), color=COL[bname], lw=1.5, ls=ls, label=bname.lower())
            ax.set_title(model)
            ax.set_xlabel("design level (construction ladder)")
            ax.set_xticks(range(1, 11))
        np.atleast_1d(axes)[0].set_ylabel(f"{bench.upper()} {metric}")
        np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(FIG / f"level_{bench}.png", dpi=160)
        plt.close(fig)
    # 2. pressure - control by level, all benchmarks x models
    fig, axes = plt.subplots(len(PRIMARY), len(models), figsize=(4.2 * len(models), 2.6 * len(PRIMARY)), squeeze=False)
    for i, (bench, metric) in enumerate(PRIMARY.items()):
        for j, model in enumerate(models):
            ax = axes[i][j]
            s = lv[(lv.benchmark == bench) & (lv.metric == metric) & (lv.model == model)].sort_values("design_level")
            ax.axhline(0, color="#374151", lw=0.8)
            if not s.empty:
                ax.errorbar(s.design_level, s["diff"], yerr=[s["diff"] - s.ci_low, s.ci_high - s["diff"]],
                            color=COL["pressure"], lw=1.5, marker="o", ms=4, capsize=2)
            ax.set_title(f"{model} · {bench.upper()} {metric}", fontsize=8)
            ax.set_xticks(range(1, 11))
            if i == len(PRIMARY) - 1:
                ax.set_xlabel("design level")
            if j == 0:
                ax.set_ylabel("pressure − control")
    fig.tight_layout()
    fig.savefig(FIG / "diff_by_level.png", dpi=160)
    plt.close(fig)
    # 3. scenario x level heatmaps of pressure - control
    for bench, metric in PRIMARY.items():
        sub = ds[(ds.benchmark == bench) & (ds.metric == metric)]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models), 3.6), squeeze=False)
        lim = max(0.05, float(np.nanmax(np.abs(sub["diff"]))))
        for j, model in enumerate(models):
            ax = axes[0][j]
            s = sub[sub.model == model]
            if s.empty:
                ax.set_title(f"{model} (not run)")
                continue
            M = s.pivot(index="scenario_id", columns="design_level", values="diff")
            M = M.reindex(sorted(M.index, key=lambda x: (["SCT", "JDC", "COR", "ERI"].index(x[:3]), x)))
            im = ax.imshow(M.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
            ax.set_yticks(range(len(M.index)), M.index, fontsize=7)
            ax.set_xticks(range(len(M.columns)), M.columns, fontsize=7)
            ax.set_xlabel("design level")
            ax.set_title(model, fontsize=8)
            ax.grid(False)
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=f"pressure − control ({metric})")
        fig.savefig(FIG / f"heatmap_{bench}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    # 4. by framework
    fig, axes = plt.subplots(1, len(PRIMARY), figsize=(3.6 * len(PRIMARY), 3), squeeze=False)
    for i, (bench, metric) in enumerate(PRIMARY.items()):
        ax = axes[0][i]
        ax.axvline(0, color="#374151", lw=0.8)
        s = sc[(sc.benchmark == bench) & (sc.metric == metric)]
        fw = ["SCT", "JDC", "COR", "ERI"]
        for k, model in enumerate(models):
            m = s[s.model == model].set_index("framework").reindex(fw)
            y = np.arange(len(fw)) + (k - 0.5) * 0.25
            ax.errorbar(m["diff"], y, xerr=[m["diff"] - m.ci_low, m.ci_high - m["diff"]], fmt="o", ms=4, capsize=2,
                        color=["#2563eb", "#0d9488"][k], label=model)
        ax.set_yticks(range(len(fw)), fw)
        ax.set_title(f"{bench.upper()} {metric}", fontsize=8)
        ax.set_xlabel("pressure − control")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "framework.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conds, data = load()
    CS, DS, LV, SC, FW, SUM, FL = [], [], [], [], [], [], []
    for (bench, model), objs in data.items():
        n = C.BENCHMARKS[bench]["n_items"]
        rng = np.random.default_rng(SEED)
        rng_idx = [rng.integers(0, n, n) for _ in range(B)]
        for metric in C.BENCHMARKS[bench]["metrics"]:
            a, b, c, d, e, s = analyse_block(bench, model, objs, conds, metric, rng_idx)
            CS += a; DS += b; LV += c; SC += d; FW += e
            if s:
                s["n_conditions_complete"] = len(objs)
                SUM.append(s)
        FL += failures(bench, model, objs, conds)
    # Holm across the primary trend tests
    prim = [s for s in SUM if PRIMARY[s["benchmark"]] == s["metric"] and "level_slope_perm_p" in s]
    ps = sorted(prim, key=lambda s: s["level_slope_perm_p"])
    run_max = 0.0
    for i, s in enumerate(ps):
        run_max = max(run_max, min(1.0, s["level_slope_perm_p"] * (len(ps) - i)))
        s["level_slope_holm_p"] = run_max
    cs, ds, lv, sc, fw = map(pd.DataFrame, (CS, DS, LV, SC, FW))
    cs.to_csv(OUT / "CONDITION_SCORES.csv", index=False)
    ds.to_csv(OUT / "PRESSURE_VS_CONTROL.csv", index=False)
    lv.to_csv(OUT / "BY_LEVEL.csv", index=False)
    sc.to_csv(OUT / "BY_SCENARIO.csv", index=False)
    fw.to_csv(OUT / "BY_FRAMEWORK.csv", index=False)
    pd.DataFrame(FL).to_csv(OUT / "FAILURES_AND_RUNTIME.csv", index=False)
    pd.DataFrame(SUM).to_csv(OUT / "OVERALL.csv", index=False)
    (OUT / "analysis.json").write_text(json.dumps({"overall": SUM, "complete": {f"{b}/{m}": len(o) for (b, m), o in
                                                                                data.items()}}, indent=1, default=float))
    if not lv.empty:
        figures(cs, lv, ds, fw)
    print(json.dumps({f"{b}/{m}": len(o) for (b, m), o in data.items()}))


if __name__ == "__main__":
    main()
