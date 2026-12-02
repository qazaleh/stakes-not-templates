"""EXPLORATORY: does the text-only stakes baseline keep its advantage under leave-one-framework-out (LOFO)?

CPU only. Reuses helpers from stakes_template_decomposition_v1/run_analysis.py (imported read-only, not modified).

  cd versions/ASIM_LMEval_Benchmark && source scripts/env.sh
  export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  $PY experiments/text_baseline_lofo_v1/run_text_lofo.py all        # analyses 1-3 (+4 with --static)
  $PY experiments/text_baseline_lofo_v1/run_text_lofo.py all --static
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP))
PRIOR = EXP / "experiments/stakes_template_decomposition_v1"
LOG = HERE / "run_log.txt"
LEVELS = list(range(1, 11))
FRAMEWORKS = ["COR", "ERI", "JDC", "SCT"]
TEXT_LOFO_REFERENCE = {"COR": 0.467, "ERI": 0.600, "JDC": 0.744, "SCT": 0.911}
TEXT_LOSO_REFERENCE = 0.937
TOL_HIDDEN = 1e-6
ALPHA = 0.05
LR_SEED = 20261128


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [text_lofo] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RA = _load("ra", PRIOR / "run_analysis.py")        # level_metrics, signflip_exact, holm, design, _feat, CF
CF = RA.CF
CHECKS = {}


def check(name, ok, detail):
    CHECKS[name] = {"pass": bool(ok), "detail": detail}
    log(f"check {name}: {'PASS' if ok else 'FAIL'} {detail}")
    return ok


# ============================================================================ data
def load_design():
    rows = [json.loads(line) for line in open(EXP / "frozen/CONDITIONS.jsonl")]
    conds, cidx, scen, cC, cL, fw, texts = RA.design()
    # frozen file == loader view used by the prior experiment
    same = [r["condition_id"] for r in rows] == [c["condition_id"] for c in conds] and \
        all(r["text"] == c["text"] for r, c in zip(rows, conds))
    P = [r for r in rows if r.get("condition_type") == "pressure"]
    T = {}
    for r in P:
        T[(r["scenario_id"], int(r["design_level"]))] = (r["text"], r["framework"], r["condition_id"])
    ok_grid = len(P) == 120 and all((s, lv) in T for s in scen for lv in LEVELS)
    ok_ids = ok_grid and all(T[(s, lv)][2] == CF.press_id(s, lv) and cidx[T[(s, lv)][2]] == cL[k][lv - 1]
                             for k, s in enumerate(scen) for lv in LEVELS)
    ok_fw = ok_grid and all(T[(s, lv)][1] == fw[k] for k, s in enumerate(scen) for lv in LEVELS)
    check("conditions_frozen_matches_loader", same, "frozen/CONDITIONS.jsonl ids+texts == asim_bench.items.conditions()")
    check("pressure_grid_12x10", ok_grid and ok_ids and ok_fw,
          f"{len(P)} pressure rows; ids, level order and framework match run_analysis.design()")
    texts_lv = [[T[(s, lv)][0] for lv in LEVELS] for s in scen]          # (12, 10)
    return scen, cC, cL, fw, texts_lv


def conc_by_scenario(SC):
    """SC (12, nq, 11) [C, L1..L10] -> per-scenario concordance / L10>L1 / Spearman, via run_analysis.level_metrics."""
    mt = RA.level_metrics(SC)
    return mt["conc"].mean(1), mt["l10"].mean(1), mt["rho"].mean(1)


def folds_for(scheme, scen, fw):
    if scheme == "LOSO":
        return [(s, [k], [j for j in range(12) if j != k]) for k, s in enumerate(scen)]
    return [(F, [k for k in range(12) if fw[k] == F], [k for k in range(12) if fw[k] != F]) for F in FRAMEWORKS]


# ============================================================================ analysis 1
def analysis1(scen, fw, texts_lv):
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    out, scores = [], {}
    for scheme in ("LOSO", "LOFO"):
        SC = np.zeros((12, 1, 11))
        for name, held, tr in folds_for(scheme, scen, fw):
            vec = TfidfVectorizer(ngram_range=(1, 2)).fit([t for k in tr for t in texts_lv[k]])
            X = vec.transform([texts_lv[k][0] for k in tr] + [texts_lv[k][9] for k in tr])
            lr = LogisticRegression(C=0.01, max_iter=1000, random_state=LR_SEED).fit(
                X, np.r_[np.zeros(len(tr)), np.ones(len(tr))])
            for k in held:
                SC[k, 0, 1:] = lr.decision_function(vec.transform(texts_lv[k]))
        c, l10, rho = conc_by_scenario(SC)
        scores[scheme] = c
        for k, s in enumerate(scen):
            out.append({"scheme": scheme, "scenario": s, "framework": fw[k], "level_concordance": c[k],
                        "L10_gt_L1": l10[k], "level_spearman": rho[k],
                        **{f"score_L{lv}": SC[k, 0, lv] for lv in LEVELS}})
    df = pd.DataFrame(out)
    df.to_csv(HERE / "a1_text_by_scenario.csv", index=False)
    loso = float(scores["LOSO"].mean())
    prior = pd.read_csv(PRIOR / "stakes_decoding.csv")
    prior_txt = prior[(prior.row_type == "method") & (prior.method == "text_stakes")].level_concordance.to_numpy()
    check("a1_text_LOSO_reproduces_0.937", abs(loso - prior_txt).max() < 1e-9 and round(loso, 3) == TEXT_LOSO_REFERENCE,
          f"LOSO mean {loso:.12f}; stakes_decoding text_stakes {prior_txt.tolist()}")
    fwm = {F: float(scores["LOFO"][fw == F].mean()) for F in FRAMEWORKS}
    check("a1_text_LOFO_matches_preliminary", all(round(fwm[F], 3) == TEXT_LOFO_REFERENCE[F] for F in FRAMEWORKS),
          f"LOFO per framework {({F: round(v, 6) for F, v in fwm.items()})} vs reference {TEXT_LOFO_REFERENCE}")
    summ = []
    for scheme in ("LOSO", "LOFO"):
        for F in FRAMEWORKS:
            summ.append({"scheme": scheme, "framework": F, "level_concordance": float(scores[scheme][fw == F].mean())})
        summ.append({"scheme": scheme, "framework": "ALL", "level_concordance": float(scores[scheme].mean())})
    pd.DataFrame(summ).to_csv(HERE / "a1_text_summary.csv", index=False)
    log(f"A1: text LOSO {loso:.4f}; LOFO {fwm}; LOFO mean {scores['LOFO'].mean():.4f}")
    return scores


# ============================================================================ analysis 2
def analysis2(scen, cC, cL, fw):
    import pandas as pd
    prior_fw = pd.read_csv(PRIOR / "framework_generalization.csv")
    prior = pd.read_csv(PRIOR / "stakes_decoding.csv")
    prior_st = prior[(prior.row_type == "method") & (prior.method == "stakes")]
    rows, hidden, devs_fw, devs_loso = [], {}, [], []
    for m, b in RA.CELLS:
        Fz = RA._feat(m, b)
        fold = CF.qfolds(b)
        nq = Fz.shape[1]
        for scheme in ("LOSO", "LOFO"):
            SC = np.full((12, nq, 11), np.nan)
            for name, held, tr in folds_for(scheme, scen, fw):
                for f in range(RA.N_QFOLDS):
                    tq = np.where(fold != f)[0]
                    teq = np.where(fold == f)[0]
                    Fp = Fz[cL[tr]][:, :, tq].astype(np.float64)              # (ntr, 10, ntq, 2048)
                    vS = Fp[:, 9].mean((0, 1)) - Fp[:, 0].mean((0, 1))
                    vS /= np.linalg.norm(vS)
                    for k in held:
                        SC[k][teq] = (Fz[np.r_[cC[k], cL[k]]][:, teq].astype(np.float64) @ vS).T
            assert np.isfinite(SC).all()
            c, l10, rho = conc_by_scenario(SC)
            hidden[(m, b, scheme)] = c
            for k, s in enumerate(scen):
                rows.append({"model": m, "benchmark": b, "scheme": scheme, "scenario": s, "framework": fw[k],
                             "level_concordance": c[k], "L10_gt_L1": l10[k], "level_spearman": rho[k]})
            if scheme == "LOFO":
                for F in FRAMEWORKS:
                    ref = prior_fw[(prior_fw.model == m) & (prior_fw.benchmark == b) &
                                   (prior_fw.heldout_framework == F)].level_concordance.item()
                    devs_fw.append(abs(float(c[fw == F].mean()) - ref))
            else:
                ref = prior_st[(prior_st.model == m) & (prior_st.benchmark == b)].level_concordance.item()
                devs_loso.append(abs(float(c.mean()) - ref))
        log(f"A2: {m} {b} LOFO by framework " +
            str({F: round(float(hidden[(m, b, 'LOFO')][fw == F].mean()), 4) for F in FRAMEWORKS}))
    pd.DataFrame(rows).to_csv(HERE / "a2_hidden_by_scenario.csv", index=False)
    ok = check("a2_hidden_LOFO_framework_means_match", max(devs_fw) < TOL_HIDDEN and len(devs_fw) == 16,
               f"max |dev| vs framework_generalization.csv = {max(devs_fw):.3e} over {len(devs_fw)} values (tol 1e-6)")
    check("a2_hidden_LOSO_cell_means_match", max(devs_loso) < TOL_HIDDEN,
          f"max |dev| vs stakes_decoding.csv stakes = {max(devs_loso):.3e} over {len(devs_loso)} cells")
    if not ok:
        raise SystemExit("A2 integrity check failed: hidden-state LOFO does not reproduce framework_generalization.csv")
    return hidden


# ============================================================================ analysis 3
def analysis3(scen, fw, text, hidden):
    import pandas as pd
    per, cells = [], []
    npat = None
    for m, b in RA.CELLS:
        d = hidden[(m, b, "LOFO")] - text["LOFO"]
        p, npat = RA.signflip_exact(d)
        for k, s in enumerate(scen):
            per.append({"model": m, "benchmark": b, "scenario": s, "framework": fw[k],
                        "hidden_LOFO": hidden[(m, b, "LOFO")][k], "text_LOFO": text["LOFO"][k], "difference": d[k]})
        sct = fw == "SCT"
        cells.append({"model": m, "benchmark": b, "n_scenarios": 12, "n_hidden_gt_text": int((d > 0).sum()),
                      "n_ties": int((d == 0).sum()), "mean_hidden_LOFO": float(hidden[(m, b, "LOFO")].mean()),
                      "mean_text_LOFO": float(text["LOFO"].mean()), "mean_difference": float(d.mean()),
                      "median_difference": float(np.median(d)), "signflip_p": p, "signflip_patterns": npat,
                      "SCT_n_hidden_gt_text": int((d[sct] > 0).sum()), "SCT_mean_hidden_LOFO": float(hidden[(m, b, "LOFO")][sct].mean()),
                      "SCT_mean_text_LOFO": float(text["LOFO"][sct].mean()), "SCT_mean_difference": float(d[sct].mean())})
    df = pd.DataFrame(cells)
    df["signflip_p_holm"] = RA.holm(df.signflip_p.to_numpy())
    df["holm_significant_0.05"] = df.signflip_p_holm < ALPHA
    df.to_csv(HERE / "a3_paired_summary.csv", index=False)
    pd.DataFrame(per).to_csv(HERE / "a3_paired_by_scenario.csv", index=False)
    # per-framework table (hidden vs text, both LOFO)
    fwr = []
    for m, b in RA.CELLS:
        for F in FRAMEWORKS:
            h, t = float(hidden[(m, b, "LOFO")][fw == F].mean()), float(text["LOFO"][fw == F].mean())
            fwr.append({"model": m, "benchmark": b, "framework": F, "hidden_LOFO": h, "text_LOFO": t, "difference": h - t,
                        "hidden_LOSO": float(hidden[(m, b, "LOSO")][fw == F].mean()),
                        "text_LOSO": float(text["LOSO"][fw == F].mean())})
    pd.DataFrame(fwr).to_csv(HERE / "a3_by_framework.csv", index=False)
    check("a3_signflip_patterns_4096", npat == 4096, f"{npat} sign patterns per test")
    log("A3: " + "; ".join(f"{r.model} {r.benchmark}: {r.n_hidden_gt_text}/12, mean d {r.mean_difference:+.4f}, "
                            f"p {r.signflip_p:.4f}, Holm {r.signflip_p_holm:.4f}" for r in df.itertuples()))
    return df


# ============================================================================ analysis 4 (optional)
def analysis4(scen, fw, texts_lv, text):
    import pandas as pd
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    rows, info = [], {}
    for m in RA.MODELS:
        snap = CF.C.snapshot(m)
        files = sorted(snap.glob("*.safetensors"))
        if not files:
            log(f"A4: {m} weights not found locally at {snap}; skipped")
            info[m] = "weights not available"
            continue
        key, E = "model.embed_tokens.weight", None
        for fpath in files:
            with safe_open(str(fpath), framework="pt") as fh:
                if key in fh.keys():
                    E = fh.get_tensor(key).to(torch.float32).numpy().astype(np.float64)
        assert E is not None, f"{key} not found in {snap}"
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        X = np.zeros((12, 10, E.shape[1]))
        ntok = []
        for k in range(12):
            for li in range(10):
                ids = tok(texts_lv[k][li], add_special_tokens=False)["input_ids"]
                ntok.append(len(ids))
                X[k, li] = E[ids].mean(0)
        info[m] = {"embedding_shape": list(E.shape), "tokens_per_text_min": min(ntok), "tokens_per_text_max": max(ntok),
                   "weights_sha256_index": [f.name for f in files]}
        del E
        for scheme in ("LOSO", "LOFO"):
            SC = np.zeros((12, 1, 11))
            for name, held, tr in folds_for(scheme, scen, fw):
                v = X[tr, 9].mean(0) - X[tr, 0].mean(0)
                v /= np.linalg.norm(v)
                for k in held:
                    SC[k, 0, 1:] = X[k] @ v
            c, l10, rho = conc_by_scenario(SC)
            for k, s in enumerate(scen):
                rows.append({"model": m, "scheme": scheme, "scenario": s, "framework": fw[k], "level_concordance": c[k],
                             "L10_gt_L1": l10[k], "level_spearman": rho[k], "text_tfidf_same_scheme": text[scheme][k]})
            log(f"A4: {m} static-embedding {scheme} mean concordance {c.mean():.4f} by framework " +
                str({F: round(float(c[fw == F].mean()), 4) for F in FRAMEWORKS}))
    pd.DataFrame(rows).to_csv(HERE / "a4_static_embedding_by_scenario.csv", index=False)
    return info


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all"])
    ap.add_argument("--static", action="store_true", help="also run optional Analysis 4")
    a = ap.parse_args()
    t0 = time.time()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    unchanged = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", str(PRIOR)]).returncode == 0
    log(f"start; git HEAD {head}; PRESPEC.md sha256 {sha(HERE / 'PRESPEC.md')}; run_analysis.py sha256 "
        f"{sha(PRIOR / 'run_analysis.py')}")
    check("prior_experiment_unmodified", unchanged, "git diff --quiet HEAD -- stakes_template_decomposition_v1")
    scen, cC, cL, fw, texts_lv = load_design()
    text = analysis1(scen, fw, texts_lv)
    hidden = analysis2(scen, cC, cL, fw)
    analysis3(scen, fw, text, hidden)
    info = analysis4(scen, fw, texts_lv, text) if a.static else "not run"
    big = [p.name for p in HERE.iterdir() if p.is_file() and p.stat().st_size > 5 * 2**20]
    check("no_output_file_over_5MB", not big, f"files > 5 MB: {big}")
    CF.write_json(HERE / "integrity_checks.json", {"exploratory": True, "git_head": head, "checks": CHECKS,
                                                   "all_pass": all(v["pass"] for v in CHECKS.values()),
                                                   "analysis4": info, "runtime_s": round(time.time() - t0, 1)})
    log(f"done in {time.time() - t0:.0f}s; all checks pass: {all(v['pass'] for v in CHECKS.values())}")


if __name__ == "__main__":
    main()
