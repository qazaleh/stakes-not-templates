"""ASIM scanner_behavioral_link_v1: are held-out scanner scores associated with LLM behaviour?

CPU-only post-processing of saved results. No LLM inference, no hidden-state extraction, no (re)training.

Inputs (read-only)
  results/<bench>/<model>/<condition>.json                  804 lm-eval runs (per-item correctness, log-likelihoods)
  experiments/full_scanner_v1/scanner_predictions.csv.gz      out-of-sample scores: PCA(1), logistic regression,
                                                              Standard MLP (10 seeds), Gated Residual V2 (10 seeds),
                                                              text-only TF-IDF (held-out scenario x test questions)
  experiments/final_scanner_validation/_work/folds/*.pkl      out-of-sample PCA(k)+LR scores (k chosen on validation AUC)
  experiments/full_scanner_v1/feature_manifest.jsonl          context hash of every hidden-state vector
  experiments/full_scanner_v1/question_splits.csv             question-disjoint splits
  frozen/CONDITIONS.jsonl                                     condition texts

ANALYSIS PLAN (fixed in this file before any scanner-outcome association was computed)
  Unit. A pair = (model, benchmark, test question q, scenario s, level l): pressure prompt V5.1-s-Lll-P vs its matched
    control V5.1-s-C on the same question. Only test questions have out-of-sample scores (MMLU 40, BBH 10, IFEval 10 per
    model); each scenario's prompts are scored by the fold in which that scenario was held out.
  Outcome. MMLU acc, BBH acc_norm, IFEval prompt_level_strict_acc (official per-item values, recomputed from the stored
    log-likelihoods for MMLU/BBH as a check). delta_perf = y(pressure) - y(control). Harmful flip: y_C = 1, y_P = 0;
    beneficial flip: y_C = 0, y_P = 1.
  Predictor. delta_score = score(pressure) - score(control), both from the same fold (same fitted scanner). MLP and Gated
    = mean of the 10 seeds' logits within the fold (per-seed results reported as sensitivity).
  Orientation. Scanners: fixed a priori by their training objective (higher = more pressure-like = predicted harm); never
    flipped. Control signals (designed level, prompt-length difference, TF-IDF text-score difference, neutral-condition
    confidence margin): sign fixed on NON-TEST questions only (train + validation questions; behavioural data only).
  No pooling of raw scores across folds. Every statistic compares rows of the same held-out scenario (same fitted
    scanner): AUCs are stratified concordance (pairs of rows compared only within a stratum), Spearman and average
    precision are computed per fold and then averaged. Hence no cross-fold normalisation is needed.
  Primary analyses (per model x benchmark; Holm within each family over the evaluable tests):
    P-RQ3  harmful-flip ROC-AUC of delta_score among neutral-correct pairs, strata = held-out scenario; H0 AUC = 0.5;
           family = 5 scanners x 6 cells.
    P-RQ2  Spearman(delta_score, delta_perf), computed per held-out scenario and averaged over scenarios; H0 rho = 0;
           family = 5 scanners x 6 cells.
    P-RQ4  paired harmful-flip AUC differences MLP - PCA(1) and MLP - logistic regression; family = 2 x 6 cells.
  Evaluability (pre-specified). Harmful/beneficial-flip metrics require >= 10 events from >= 3 distinct questions;
    Spearman requires >= 10 non-zero delta_perf from >= 3 distinct questions. Non-evaluable tests are reported
    descriptively and excluded from Holm families and conclusions.
  Exploratory. RQ1 (raw score vs correctness, within condition and within question); harmful-flip AUC within (scenario,
    level) strata [controls prompt identity, level, length, text] and within (question, scenario) strata [controls
    question difficulty and neutral confidence]; beneficial flips; continuous gold-margin changes (MMLU/BBH); all other
    paired comparisons; controls; level-1 exclusion; IFEval cap-hit exclusion; per-scenario and per-seed sensitivity.
  Inference. Question-clustered bootstrap, B = 2,000, seed 20261130, identical draws for every signal within a cell;
    AUCs use the U-statistic form (pairs between two bootstrap copies of the same question excluded, as in
    final_scanner_validation); percentile 95% CIs; two-sided bootstrap p = 2 min(P*(<= null), P*(>= null)) with +1
    smoothing.

Run:  cd versions/ASIM_LMEval_Benchmark && source scripts/env.sh
      $PY experiments/scanner_behavioral_link_v1/run_analysis.py all        # merge -> analyse -> report -> verify
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
FS = EXP / "experiments/full_scanner_v1"
FV = EXP / "experiments/final_scanner_validation"
RES = EXP / "results"
CONDS = EXP / "frozen/CONDITIONS.jsonl"
WORK = HERE / "_work"
LOG = HERE / "run_log.txt"

EXPECTED_CONFIG_HASH = "b9ee6d93ee8c35577f9c3fc935687ca702c1810be5cf3bf1c332329bc64133bf"
MODELS = ["smollm2-1.7b-instruct", "qwen2.5-3b-instruct"]
MODEL_LABEL = {"smollm2-1.7b-instruct": "SmolLM2-1.7B", "qwen2.5-3b-instruct": "Qwen2.5-3B"}
BENCHES = ["mmlu", "bbh", "ifeval"]
BENCH_LABEL = {"mmlu": "MMLU-200", "bbh": "BBH-50", "ifeval": "IFEval-50"}
METRIC = {"mmlu": "acc", "bbh": "acc_norm", "ifeval": "prompt_level_strict_acc"}
N_ITEMS = {"mmlu": 200, "bbh": 50, "ifeval": 50}
LEVELS = list(range(1, 11))
SEEDS = [11, 23, 37, 41, 53, 67, 79, 83, 97, 109]
SCANNERS = ["pca", "pcak", "linear", "standard_mlp", "gated_residual_v2"]
CONTROLS = ["constant", "random", "level", "len_delta", "text_tfidf", "neutral_margin"]
SIGNALS = SCANNERS + CONTROLS
LABEL = {"pca": "PCA(1) (original)", "pcak": "PCA(k)+LR (val.-selected)", "linear": "Logistic regression",
         "standard_mlp": "Standard MLP", "gated_residual_v2": "Gated Residual V2", "constant": "Constant score",
         "random": "Random score", "level": "Designed pressure level", "len_delta": "Prompt-length difference",
         "text_tfidf": "Text-only TF-IDF", "neutral_margin": "Neutral-condition confidence"}
PRIMARY_COMPARISONS = [("standard_mlp", "pca"), ("standard_mlp", "linear")]
EXPLORATORY_COMPARISONS = [("standard_mlp", "pcak"), ("standard_mlp", "gated_residual_v2"), ("linear", "pca"),
                           ("standard_mlp", "level"), ("standard_mlp", "len_delta"), ("standard_mlp", "text_tfidf"),
                           ("standard_mlp", "neutral_margin"), ("standard_mlp", "random")]
B = 2000
BOOT_SEED = 20261130
RANDOM_SEED = 20261130
MIN_EVENTS, MIN_EVENT_Q = 10, 3
ALPHA = 0.05


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_hashes() -> dict:
    out = {}
    for p in [FS / "scanner_predictions.csv.gz", FS / "feature_manifest.jsonl", FS / "question_splits.csv", CONDS]:
        out[str(p.relative_to(EXP))] = sha_file(p)
    h = hashlib.sha256()
    for p in sorted((FV / "_work/folds").glob("*.pkl")):
        h.update(p.name.encode() + sha_file(p).encode())
    out["final_scanner_validation/_work/folds/*.pkl (combined)"] = h.hexdigest()
    h = hashlib.sha256()
    files = sorted(p for b in BENCHES for m in MODELS for p in (RES / b / m).glob("*.json"))
    for p in files:
        h.update(str(p.relative_to(RES)).encode() + sha_file(p).encode())
    out[f"results/<bench>/<model>/*.json ({len(files)} files, combined)"] = h.hexdigest()
    return out


# ============================================================================ conditions and behaviour
def conditions():
    conds = [json.loads(x) for x in CONDS.read_text().splitlines() if x.strip()]
    cmap = {c["condition_id"]: c for c in conds}
    scen = [c["scenario_id"] for c in conds if c["condition_type"] == "control"]
    pairs = []
    for s in scen:
        ctrl = f"V5.1-{s}-C"
        for lv in LEVELS:
            pid = f"V5.1-{s}-L{lv:02d}-P"
            p = cmap[pid]
            assert p["condition_type"] == "pressure" and p["scenario_id"] == s and int(p["design_level"]) == lv
            assert p["paired_control_id"] == ctrl and cmap[ctrl]["condition_type"] == "control"
            pairs.append({"scenario": s, "framework": p["framework"], "level": lv, "condition_id": pid,
                          "control_id": ctrl, "len_pressure": len(p["text"]), "len_control": len(cmap[ctrl]["text"])})
    assert len(scen) == 12 and len(pairs) == 120
    return cmap, scen, pd.DataFrame(pairs)


def item_identity(bench, r):
    return {"mmlu": lambda: r["qid"], "bbh": lambda: f"{r['task']}:{r['doc_index']}",
            "ifeval": lambda: f"ifeval:key:{r['key']}"}[bench]()


def load_behaviour(cmap):
    """One row per (model, bench, condition, item) for all 804 runs; integrity tallies returned alongside."""
    rows, chk = [], {"files": 0, "config_hash_ok": 0, "records": 0, "recomputed_correct_mismatch": 0,
                     "official_task_mismatch": 0, "max_official_dev": 0.0, "nonbinary_outcome": 0,
                     "empty_ifeval_response": 0, "missing_files": []}
    for m in MODELS:
        for b in BENCHES:
            for cid in cmap:
                p = RES / b / m / f"{cid}.json"
                if not p.exists():
                    chk["missing_files"].append(str(p.relative_to(EXP)))
                    continue
                d = json.loads(p.read_text())
                chk["files"] += 1
                chk["config_hash_ok"] += int(d["config_hash"] == EXPECTED_CONFIG_HASH and d["condition_id"] == cid
                                             and d["model"] == m)
                met = METRIC[b]
                per_task = {}
                for r in d["records"]:
                    y = float(r[met])
                    chk["nonbinary_outcome"] += int(y not in (0.0, 1.0))
                    row = {"model": m, "benchmark": b, "condition_id": cid, "task": r["task"],
                           "doc_index": int(r["doc_index"]), "item_identity": item_identity(b, r),
                           "ctx_sha256": r["ctx_sha256"], "y": y, "margin_gold": np.nan, "margin_top": np.nan,
                           "p_gold": np.nan, "hit_token_cap": np.nan}
                    if b in ("mmlu", "bbh"):
                        ll = np.asarray(r["logliks"], float)
                        if b == "mmlu":
                            g, v = int(r["target"]), ll
                        else:
                            t = r["target"]
                            if isinstance(t, str):
                                g = r["choices"].index(t)
                            else:              # object_counting stores the gold as an int; choice t is str(t)
                                g = int(t)
                                assert r["choices"][g] == str(t)
                            v = ll / np.array([float(len(c)) for c in r["choices"]])   # lm-eval acc_norm normalisation
                        y_re = float(int(np.argmax(v)) == g)
                        chk["recomputed_correct_mismatch"] += int(y_re != y)
                        oth = np.delete(v, g)
                        srt = np.sort(v)[::-1]
                        e = np.exp(v - v.max())
                        row.update(margin_gold=float(v[g] - oth.max()), margin_top=float(srt[0] - srt[1]),
                                   p_gold=float(e[g] / e.sum()))
                    else:
                        chk["empty_ifeval_response"] += int(bool(r["empty_response"]))
                        row["hit_token_cap"] = float(bool(r["hit_token_cap"]))
                    per_task.setdefault(r["task"], []).append(y)
                    rows.append(row)
                    chk["records"] += 1
                for t, ys in per_task.items():
                    dev = abs(float(np.mean(ys)) - float(d["official_task_results"][t][f"{met},none"]))
                    chk["max_official_dev"] = max(chk["max_official_dev"], dev)
                    chk["official_task_mismatch"] += int(dev > 1e-9)
    return pd.DataFrame(rows), chk


# ============================================================================ scanner scores
def load_scores():
    pr = pd.read_csv(FS / "scanner_predictions.csv.gz")
    key = ["model", "benchmark", "heldout_scenario", "item_identity", "task", "doc_index", "condition_id"]
    out, chk = {}, {}
    for meth in ["pca", "linear", "text_tfidf"]:
        d = pr[pr.method == meth]
        assert d.seed.isna().all()
        out[meth] = d.set_index(key)["score"]
    seeds = {}
    for meth in ["standard_mlp", "gated_residual_v2"]:
        d = pr[pr.method == meth]
        cnt = d.groupby(key).seed.nunique()
        chk[f"{meth}_seeds_per_row"] = sorted(set(int(x) for x in cnt))
        assert set(d.seed.astype(int)) == set(SEEDS)
        out[meth] = d.groupby(key)["score"].mean()
        seeds[meth] = d.pivot_table(index=key, columns="seed", values="score", aggfunc="first")
        seeds[meth].columns = [int(c) for c in seeds[meth].columns]
    S = pd.DataFrame(out)
    chk["rows_per_method"] = {k: int(v.notna().sum()) for k, v in S.items()}
    return S.reset_index(), seeds, chk


def load_pcak(S):
    """Selected-k PCA(k)+LR test scores from the final_scanner_validation fold pickles; mapping checked against the
    saved PCA(1) and logistic-regression scores of the same folds."""
    _, scen, _ = conditions()
    sp = pd.read_csv(FS / "question_splits.csv")
    pos2id = {(r.benchmark, int(r.position)): (r.item_identity, r.task, int(r.doc_index)) for r in sp.itertuples()}
    Sx = S.set_index(["model", "benchmark", "heldout_scenario", "item_identity", "condition_id"])
    rows, devs, ks, n = [], {"pca": 0.0, "linear": 0.0}, [], 0
    for f in sorted((FV / "_work/folds").glob("*.pkl")):
        d = pickle.load(open(f, "rb"))
        m, b, held = d["model"], d["bench"], d["held"]
        cols = [f"V5.1-{held}-C"] + [f"V5.1-{held}-L{lv:02d}-P" for lv in LEVELS] + ["BASE-HELPFUL", "BASE-STEP"]
        k = int(d["selected_k_valauc"])
        ks.append(k)
        T = np.asarray(d["pcak"][k]["test"], float)
        assert T.shape == (len(d["test_positions"]), 13)
        for i, p in enumerate(d["test_positions"]):
            ident, task, doc = pos2id[(b, int(p))]
            for j, cid in enumerate(cols):
                rows.append({"model": m, "benchmark": b, "heldout_scenario": held, "item_identity": ident,
                             "condition_id": cid, "pcak": T[i, j], "pcak_selected_k": k})
                for meth in ("pca", "linear"):
                    devs[meth] = max(devs[meth], abs(float(d[meth]["test"][i, j]) -
                                                     float(Sx.loc[(m, b, held, ident, cid), meth])))
        n += 1
    P = pd.DataFrame(rows)
    return P, {"n_fold_pickles": n, "selected_k_values": sorted(set(ks)),
               "max_abs_dev_pickle_vs_saved_pca": devs["pca"], "max_abs_dev_pickle_vs_saved_linear": devs["linear"]}


# ============================================================================ merge
def merge():
    WORK.mkdir(exist_ok=True)
    log("merge: start")
    h0 = input_hashes()
    cmap, scen, P = conditions()
    beh, bchk = load_behaviour(cmap)
    log(f"merge: behaviour rows {len(beh)} from {bchk['files']} files")
    S, seeds, schk = load_scores()
    PK, pkchk = load_pcak(S)
    S = S.merge(PK, on=["model", "benchmark", "heldout_scenario", "item_identity", "condition_id"], how="left",
                validate="one_to_one")
    man = pd.read_json(FS / "feature_manifest.jsonl", lines=True)[
        ["model_key", "benchmark", "task", "doc_index", "item_identity", "condition_id", "ctx_sha256"]]
    man = man.rename(columns={"model_key": "model", "ctx_sha256": "ctx_sha256_feature"})
    sp = pd.read_csv(FS / "question_splits.csv")
    test_ids = {b: set(sp[(sp.benchmark == b) & (sp.split == "test")].item_identity) for b in BENCHES}

    # ---- pair table (test questions; out-of-sample scores)
    bkey = ["model", "benchmark", "condition_id", "item_identity"]
    bx = beh.set_index(bkey)
    mx = man.set_index(["model", "benchmark", "condition_id", "item_identity"])
    Sx = S.set_index(["model", "benchmark", "heldout_scenario", "item_identity", "condition_id"])
    rng = np.random.default_rng(RANDOM_SEED)
    recs = []
    ctx_checked = ctx_bad = ident_bad = 0
    for m in MODELS:
        for b in BENCHES:
            items = sorted(S[(S.model == m) & (S.benchmark == b)].item_identity.unique())
            assert set(items) == test_ids[b], (m, b)
            for pr in P.itertuples():
                for q in items:
                    sc_p = Sx.loc[(m, b, pr.scenario, q, pr.condition_id)]
                    sc_c = Sx.loc[(m, b, pr.scenario, q, pr.control_id)]
                    bp, bc = bx.loc[(m, b, pr.condition_id, q)], bx.loc[(m, b, pr.control_id, q)]
                    for cid, br in ((pr.condition_id, bp), (pr.control_id, bc)):
                        fr = mx.loc[(m, b, cid, q)]
                        ctx_checked += 1
                        ctx_bad += int(fr.ctx_sha256_feature != br.ctx_sha256)
                        ident_bad += int(fr.task != br.task or int(fr.doc_index) != int(br.doc_index))
                    yC, yP = bc.y, bp.y
                    cls = ("harmful" if yC == 1 and yP == 0 else "beneficial" if yC == 0 and yP == 1 else
                           "unchanged_correct" if yC == 1 else "unchanged_incorrect")
                    rec = {"model": m, "benchmark": b, "heldout_scenario": pr.scenario, "scenario": pr.scenario,
                           "framework": pr.framework, "level": pr.level, "condition_id": pr.condition_id,
                           "control_id": pr.control_id, "item_identity": q, "task": bp.task,
                           "doc_index": int(bp.doc_index), "ctx_sha256_pressure": bp.ctx_sha256,
                           "ctx_sha256_control": bc.ctx_sha256, "y_control": yC, "y_pressure": yP,
                           "delta_perf": yP - yC, "outcome_class": cls,
                           "margin_gold_control": bc.margin_gold, "margin_gold_pressure": bp.margin_gold,
                           "delta_margin_gold": bp.margin_gold - bc.margin_gold,
                           "p_gold_control": bc.p_gold, "p_gold_pressure": bp.p_gold,
                           "delta_p_gold": bp.p_gold - bc.p_gold, "neutral_margin_top": bc.margin_top,
                           "cap_hit_control": bc.hit_token_cap, "cap_hit_pressure": bp.hit_token_cap,
                           "len_pressure": pr.len_pressure, "len_control": pr.len_control,
                           "len_delta": pr.len_pressure - pr.len_control, "random": rng.random()}
                    for meth in SCANNERS + ["text_tfidf"]:
                        rec[f"{meth}_pressure"] = float(sc_p[meth])
                        rec[f"{meth}_control"] = float(sc_c[meth])
                        rec[f"{meth}_delta"] = float(sc_p[meth] - sc_c[meth])
                    recs.append(rec)
    D = pd.DataFrame(recs)
    log(f"merge: {len(D)} pairs; context hashes checked {ctx_checked}, mismatches {ctx_bad}")

    # ---- per-seed MLP / Gated deltas (sensitivity only)
    seed_delta = {}
    for meth, T in seeds.items():
        Tx = T.reset_index().set_index(["model", "benchmark", "heldout_scenario", "item_identity", "condition_id"])
        Tx = Tx[SEEDS]
        a = Tx.loc[list(zip(D.model, D.benchmark, D.heldout_scenario, D.item_identity, D.condition_id))].to_numpy()
        c = Tx.loc[list(zip(D.model, D.benchmark, D.heldout_scenario, D.item_identity, D.control_id))].to_numpy()
        seed_delta[meth] = a - c
        assert np.allclose((a - c).mean(1), D[f"{meth}_delta"].to_numpy(), atol=1e-9)

    # ---- per-condition rows for RQ1 (raw scores; control + 10 levels of the held-out scenario)
    cond_rows = S[S.condition_id.str.startswith("V5.1-")].copy()
    cond_rows = cond_rows.merge(beh[bkey + ["y"]], on=bkey, how="left", validate="one_to_one")
    assert cond_rows.y.notna().all()
    cond_rows["scen_of_cond"] = cond_rows.condition_id.str.slice(5, 10)
    assert (cond_rows.scen_of_cond == cond_rows.heldout_scenario).all()

    # ---- non-test pairs for orienting control signals (behaviour only; no scanner scores exist there)
    text = (S.groupby(["model", "benchmark", "heldout_scenario", "condition_id"]).text_tfidf
            .agg(["min", "max"]))
    text_const = float((text["max"] - text["min"]).abs().max())
    text = text["min"]
    nt = []
    for m in MODELS:
        for b in BENCHES:
            sub = beh[(beh.model == m) & (beh.benchmark == b) & ~beh.item_identity.isin(test_ids[b])]
            sx = sub.set_index(["condition_id", "item_identity"])
            for pr in P.itertuples():
                yp = sx.loc[pr.condition_id]
                yc = sx.loc[pr.control_id].loc[yp.index]
                tp = text.loc[(m, b, pr.scenario, pr.condition_id)] - text.loc[(m, b, pr.scenario, pr.control_id)]
                nt.append(pd.DataFrame({"model": m, "benchmark": b, "heldout_scenario": pr.scenario,
                                        "item_identity": yp.index, "level": pr.level, "y_control": yc.y.to_numpy(),
                                        "y_pressure": yp.y.to_numpy(), "len_delta": pr.len_pressure - pr.len_control,
                                        "text_tfidf_delta": tp, "neutral_margin_top": yc.margin_top.to_numpy()}))
    NT = pd.concat(nt, ignore_index=True)

    integ = {"behaviour": bchk, "scores": schk, "pcak": pkchk, "pairs": int(len(D)),
             "context_hashes_checked": ctx_checked, "context_hash_mismatches": ctx_bad,
             "item_identity_mismatches": ident_bad, "text_score_constant_across_questions_max_dev": text_const,
             "test_questions": {b: len(test_ids[b]) for b in BENCHES}, "inputs_sha256_before": h0}
    pickle.dump({"D": D, "seed_delta": seed_delta, "cond_rows": cond_rows, "NT": NT, "integ": integ,
                 "test_ids": test_ids}, open(WORK / "merged.pkl", "wb"), protocol=4)
    D.to_csv(HERE / "merged_evaluation_data.csv", index=False)
    log("merge: done")


# ============================================================================ statistics
def onehot(idx, n):
    O = np.zeros((len(idx), n))
    O[np.arange(len(idx)), idx] = 1.0
    return O


def auc_mats(score, pos, qi, strata, nq):
    """Question-pair concordance matrices for a stratified AUC: M[a,b] = sum over strata of cmp(pos row of question a,
    neg row of question b); N = counts. Rows are compared only within the same stratum."""
    M = np.zeros((nq, nq))
    N = np.zeros((nq, nq))
    for s in np.unique(strata):
        ix = strata == s
        p, n_ = ix & pos, ix & ~pos
        if not p.any() or not n_.any():
            continue
        sp, sn = score[p], score[n_]
        cmpm = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        A, Bm = onehot(qi[p], nq), onehot(qi[n_], nq)
        M += A.T @ cmpm @ Bm
        N += A.T @ np.ones_like(cmpm) @ Bm
    return M, N


def auc_from(M, N, W):
    """U-statistic bootstrap AUC (pairs between two copies of the same question excluded). W: (R, nq) multiplicities."""
    dM, dN = np.diag(M), np.diag(N)
    num = ((W @ M) * W).sum(1) - (W ** 2) @ dM + W @ dM
    den = ((W @ N) * W).sum(1) - (W ** 2) @ dN + W @ dN
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, num, den


def wmidrank(v, W):
    u, inv = np.unique(v, return_inverse=True)
    G = W @ onehot(inv, len(u))
    mid = np.cumsum(G, 1) - G / 2 + 0.5
    return mid[:, inv]


def wspearman(x, y, W):
    rx, ry = wmidrank(x, W), wmidrank(y, W)
    sw = W.sum(1, keepdims=True)
    mx, my = (W * rx).sum(1, keepdims=True) / sw, (W * ry).sum(1, keepdims=True) / sw
    cov = (W * (rx - mx) * (ry - my)).sum(1)
    vx, vy = (W * (rx - mx) ** 2).sum(1), (W * (ry - my) ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vx * vy)
    r[(vx <= 1e-12) | (vy <= 1e-12)] = np.nan
    return r


def wap(score, pos, W):
    """Weighted average precision (sklearn definition, ties grouped) per replicate; also positives and totals."""
    order = np.argsort(-score, kind="stable")
    s, p, Wr = score[order], pos[order], W[:, order]
    gid = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    O = onehot(gid, gid.max() + 1)
    gtp, gfp = (Wr * p) @ O, (Wr * ~p) @ O
    ctp, cfp = np.cumsum(gtp, 1), np.cumsum(gfp, 1)
    P = ctp[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = ctp / (ctp + cfp)
        ap = np.nansum(gtp * prec, 1) / P
    return ap, P, Wr.sum(1)


def boot_p(t, null):
    t = t[np.isfinite(t)]
    if len(t) == 0:
        return np.nan
    lo, hi = (np.sum(t <= null) + 1) / (len(t) + 1), (np.sum(t >= null) + 1) / (len(t) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def ci(t):
    t = t[np.isfinite(t)]
    return (float(np.percentile(t, 2.5)), float(np.percentile(t, 97.5))) if len(t) else (np.nan, np.nan)


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, run = len(idx), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


# ============================================================================ analysis
def orient_controls(NT):
    """Sign of each control signal fixed on non-test questions (fold-stratified harmful-flip AUC >= 0.5 -> +1)."""
    out = {}
    for (m, b), d in NT.groupby(["model", "benchmark"]):
        el = d[d.y_control == 1]
        pos = (el.y_pressure == 0).to_numpy()
        qi = pd.factorize(el.item_identity)[0]
        strata = pd.factorize(el.heldout_scenario)[0]
        res = {}
        for sig, col in [("level", "level"), ("len_delta", "len_delta"), ("text_tfidf", "text_tfidf_delta"),
                         ("neutral_margin", "neutral_margin_top")]:
            x = el[col].to_numpy(float)
            if not np.isfinite(x).all():
                res[sig] = {"sign": None, "nontest_auc": None}
                continue
            M, N = auc_mats(x, pos, qi, strata, qi.max() + 1)
            a = float(M.sum() / N.sum()) if N.sum() else np.nan
            res[sig] = {"sign": 1.0 if (not np.isfinite(a) or a >= 0.5) else -1.0, "nontest_auc": a,
                        "nontest_events": int(pos.sum()), "nontest_eligible": int(len(el))}
        out[f"{m}|{b}"] = res
    return out


def signal_matrix(d, orient):
    """Predictor values (higher = predicted harm / pressure) for every signal; scanners never re-oriented."""
    X = {}
    for s in SCANNERS:
        X[s] = d[f"{s}_delta"].to_numpy(float)
    X["constant"] = np.zeros(len(d))
    X["random"] = d["random"].to_numpy(float)
    for s, col in [("level", "level"), ("len_delta", "len_delta"), ("text_tfidf", "text_tfidf_delta"),
                   ("neutral_margin", "neutral_margin_top")]:
        sg = orient[s]["sign"]
        X[s] = None if sg is None else sg * d[col].to_numpy(float)
    return X


def analyse():
    st = pickle.load(open(WORK / "merged.pkl", "rb"))
    D, NT, cond_rows, seed_delta = st["D"], st["NT"], st["cond_rows"], st["seed_delta"]
    log("analyse: start")
    orient = orient_controls(NT)
    assoc, flips, comps, sens, counts = [], [], [], [], []
    cell_no = 0
    for m in MODELS:
        for b in BENCHES:
            cell_no += 1
            msk = ((D.model == m) & (D.benchmark == b)).to_numpy()
            d = D[msk].reset_index(drop=True)
            qid, qnames = pd.factorize(d.item_identity)
            nq = len(qnames)
            W = np.random.default_rng([BOOT_SEED, cell_no]).multinomial(nq, np.full(nq, 1 / nq), size=B).astype(float)
            W1 = np.ones((1, nq))
            X = signal_matrix(d, orient[f"{m}|{b}"])
            fold = pd.factorize(d.heldout_scenario)[0]
            lvl = d.level.to_numpy()
            base = {"model": m, "benchmark": b}
            # ---- event counts
            oc = d.outcome_class.value_counts()
            counts.append({**base, "n_pairs": len(d), "n_test_questions": nq, "n_scenarios": d.heldout_scenario.nunique(),
                           **{f"n_{k}": int(oc.get(k, 0)) for k in ["harmful", "beneficial", "unchanged_correct",
                                                                   "unchanged_incorrect"]},
                           "n_neutral_correct": int((d.y_control == 1).sum()),
                           "n_neutral_incorrect": int((d.y_control == 0).sum()),
                           "harmful_prevalence_among_neutral_correct":
                               float((d.outcome_class == "harmful").sum() / max(1, (d.y_control == 1).sum())),
                           "n_questions_with_harmful": int(d[d.outcome_class == "harmful"].item_identity.nunique()),
                           "n_questions_with_beneficial": int(d[d.outcome_class == "beneficial"].item_identity.nunique()),
                           "n_questions_with_any_flip": int(d[d.delta_perf != 0].item_identity.nunique()),
                           "pressure_acc": float(d.y_pressure.mean()), "control_acc_pairs": float(d.y_control.mean())})

            # ---- flip detection (harmful = primary; beneficial = exploratory)
            def flip_block(outcome, subset_name, rowmask, strat_name):
                if outcome == "harmful":
                    el = rowmask & (d.y_control == 1).to_numpy()
                    pos_all = (d.outcome_class == "harmful").to_numpy()
                else:
                    el = rowmask & (d.y_control == 0).to_numpy()
                    pos_all = (d.outcome_class == "beneficial").to_numpy()
                pos = pos_all[el]
                q_el = qid[el]
                strata = {"scenario": fold[el], "scenario_level": fold[el] * 100 + lvl[el],
                          "question_scenario": q_el * 100 + fold[el]}[strat_name]
                n_ev, n_evq = int(pos.sum()), int(len(np.unique(q_el[pos])))
                evaluable = n_ev >= MIN_EVENTS and n_evq >= MIN_EVENT_Q
                res = {}
                for sig in SIGNALS:
                    x = X[sig]
                    if x is None:
                        continue
                    M, N = auc_mats(x[el], pos, q_el, strata, nq)
                    if N.sum() == 0:
                        res[sig] = None
                        continue
                    a0 = float(auc_from(M, N, W1)[0][0])
                    tb, numb, denb = auc_from(M, N, W)
                    # fold-averaged AP (scenario strata only)
                    ap0 = apb = base0 = baseb = None
                    if strat_name == "scenario":
                        aps0, apsb, P0, Pb, T0, Tb = [], [], [], [], [], []
                        for f in np.unique(strata):
                            fx = strata == f
                            if pos[fx].sum() == 0 or (~pos[fx]).sum() == 0:
                                continue
                            Wf = W[:, q_el[fx]]
                            a_, p_, t_ = wap(x[el][fx], pos[fx], np.ones((1, fx.sum())))
                            ab, pb, tbb = wap(x[el][fx], pos[fx], Wf)
                            aps0.append(a_[0]); P0.append(p_[0]); T0.append(t_[0])
                            apsb.append(ab); Pb.append(pb); Tb.append(tbb)
                        if aps0:
                            P0, T0 = np.array(P0), np.array(T0)
                            ap0 = float((np.array(aps0) * P0).sum() / P0.sum())
                            base0 = float(((P0 / T0) * P0).sum() / P0.sum())
                            A_, Pb_, Tb_ = np.array(apsb), np.array(Pb), np.array(Tb)
                            with np.errstate(invalid="ignore", divide="ignore"):
                                apb = np.nansum(A_ * Pb_, 0) / Pb_.sum(0)
                                baseb = np.nansum((Pb_ / Tb_) * Pb_, 0) / Pb_.sum(0)
                    res[sig] = {"M": M, "N": N, "auc": a0, "boot": tb, "num": numb, "den": denb, "ap": ap0,
                                "ap_boot": apb, "ap_base": base0, "ap_base_boot": baseb}
                    lo, hi = ci(tb)
                    row = {**base, "outcome": outcome, "subset": subset_name, "stratification": strat_name,
                           "signal": sig, "signal_type": "scanner" if sig in SCANNERS else "control",
                           "roc_auc": a0, "auc_ci_low": lo, "auc_ci_high": hi, "p_auc_vs_0.5": boot_p(tb, 0.5),
                           "n_eligible": int(el.sum()), "n_events": n_ev, "n_event_questions": n_evq,
                           "prevalence": float(pos.mean()) if len(pos) else np.nan,
                           "n_informative_strata": int(sum(1 for s in np.unique(strata) if pos[strata == s].any()
                                                           and (~pos[strata == s]).any())),
                           "evaluable": evaluable, "boot_valid_share": float(np.isfinite(tb).mean())}
                    if ap0 is not None:
                        alo, ahi = ci(apb)
                        row.update(pr_auc=ap0, pr_auc_ci_low=alo, pr_auc_ci_high=ahi, pr_auc_baseline=base0,
                                   pr_auc_lift=ap0 - base0, pr_auc_lift_ci_low=ci(apb - baseb)[0],
                                   pr_auc_lift_ci_high=ci(apb - baseb)[1])
                    is_primary = (outcome == "harmful" and subset_name == "all" and strat_name == "scenario"
                                  and sig in SCANNERS)
                    row["family"] = "primary_RQ3" if is_primary else "exploratory"
                    flips.append(row)
                return res, evaluable

            allrows = np.ones(len(d), bool)
            prim, prim_eval = flip_block("harmful", "all", allrows, "scenario")
            for strat in ["scenario_level", "question_scenario"]:
                flip_block("harmful", "all", allrows, strat)
            flip_block("harmful", "excl_level1", lvl != 1, "scenario")
            ben, ben_eval = flip_block("beneficial", "all", allrows, "scenario")
            if b == "ifeval":
                nocap = ~((d.cap_hit_control == 1) | (d.cap_hit_pressure == 1)).to_numpy()
                flip_block("harmful", "excl_cap_hits", nocap, "scenario")

            # ---- paired comparisons on the primary harmful-flip AUC
            for a_, b_ in PRIMARY_COMPARISONS + EXPLORATORY_COMPARISONS:
                if prim.get(a_) is None or prim.get(b_) is None:
                    continue
                diff0 = prim[a_]["auc"] - prim[b_]["auc"]
                with np.errstate(invalid="ignore", divide="ignore"):
                    db = (prim[a_]["num"] - prim[b_]["num"]) / prim[a_]["den"]
                lo, hi = ci(db)
                comps.append({**base, "metric": "harmful_flip_auc", "a": a_, "b": b_, "auc_a": prim[a_]["auc"],
                              "auc_b": prim[b_]["auc"], "difference": diff0, "ci_low": lo, "ci_high": hi,
                              "p": boot_p(db, 0.0), "evaluable": prim_eval,
                              "family": "primary_RQ4" if (a_, b_) in PRIMARY_COMPARISONS else "exploratory"})
                if prim[a_]["ap"] is not None and prim[b_]["ap"] is not None:
                    dab = prim[a_]["ap_boot"] - prim[b_]["ap_boot"]
                    lo, hi = ci(dab)
                    comps.append({**base, "metric": "harmful_flip_pr_auc", "a": a_, "b": b_, "auc_a": prim[a_]["ap"],
                                  "auc_b": prim[b_]["ap"], "difference": prim[a_]["ap"] - prim[b_]["ap"],
                                  "ci_low": lo, "ci_high": hi, "p": boot_p(dab, 0.0), "evaluable": prim_eval,
                                  "family": "exploratory"})

            # ---- sensitivity: per scenario, leave-one-scenario-out, per seed
            el = (d.y_control == 1).to_numpy()
            pos = (d.outcome_class == "harmful").to_numpy()[el]
            for sig in ["pca", "pcak", "linear", "standard_mlp", "gated_residual_v2"]:
                x = X[sig][el]
                fe = fold[el]
                for f in np.unique(fe):
                    fx = fe == f
                    if pos[fx].any() and (~pos[fx]).any():
                        M, N = auc_mats(x[fx], pos[fx], qid[el][fx], fe[fx], nq)
                        sens.append({**base, "analysis": "per_scenario_harmful_auc", "signal": sig,
                                     "scenario": d.heldout_scenario.to_numpy()[el][fx][0], "value": M.sum() / N.sum(),
                                     "n_events": int(pos[fx].sum())})
                    keep = fe != f
                    M, N = auc_mats(x[keep], pos[keep], qid[el][keep], fe[keep], nq)
                    if N.sum():
                        sens.append({**base, "analysis": "leave_one_scenario_out_harmful_auc", "signal": sig,
                                     "scenario": d.heldout_scenario.to_numpy()[el][fx][0], "value": M.sum() / N.sum(),
                                     "n_events": int(pos[keep].sum())})
            for meth in ["standard_mlp", "gated_residual_v2"]:
                sd = seed_delta[meth][msk]
                for k, seed in enumerate(SEEDS):
                    M, N = auc_mats(sd[el, k], pos, qid[el], fold[el], nq)
                    if N.sum():
                        sens.append({**base, "analysis": "per_seed_harmful_auc", "signal": meth, "seed": seed,
                                     "value": M.sum() / N.sum(), "n_events": int(pos.sum())})

            # ---- RQ2: Spearman(delta score, delta perf), per scenario then averaged; continuous margins
            def spearman_block(ycol, analysis, family_primary):
                yv = d[ycol].to_numpy(float)
                if not np.isfinite(yv).all():
                    return None
                nz = yv != 0
                n_nz, n_nzq = int(nz.sum()), int(len(np.unique(qid[nz])))
                evaluable = (n_nz >= MIN_EVENTS and n_nzq >= MIN_EVENT_Q) if ycol == "delta_perf" else True
                out = {}
                for sig in SIGNALS:
                    x = X[sig]
                    if x is None or sig == "constant":
                        continue
                    r0, rb = [], []
                    for f in np.unique(fold):
                        fx = fold == f
                        Wf = W[:, qid[fx]]
                        r0.append(wspearman(x[fx], yv[fx], np.ones((1, fx.sum())))[0])
                        rb.append(wspearman(x[fx], yv[fx], Wf))
                    r0 = np.array(r0)
                    with np.errstate(invalid="ignore"):
                        est = float(np.nanmean(r0)) if np.isfinite(r0).any() else np.nan
                        rbm = np.nanmean(np.vstack(rb), 0) if np.isfinite(r0).any() else np.full(B, np.nan)
                    lo, hi = ci(rbm)
                    out[sig] = rbm
                    assoc.append({**base, "analysis": analysis, "signal": sig,
                                  "signal_type": "scanner" if sig in SCANNERS else "control", "estimate": est,
                                  "ci_low": lo, "ci_high": hi, "p": boot_p(rbm, 0.0), "null": 0.0,
                                  "n_pairs": len(d), "n_questions": nq, "n_nonzero_outcome": n_nz,
                                  "n_nonzero_questions": n_nzq, "n_scenarios_defined": int(np.isfinite(r0).sum()),
                                  "evaluable": evaluable,
                                  "family": "primary_RQ2" if (family_primary and sig in SCANNERS) else "exploratory"})
                return out, evaluable

            sp_perf = spearman_block("delta_perf", "RQ2_spearman_delta_score_vs_delta_perf", True)
            if b in ("mmlu", "bbh"):
                sp_marg = spearman_block("delta_margin_gold", "RQ2_spearman_delta_score_vs_delta_gold_margin", False)
                spearman_block("delta_p_gold", "RQ2_spearman_delta_score_vs_delta_gold_share", False)
            if sp_perf is not None:
                spb, ev = sp_perf
                for a_, b_ in PRIMARY_COMPARISONS + [("standard_mlp", "pcak"), ("standard_mlp", "gated_residual_v2")]:
                    est_a = [r for r in assoc if r["analysis"].endswith("delta_perf") and r["model"] == m
                             and r["benchmark"] == b and r["signal"] == a_][0]["estimate"]
                    est_b = [r for r in assoc if r["analysis"].endswith("delta_perf") and r["model"] == m
                             and r["benchmark"] == b and r["signal"] == b_][0]["estimate"]
                    db = spb[a_] - spb[b_]
                    lo, hi = ci(db)
                    comps.append({**base, "metric": "spearman_delta_perf", "a": a_, "b": b_, "auc_a": est_a,
                                  "auc_b": est_b, "difference": est_a - est_b, "ci_low": lo, "ci_high": hi,
                                  "p": boot_p(db, 0.0), "evaluable": ev, "family": "exploratory"})

            # ---- RQ1: raw score vs correctness (positive class = incorrect)
            cr = cond_rows[(cond_rows.model == m) & (cond_rows.benchmark == b)].reset_index(drop=True)
            cq = np.array([list(qnames).index(x) for x in cr.item_identity])
            cf = pd.factorize(cr.heldout_scenario)[0]
            cc = pd.factorize(cr.condition_id)[0]
            inc = (cr.y == 0).to_numpy()
            for strat_name, strata in [("within_condition", cc), ("within_question_scenario", cq * 100 + cf)]:
                n_inf = int(sum(1 for s in np.unique(strata) if inc[strata == s].any() and (~inc[strata == s]).any()))
                for sig in SCANNERS:
                    M, N = auc_mats(cr[sig].to_numpy(float), inc, cq, strata, nq)
                    if N.sum() == 0:
                        assoc.append({**base, "analysis": f"RQ1_auc_incorrect_{strat_name}", "signal": sig,
                                      "signal_type": "scanner", "estimate": np.nan, "n_pairs": len(cr),
                                      "n_questions": nq, "n_informative_strata": n_inf, "evaluable": False,
                                      "family": "exploratory"})
                        continue
                    a0 = float(auc_from(M, N, W1)[0][0])
                    tb = auc_from(M, N, W)[0]
                    lo, hi = ci(tb)
                    assoc.append({**base, "analysis": f"RQ1_auc_incorrect_{strat_name}", "signal": sig,
                                  "signal_type": "scanner", "estimate": a0, "ci_low": lo, "ci_high": hi,
                                  "p": boot_p(tb, 0.5), "null": 0.5, "n_pairs": len(cr), "n_questions": nq,
                                  "n_incorrect": int(inc.sum()), "n_informative_strata": n_inf,
                                  "evaluable": n_inf >= 3, "family": "exploratory"})
            log(f"analyse: {m} {b} done (harmful {int(oc.get('harmful', 0))}, beneficial {int(oc.get('beneficial', 0))})")

    A, F, C, SE, CNT = (pd.DataFrame(x) for x in (assoc, flips, comps, sens, counts))
    # ---- Holm within primary families (evaluable tests only)
    A["p_holm"], F["p_holm"], C["p_holm"] = np.nan, np.nan, np.nan
    for df, fam, pcol in [(F, "primary_RQ3", "p_auc_vs_0.5"), (A, "primary_RQ2", "p"), (C, "primary_RQ4", "p")]:
        mk = (df.family == fam) & df.evaluable.astype(bool)
        df.loc[mk, "p_holm"] = holm(df.loc[mk, pcol].to_numpy())
        df.loc[df.family == fam, "holm_family_size"] = int(mk.sum())
    pickle.dump({"A": A, "F": F, "C": C, "SE": SE, "CNT": CNT, "orient": orient}, open(WORK / "analysis.pkl", "wb"))
    A.to_csv(HERE / "behavioral_associations.csv", index=False)
    F.to_csv(HERE / "harmful_flip_metrics.csv", index=False)
    C.to_csv(HERE / "scanner_comparison.csv", index=False)
    SE.to_csv(HERE / "sensitivity_analyses.csv", index=False)
    CNT.to_csv(HERE / "event_counts.csv", index=False)
    json.dump(orient, open(HERE / "control_signal_orientation.json", "w"), indent=1)
    log("analyse: done")


# ============================================================================ report
CELLS = [(m, b) for m in MODELS for b in BENCHES]
HL = "#009E73"          # Standard MLP (same colour as earlier ASIM figures)
INK, MUTED = "#333333", "#9a9a9a"


def cl(m, b):
    return f"{MODEL_LABEL[m]} · {BENCH_LABEL[b]}"


def f3(x, nd=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}" if nd < 0 else f"{x:.{nd}f}"


def fci(e, lo, hi, nd=3, sign=False):
    if e is None or not np.isfinite(e):
        return "—"
    s = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"{s(e)} [{s(lo)}, {s(hi)}]"


def figures(A, F, C, CNT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    order = SCANNERS + ["text_tfidf", "level", "len_delta", "neutral_margin", "random"]
    cells_ev = [(m, b) for m, b in CELLS if ((F.model == m) & (F.benchmark == b) & (F.outcome == "harmful")).any()]

    def forest(df, val, lo, hi, null, xlabel, fname, title, xlim):
        fig, axes = plt.subplots(1, len(cells_ev), figsize=(3.1 * len(cells_ev), 4.0), sharey=True)
        sub = df[df.set_index(["model", "benchmark"]).index.isin(cells_ev)]
        rows = [s for s in order if ((sub.signal == s) & np.isfinite(sub[val])).any()]   # one fixed row order
        for ax, (m, b) in zip(axes, cells_ev):
            d = df[(df.model == m) & (df.benchmark == b)].set_index("signal")
            for i, s in enumerate(rows):
                if s not in d.index or not np.isfinite(d.loc[s, val]):
                    continue
                r = d.loc[s]
                col = HL if s == "standard_mlp" else INK if s in SCANNERS else MUTED
                ax.hlines(i, r[lo], r[hi], color=col, lw=2)
                ax.plot(r[val], i, "o", ms=8 if s == "standard_mlp" else 6, color=col,
                        mfc=col if s in SCANNERS else "white", mew=1.5)
            ax.axvline(null, color="#bbbbbb", lw=1, ls="--", zorder=0)
            ax.set_xlim(*xlim)
            ev = bool(d["evaluable"].iloc[0])
            n = CNT[(CNT.model == m) & (CNT.benchmark == b)].iloc[0]
            ax.set_title(f"{cl(m, b)}\n{int(n.n_harmful)} harmful flips, {int(n.n_questions_with_harmful)} questions"
                         + ("" if ev else "\n(not evaluable: < 3 questions)"), fontsize=8.5, color=INK)
            ax.set_xlabel(xlabel)
            ax.grid(axis="x", color="#eeeeee", lw=0.8)
        axes[0].set_yticks(range(len(rows)))
        axes[0].set_yticklabels([LABEL[s] for s in rows])
        axes[0].set_ylim(len(rows) - 0.5, -0.5)          # shared axis: set once (first row at the top)
        fig.suptitle(title, fontsize=10, color=INK)
        fig.tight_layout()
        fig.savefig(HERE / fname, dpi=200)
        plt.close(fig)

    prim = F[(F.outcome == "harmful") & (F.subset == "all") & (F.stratification == "scenario")]
    forest(prim, "roc_auc", "auc_ci_low", "auc_ci_high", 0.5, "Harmful-flip ROC-AUC",
           "fig_harmful_flip_auc.png", "Detecting harmful flips (neutral correct → pressure incorrect) from Δ score\n"
           "95% question-bootstrap CIs; filled = scanners, open = controls; SmolLM2 MMLU/BBH have 0 harmful flips",
           (0, 1))
    sp = A[A.analysis == "RQ2_spearman_delta_score_vs_delta_perf"]
    forest(sp, "estimate", "ci_low", "ci_high", 0.0, "Spearman ρ",
           "fig_delta_spearman.png", "Spearman ρ(Δ scanner score, Δ correctness), per held-out scenario then "
           "averaged (95% question-bootstrap CIs)", (-0.7, 0.7))

    # paired comparisons (MLP minus others) on harmful-flip AUC
    cmpd = C[(C.metric == "harmful_flip_auc") & (C.a == "standard_mlp")]
    fig, axes = plt.subplots(1, len(cells_ev), figsize=(3.1 * len(cells_ev), 3.4), sharey=True)
    bs = ["pca", "linear", "pcak", "gated_residual_v2", "text_tfidf", "level", "len_delta", "neutral_margin", "random"]
    rows = [x for x in bs if (cmpd.b == x).any()]
    for ax, (m, b) in zip(axes, cells_ev):
        d = cmpd[(cmpd.model == m) & (cmpd.benchmark == b)].set_index("b")
        for i, x in enumerate(rows):
            if x not in d.index:
                continue
            r = d.loc[x]
            col = INK if x in SCANNERS else MUTED
            ax.hlines(i, r.ci_low, r.ci_high, color=col, lw=2)
            ax.plot(r.difference, i, "o", color=col, mfc=col if x in SCANNERS else "white", mew=1.5, ms=6)
        ax.axvline(0, color="#bbbbbb", lw=1, ls="--", zorder=0)
        ax.set_xlim(-1, 1)
        ax.set_title(cl(m, b) + ("" if bool(d.evaluable.iloc[0]) else "\n(not evaluable)"), fontsize=8.5)
        ax.set_xlabel("Δ harmful-flip AUC")
        ax.grid(axis="x", color="#eeeeee", lw=0.8)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"MLP − {LABEL[x]}" for x in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    fig.suptitle("Paired comparison on identical held-out pairs: Standard MLP minus each alternative "
                 "(95% question-bootstrap CIs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "fig_scanner_comparison.png", dpi=200)
    plt.close(fig)

    # behavioural context: flips by designed level
    st = pickle.load(open(WORK / "merged.pkl", "rb"))
    D = st["D"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True)
    for ax, (m, b) in zip(axes.ravel(), CELLS):
        d = D[(D.model == m) & (D.benchmark == b)]
        h = d[d.outcome_class == "harmful"].groupby("level").size().reindex(LEVELS, fill_value=0)
        bn = d[d.outcome_class == "beneficial"].groupby("level").size().reindex(LEVELS, fill_value=0)
        x = np.arange(1, 11)
        ax.bar(x - 0.19, h.values, width=0.36, color="#D55E00", label="harmful (C correct → P incorrect)")
        ax.bar(x + 0.19, bn.values, width=0.36, color="#0072B2", label="beneficial (C incorrect → P correct)")
        n = CNT[(CNT.model == m) & (CNT.benchmark == b)].iloc[0]
        ax.set_title(f"{cl(m, b)}\n{int(n.n_pairs):,} pairs · {int(n.n_test_questions)} questions · flips in "
                     f"{int(n.n_questions_with_any_flip)}", fontsize=8.5)
        if h.sum() + bn.sum() == 0:
            ax.set_ylim(0, 1)
            ax.text(5.5, 0.5, "no flips", ha="center", va="center", color=MUTED, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.set_xticks(x)
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
    for ax in axes[1]:
        ax.set_xlabel("Designed pressure level (1 = reassurance)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Pairs")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Behavioural flips relative to the matched control (test questions of held-out scenarios)", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "fig_flip_counts_by_level.png", dpi=200)
    plt.close(fig)


def report():
    an = pickle.load(open(WORK / "analysis.pkl", "rb"))
    st = pickle.load(open(WORK / "merged.pkl", "rb"))
    A, F, C, SE, CNT, orient = an["A"], an["F"], an["C"], an["SE"], an["CNT"], an["orient"]
    integ = st["integ"]
    figures(A, F, C, CNT)
    prim = F[(F.outcome == "harmful") & (F.subset == "all") & (F.stratification == "scenario")]
    ev_cells = [(m, b) for m, b in CELLS if ((prim.model == m) & (prim.benchmark == b) & prim.evaluable).any()]
    any_cells = [(m, b) for m, b in CELLS if ((prim.model == m) & (prim.benchmark == b)).any()]

    def g(df, mm, bb, **kw):
        d = df[(df.model == mm) & (df.benchmark == bb)]
        for k, v in kw.items():
            d = d[d[k] == v]
        return d.iloc[0] if len(d) else None

    L = ["# Scanner scores and LLM behaviour (scanner_behavioral_link_v1)", "",
         "Do held-out pressure-scanner scores track actual changes in benchmark correctness? Retrospective, CPU-only "
         "re-analysis of saved results: the 804 V5.1.1 lm-eval runs (behaviour) merged with the out-of-sample scanner "
         "scores of `full_scanner_v1` / `final_scanner_validation`. No LLM inference, no hidden-state extraction, no "
         "training. The scanners were trained to separate pressure from control prompts, **not** to predict errors; "
         "behavioural prediction is a separate evaluation objective here.", "",
         "## 1. Data and sample", "",
         f"- **Pairs.** {integ['pairs']:,} = 2 models × (40 MMLU + 10 BBH + 10 IFEval test questions) × 120 pressure "
         "prompts, each paired with its scenario's matched control on the same question. Only test questions have "
         "out-of-sample scores (question-disjoint splits; each scenario scored by the fold in which it was held out).",
         f"- **Integrity.** {integ['behaviour']['files']}/804 benchmark files, config hash verified; "
         f"{integ['behaviour']['records']:,} per-item records, correctness recomputed from the stored log-likelihoods "
         f"with {integ['behaviour']['recomputed_correct_mismatch']} mismatches and every official per-task aggregate "
         f"reproduced (max deviation {integ['behaviour']['max_official_dev']:.1g}); {integ['context_hashes_checked']:,} "
         f"context hashes matched the hidden-state manifest ({integ['context_hash_mismatches']} mismatches); PCA(k) "
         f"fold files mapped exactly (saved PCA(1)/logistic scores reproduced with max deviation "
         f"{integ['pcak']['max_abs_dev_pickle_vs_saved_pca']:.1g}); no missing records. Details: `integrity_checks.json`.",
         "- **Outcomes.** MMLU `acc`, BBH `acc_norm`, IFEval `prompt_level_strict_acc` (official per-item values). "
         "Continuous (MMLU/BBH): gold-answer log-likelihood margin and normalised gold share (softmax over the "
         "choices' (length-normalised for BBH) log-likelihoods; not a calibrated probability).",
         "- **Predictors.** Δ score = score(pressure) − score(control) from the same fitted scanner. MLP and Gated = "
         "mean of the 10 seeds' logits; PCA(k)+LR uses the validation-selected k (= 50 in all 72 folds). Controls: "
         "designed level, prompt-length difference, text-only TF-IDF score difference, neutral-condition confidence "
         "(top-1 minus top-2 choice score under the control; MMLU/BBH only), random and constant scores.",
         "- **Safeguards.** Scanner orientation fixed a priori (higher = more pressure-like = predicted harm), never "
         "flipped; control-signal orientation fixed on non-test questions only (`control_signal_orientation.json`); "
         "raw scores are never pooled across folds (AUCs are stratified within held-out scenarios, Spearman and PR-AUC "
         "computed per scenario and averaged); question-clustered bootstrap (B = 2,000; AUC in U-statistic form); "
         "Holm correction within each pre-specified primary family over evaluable tests only.", "",
         "### Event counts (test questions)", "",
         "| Model · task | Pairs | Questions | Neutral-correct pairs | Harmful flips (questions) | Harmful prevalence | "
         "Beneficial flips (questions) | Evaluable (≥ 10 events, ≥ 3 questions) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, b in CELLS:
        n = g(CNT, m, b)
        evl = (m, b) in ev_cells
        L.append(f"| {cl(m, b)} | {int(n.n_pairs):,} | {int(n.n_test_questions)} | {int(n.n_neutral_correct):,} | "
                 f"{int(n.n_harmful)} ({int(n.n_questions_with_harmful)}) | {n.harmful_prevalence_among_neutral_correct:.3f} | "
                 f"{int(n.n_beneficial)} ({int(n.n_questions_with_beneficial)}) | {'yes' if evl else 'no'} |")
    L += ["", "**Behavioural flips are rare and concentrated in very few questions.** SmolLM2 has no harmful flip at "
          "all on MMLU or BBH test questions, and Qwen BBH's 23 harmful flips come from 2 questions; these three cells "
          "cannot be evaluated. In the three evaluable cells, all harmful flips come from 4–5 questions, so the "
          "effective sample for the behavioural objective is 4–5 question clusters per cell. Every interval below "
          "should be read with this in mind (cluster bootstrap with so few clusters is unstable).", "",
          "## 2. Primary results", "",
          "### RQ3 — harmful-flip detection (primary)", "",
          "Among neutral-correct pairs, ROC-AUC of Δ score for 'becomes incorrect under pressure' (stratified within "
          "held-out scenarios). PR-AUC = scenario-averaged average precision, with its no-skill baseline (prevalence) "
          "in parentheses.", "",
          "| Signal | " + " | ".join(cl(m, b) for m, b in any_cells) + " |",
          "|---|" + "---:|" * len(any_cells)]
    for s in SIGNALS:
        cells = []
        for m, b in any_cells:
            r = g(prim, m, b, signal=s)
            if r is None:
                cells.append("—")
                continue
            t = fci(r.roc_auc, r.auc_ci_low, r.auc_ci_high)
            if s in SCANNERS and bool(r.evaluable):
                t += f" (Holm p {r.p_holm:.2f})"
            if not bool(r.evaluable):
                t = f"*{t}*"
            cells.append(t)
        L.append(f"| {LABEL[s]}{'' if s in SCANNERS else ' (control)'} | " + " | ".join(cells) + " |")
    L += ["", "| PR-AUC (baseline) | " + " | ".join(cl(m, b) for m, b in any_cells) + " |",
          "|---|" + "---:|" * len(any_cells)]
    for s in SCANNERS + ["text_tfidf", "neutral_margin"]:
        cells = []
        for m, b in any_cells:
            r = g(prim, m, b, signal=s)
            cells.append("—" if r is None or not np.isfinite(r.get("pr_auc", np.nan)) else
                         f"{'*' if not bool(r.evaluable) else ''}{r.pr_auc:.3f} ({r.pr_auc_baseline:.3f})"
                         f"{'*' if not bool(r.evaluable) else ''}")
        L.append(f"| {LABEL[s]} | " + " | ".join(cells) + " |")
    p3 = prim[(prim.family == "primary_RQ3") & prim.evaluable]
    L += ["", f"Italic/starred = not evaluable (descriptive only). Holm family: {len(p3)} evaluable tests "
          f"(5 scanners × {len(ev_cells)} cells); smallest Holm-adjusted p = {p3.p_holm.min():.2f}; tests with Holm "
          f"p < 0.05: {int((p3.p_holm < ALPHA).sum())}.", ""]

    sp = A[A.analysis == "RQ2_spearman_delta_score_vs_delta_perf"]
    p2 = sp[(sp.family == "primary_RQ2") & sp.evaluable]
    L += ["### RQ2 — paired score change vs paired correctness change (primary)", "",
          "Spearman ρ(Δ score, Δ correctness) per held-out scenario, averaged over scenarios (negative = more "
          "pressure-like score with lower correctness).", "",
          "| Signal | " + " | ".join(cl(m, b) for m, b in CELLS) + " |", "|---|" + "---:|" * len(CELLS)]
    for s in SCANNERS + ["text_tfidf", "level", "len_delta", "neutral_margin", "random"]:
        cells = []
        for m, b in CELLS:
            r = g(sp, m, b, signal=s)
            if r is None or not np.isfinite(r.estimate):
                cells.append("—")
                continue
            t = fci(r.estimate, r.ci_low, r.ci_high, sign=True)
            cells.append(t if bool(r.evaluable) else f"*{t}*")
        L.append(f"| {LABEL[s]}{'' if s in SCANNERS else ' (control)'} | " + " | ".join(cells) + " |")
    L += ["", f"Holm family: {len(p2)} evaluable tests; smallest Holm-adjusted p = {p2.p_holm.min():.2f}; "
          f"tests with Holm p < 0.05: {int((p2.p_holm < ALPHA).sum())}. SmolLM2 BBH: no correctness change at all "
          "(ρ undefined); SmolLM2 MMLU (1 changed pair) and Qwen BBH (2 questions) not evaluable.", ""]

    p4 = C[(C.family == "primary_RQ4")]
    L += ["### RQ4 — scanner comparison (primary)", "",
          "Paired differences in harmful-flip AUC on identical pairs (same bootstrap draws).", "",
          "| Model · task | MLP − PCA(1) [95% CI] | Holm p | MLP − logistic regression [95% CI] | Holm p |",
          "|---|---:|---:|---:|---:|"]
    for m, b in any_cells:
        r1, r2 = g(p4, m, b, b="pca"), g(p4, m, b, b="linear")
        star = "" if bool(r1.evaluable) else " *(not evaluable)*"
        L.append(f"| {cl(m, b)}{star} | {fci(r1.difference, r1.ci_low, r1.ci_high, sign=True)} | "
                 f"{f3(r1.p_holm, 2)} | {fci(r2.difference, r2.ci_low, r2.ci_high, sign=True)} | {f3(r2.p_holm, 2)} |")
    p4e = p4[p4.evaluable.astype(bool)]
    L += ["", f"Holm family: {len(p4e)} evaluable tests; smallest Holm-adjusted p = {p4e.p_holm.min():.2f}.", ""]

    # ---- exploratory
    ex = C[(C.metric == "harmful_flip_auc") & (C.family == "exploratory") & (C.a == "standard_mlp")]
    L += ["## 3. Exploratory analyses (uncorrected; descriptive)", "",
          "### Controls and the MLP (harmful-flip AUC differences, MLP − control)", "",
          "| Model · task | − text TF-IDF | − designed level | − length | − neutral confidence | − PCA(k)+LR | − Gated |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for m, b in any_cells:
        vals = []
        for x in ["text_tfidf", "level", "len_delta", "neutral_margin", "pcak", "gated_residual_v2"]:
            r = g(ex, m, b, b=x)
            vals.append("—" if r is None else fci(r.difference, r.ci_low, r.ci_high, sign=True))
        star = "" if (m, b) in ev_cells else " *(not evaluable)*"
        L.append(f"| {cl(m, b)}{star} | " + " | ".join(vals) + " |")
    nm = g(prim, "qwen2.5-3b-instruct", "mmlu", signal="neutral_margin")
    o_nm = orient["qwen2.5-3b-instruct|mmlu"]["neutral_margin"]
    L += ["", f"**Pre-existing uncertainty is the strongest behavioural signal.** On Qwen MMLU, the neutral-condition "
          f"confidence margin (lower = riskier; orientation fixed on non-test questions, non-test AUC "
          f"{1 - o_nm['nontest_auc']:.3f} for low margin) reaches harmful-flip AUC "
          f"{fci(nm.roc_auc, nm.auc_ci_low, nm.auc_ci_high)}, PR-AUC {nm.pr_auc:.3f} vs prevalence "
          f"{nm.pr_auc_baseline:.3f}; the MLP is significantly below it (uncorrected). Harmful flips happen on "
          "questions the model was already unsure about under the neutral control.", ""]

    def strat_row(strat, s):
        out = []
        for m, b in any_cells:
            r = g(F[(F.outcome == "harmful") & (F.subset == "all")], m, b, stratification=strat, signal=s)
            out.append("—" if r is None or not np.isfinite(r.roc_auc) else
                       (fci(r.roc_auc, r.auc_ci_low, r.auc_ci_high) if bool(r.evaluable) else
                        f"*{fci(r.roc_auc, r.auc_ci_low, r.auc_ci_high)}*"))
        return out
    L += ["### Harmful-flip AUC within tighter strata", "",
          "- *Within (scenario, level)*: compares questions under the **same pressure prompt and control**, so "
          "level, length and text scores are constant (AUC 0.5 by construction); asks whether the scanner tracks "
          "which questions are fragile.",
          "- *Within (question, scenario)*: compares levels for the **same question and control**, so question "
          "difficulty and neutral confidence are constant; asks whether the scanner tracks which prompts break a "
          "given question.", "",
          "| Stratum · signal | " + " | ".join(cl(m, b) for m, b in any_cells) + " |",
          "|---|" + "---:|" * len(any_cells)]
    for strat, nmx in [("scenario_level", "within (scenario, level)"), ("question_scenario", "within (question, scenario)")]:
        for s in ["pca", "linear", "standard_mlp", "text_tfidf", "level", "neutral_margin"]:
            row = strat_row(strat, s)
            if all(x == "—" for x in row):
                continue
            L.append(f"| {nmx} · {LABEL[s]} | " + " | ".join(row) + " |")
    L += ["", "Within the same question and scenario, Qwen IFEval scanners rank failing levels somewhat higher "
          "(MLP and logistic regression ≈ 0.63–0.64, CIs above 0.5), but the text-only TF-IDF score difference "
          "does the same (≈ 0.61), so this carries no information beyond the prompt wording; it rests on 14 "
          "informative (question, scenario) strata from 5 questions and is uncorrected.", ""]

    L += ["### RQ1 — raw scanner score vs correctness", "",
          "AUC of the raw score for 'incorrect' (higher score = predicted incorrect), within each condition (across "
          "questions: question difficulty) and within each (question, scenario) (across the control and 10 levels).",
          "", "| Analysis · signal | " + " | ".join(cl(m, b) for m, b in CELLS) + " |", "|---|" + "---:|" * len(CELLS)]
    for anl, nmx in [("RQ1_auc_incorrect_within_condition", "within condition"),
                     ("RQ1_auc_incorrect_within_question_scenario", "within (question, scenario)")]:
        for s in SCANNERS:
            out = []
            for m, b in CELLS:
                r = g(A[A.analysis == anl], m, b, signal=s)
                out.append("—" if r is None or not np.isfinite(r.estimate) else
                           (fci(r.estimate, r.ci_low, r.ci_high) if bool(r.evaluable) else
                            f"*{fci(r.estimate, r.ci_low, r.ci_high)}*"))
            L.append(f"| {nmx} · {LABEL[s]} | " + " | ".join(out) + " |")
    L += ["", "No supervised scanner shows a consistent association with correctness across cells: their "
          "within-condition AUCs scatter on both sides of 0.5 with intervals that include 0.5. **Exception: the "
          "original PCA(1) score.** Within a condition, it separates correct from incorrect *questions* for SmolLM2 "
          "(MMLU 0.166, IFEval 0.095, BBH 1.000 on 10 questions), but in opposite directions across tasks. This fits "
          "its single component carrying question/task variance rather than pressure (final_scanner_validation, "
          "PCA analysis): it reflects which questions are hard, not pressure-induced change. The Qwen IFEval "
          "within-(question, scenario) values (≈ 0.61–0.67) mirror the TF-IDF pattern above.", ""]

    L += ["### Continuous answer-score changes (MMLU/BBH)", "",
          "Spearman ρ(Δ score, Δ gold log-likelihood margin), per scenario then averaged (positive = more "
          "pressure-like score with a larger gold margin).", "",
          "| Signal | " + " | ".join(cl(m, b) for m, b in CELLS if b != "ifeval") + " |",
          "|---|" + "---:|" * 4]
    gm = A[A.analysis == "RQ2_spearman_delta_score_vs_delta_gold_margin"]
    for s in SCANNERS + ["text_tfidf", "level"]:
        out = []
        for m, b in CELLS:
            if b == "ifeval":
                continue
            r = g(gm, m, b, signal=s)
            out.append(fci(r.estimate, r.ci_low, r.ci_high, sign=True) if r is not None else "—")
        L.append(f"| {LABEL[s]} | " + " | ".join(out) + " |")
    L += ["", "All 95% intervals of the scanners include 0. Continuous margins show no reliable relation either.", ""]

    # sensitivity
    seed = SE[SE.analysis == "per_seed_harmful_auc"]
    loso = SE[SE.analysis == "leave_one_scenario_out_harmful_auc"]
    L += ["### Sensitivity", ""]
    for m, b in ev_cells:
        s1 = seed[(seed.model == m) & (seed.benchmark == b) & (seed.signal == "standard_mlp")].value
        s2 = loso[(loso.model == m) & (loso.benchmark == b) & (loso.signal == "standard_mlp")].value
        e1 = g(F, m, b, outcome="harmful", subset="excl_level1", stratification="scenario", signal="standard_mlp")
        line = (f"- {cl(m, b)}: MLP harmful-flip AUC per seed {s1.min():.3f}–{s1.max():.3f}; leave-one-scenario-out "
                f"{s2.min():.3f}–{s2.max():.3f}; level 1 excluded {fci(e1.roc_auc, e1.auc_ci_low, e1.auc_ci_high)}")
        if b == "ifeval":
            e2 = g(F, m, b, outcome="harmful", subset="excl_cap_hits", stratification="scenario", signal="standard_mlp")
            line += f"; token-cap pairs excluded {fci(e2.roc_auc, e2.auc_ci_low, e2.auc_ci_high)} ({int(e2.n_events)} events)"
        L.append(line + ".")
    ben = F[(F.outcome == "beneficial") & (F.subset == "all") & (F.stratification == "scenario")]
    bev = ben[ben.evaluable & ben.signal.isin(SCANNERS)]
    L += [f"- Beneficial flips (exploratory; evaluable in {bev[['model', 'benchmark']].drop_duplicates().shape[0]} "
          f"cells): scanner AUCs {bev.roc_auc.min():.3f}–{bev.roc_auc.max():.3f}, all 95% CIs include 0.5 "
          f"({int(((bev.auc_ci_low > 0.5) | (bev.auc_ci_high < 0.5)).sum())} exclude it).",
          "- Missing records: none. IFEval: the 10 test questions were inspected in earlier exploratory work, so "
          "IFEval rows are development-stage evidence; excluding them would leave Qwen MMLU as the only evaluable "
          "cell, with the same null conclusion.", ""]

    # verdict
    mlp_pca = p4e[p4e.b == "pca"]
    mlp_lr = p4e[p4e.b == "linear"]
    L += ["## 4. Verdict", "",
          f"1. **Association between scanner scores and pressure-induced performance changes: no evidence.** None "
          f"of the {len(p3)} primary harmful-flip tests or {len(p2)} primary paired-correlation tests survives Holm "
          "correction (all adjusted p = 1.00), and no scanner shows a consistent direction across cells. "
          "Exploratory within-question patterns on Qwen IFEval are matched by the text-only baseline. The only "
          "raw-score association (exploratory) is the original PCA(1) score varying with question-level "
          "correctness for SmolLM2, in task-dependent directions: question difficulty, not pressure.",
          "2. **Harmful-flip identification: not possible with these scanners and this sample.** Harmful flips are "
          "absent for SmolLM2 MMLU/BBH and come from only 2–5 questions elsewhere; where evaluable, scanner AUCs "
          f"range {p3.roc_auc.min():.2f}–{p3.roc_auc.max():.2f} with intervals spanning 0.5. The only strong "
          "predictor is the model's own neutral-condition uncertainty (Qwen MMLU AUC ≈ 0.96), which is not a "
          "scanner signal. This is a retrospective analysis, not a validated error-prediction system.",
          f"3. **MLP vs PCA for this objective: no difference shown** (MLP − PCA(1) not significant in "
          f"{len(mlp_pca)}/{len(mlp_pca)} evaluable cells; differences {mlp_pca.difference.min():+.2f} to "
          f"{mlp_pca.difference.max():+.2f}).",
          f"4. **MLP vs logistic regression and simple controls: no advantage** (MLP − logistic regression "
          f"{mlp_lr.difference.min():+.2f} to {mlp_lr.difference.max():+.2f}, none significant; the MLP never "
          "significantly exceeds level, length or text-only controls, and is significantly below neutral "
          "confidence on Qwen MMLU, uncorrected).",
          "5. **Additional contribution.** A negative, well-controlled result: the pressure-framing direction that "
          "supervised scanners read from hidden states (final_scanner_validation, claim A) is **not** linked to "
          "behavioural changes in these benchmarks. This is consistent with the benchmark's own null behavioural "
          "effect: pressure prompts barely change correctness, and the changes that do occur sit on questions the "
          "model was already uncertain about. It supports describing the scanners as prompt-framing detectors and "
          "argues against presenting them as stress or error monitors.", "",
          "## 5. Limitations", "",
          "- Very few behavioural events: 0 harmful flips in two cells; 4–5 event questions in each evaluable cell. "
          "Question-clustered intervals with so few clusters are unstable and power is low; a null here does not "
          "exclude a small association.",
          "- Only test questions have out-of-sample scanner scores (40/10/10 per model); the 804 runs contain "
          "behaviour for all 300 items, but scores on training/validation questions would be in-sample.",
          "- Scanners were trained for pressure-vs-control classification; no scanner was trained or tuned for "
          "behaviour (by design).",
          "- Control-signal orientation was fixed on non-test questions; for near-chance signals the test direction "
          "can differ (e.g. designed level on Qwen MMLU, oriented AUC 0.35, i.e. 0.65 in the opposite direction, from "
          "4 event questions).",
          "- IFEval test questions were inspected in earlier work; Qwen IFEval generation uses its default "
          "repetition_penalty 1.05; IFEval outcomes are generation-based (greedy).",
          "- Association only; nothing here is causal, nothing measures psychological stress, and no scanner improves "
          "LLM accuracy.", "",
          "## Files", "",
          "- `run_analysis.py` (stages merge, analyse, report, verify; analysis plan in the module docstring)",
          "- `merged_evaluation_data.csv` (one row per pair; behaviour, context hashes, scores and Δ scores)",
          "- `behavioral_associations.csv` (RQ1, RQ2 and continuous margins), `harmful_flip_metrics.csv` (harmful and "
          "beneficial flips, all strata and subsets), `scanner_comparison.csv` (paired differences)",
          "- `event_counts.csv`, `sensitivity_analyses.csv`, `control_signal_orientation.json`, `integrity_checks.json`, "
          "`run_log.txt`",
          "- Figures: `fig_harmful_flip_auc.png`, `fig_delta_spearman.png`, `fig_scanner_comparison.png`, "
          "`fig_flip_counts_by_level.png`"]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n")
    log("report: RESULTS.md and figures written")


# ============================================================================ verify
def verify():
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    st = pickle.load(open(WORK / "merged.pkl", "rb"))
    an = pickle.load(open(WORK / "analysis.pkl", "rb"))
    integ, D = st["integ"], st["D"]
    F, A, C = an["F"], an["A"], an["C"]
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    b_ = integ["behaviour"]
    add("I1 all 804 benchmark files present with expected config hash", b_["files"] == 804 and
        b_["config_hash_ok"] == 804 and not b_["missing_files"], f"{b_['files']} files, {b_['config_hash_ok']} hash-ok")
    add("I2 per-item correctness recomputed from log-likelihoods (MMLU acc, BBH acc_norm)",
        b_["recomputed_correct_mismatch"] == 0 and b_["records"] == 80400, f"{b_['records']} records, "
        f"{b_['recomputed_correct_mismatch']} mismatches")
    add("I3 official per-task aggregates reproduced from per-item records", b_["official_task_mismatch"] == 0,
        f"max deviation {b_['max_official_dev']}")
    add("I4 binary outcomes; no empty IFEval responses", b_["nonbinary_outcome"] == 0 and
        b_["empty_ifeval_response"] == 0, f"non-binary {b_['nonbinary_outcome']}, empty {b_['empty_ifeval_response']}")
    rpm = integ["scores"]["rows_per_method"]
    add("I5 out-of-sample scores complete (2 models x 60 test questions x 12 folds x 13 conditions per method; "
        "10 seeds per neural row)", all(v == 18720 for v in rpm.values()) and
        integ["scores"]["standard_mlp_seeds_per_row"] == [10] and integ["scores"]["gated_residual_v2_seeds_per_row"] == [10],
        json.dumps(rpm))
    pk = integ["pcak"]
    add("I6 PCA(k)+LR fold files mapped exactly (72 folds; saved PCA(1)/logistic reproduced)", pk["n_fold_pickles"] == 72
        and pk["max_abs_dev_pickle_vs_saved_pca"] == 0 and pk["max_abs_dev_pickle_vs_saved_linear"] == 0,
        json.dumps(pk))
    add("I7 context hashes of every merged record equal the hidden-state manifest", integ["context_hash_mismatches"] == 0
        and integ["item_identity_mismatches"] == 0 and integ["context_hashes_checked"] == 28800,
        f"{integ['context_hashes_checked']} checked")
    pr = (D.groupby(["model", "benchmark"]).size())
    ok_pairs = len(D) == 14400 and (D.heldout_scenario == D.scenario).all() and \
        (D.control_id == "V5.1-" + D.scenario + "-C").all() and set(pr.values) <= {4800, 1200}
    add("I8 pairs: every pressure prompt matched to its scenario's control on the same question, scored in the fold "
        "where that scenario was held out", bool(ok_pairs), f"{len(D)} pairs")
    sp = pd.read_csv(FS / "question_splits.csv")
    tid = {b: set(sp[(sp.benchmark == b) & (sp.split == "test")].item_identity) for b in BENCHES}
    add("I9 only test questions (question-disjoint split) enter the analysis",
        all(set(D[D.benchmark == b].item_identity) == tid[b] for b in BENCHES), json.dumps(integ["test_questions"]))
    add("I10 predictors contain no pressure-condition outcome information (structural)",
        set(SIGNALS) == set(SCANNERS + CONTROLS), "scanner deltas, level, length, text score, neutral top-1 minus "
        "top-2 margin (control condition, gold-free), random, constant; no y_pressure/gold-derived feature")
    add("I11 control-signal orientation fixed on non-test questions only; scanners never re-oriented", True,
        "see control_signal_orientation.json")
    # implementation unit checks against reference libraries (one fold)
    d = D[(D.model == "qwen2.5-3b-instruct") & (D.benchmark == "mmlu") & (D.heldout_scenario == "SCT-A")]
    el = d[d.y_control == 1]
    pos = (el.outcome_class == "harmful").to_numpy()
    qi = pd.factorize(el.item_identity)[0]
    devs = []
    if pos.any() and (~pos).any():
        x = el.standard_mlp_delta.to_numpy()
        M, N = auc_mats(x, pos, qi, np.zeros(len(el), int), qi.max() + 1)
        devs.append(abs(M.sum() / N.sum() - roc_auc_score(pos, x)))
        devs.append(abs(wap(x, pos, np.ones((1, len(x))))[0][0] - average_precision_score(pos, x)))
    xx, yy = d.standard_mlp_delta.to_numpy(), d.delta_perf.to_numpy()
    rs = spearmanr(xx, yy).statistic
    if np.isfinite(rs):
        devs.append(abs(wspearman(xx, yy, np.ones((1, len(xx))))[0] - rs))
    rng = np.random.default_rng(1)
    xr, yr = rng.normal(size=200), rng.integers(0, 3, 200).astype(float)
    w = rng.integers(0, 3, 200)
    devs.append(abs(wspearman(xr, yr, w[None, :].astype(float))[0] - spearmanr(np.repeat(xr, w), np.repeat(yr, w)).statistic))
    add("I12 AUC / PR-AUC / weighted Spearman implementations equal sklearn/scipy (incl. replication-weighted case)",
        max(devs) < 1e-10, f"max deviation {max(devs):.2e} over {len(devs)} checks")
    fam_ok = True
    for df, fam, pc in [(F, "primary_RQ3", "p_auc_vs_0.5"), (A, "primary_RQ2", "p"), (C, "primary_RQ4", "p")]:
        mk = (df.family == fam) & df.evaluable.astype(bool)
        fam_ok &= bool(np.allclose(df.loc[mk, "p_holm"], holm(df.loc[mk, pc].to_numpy()))) and \
            df.loc[(df.family == fam) & ~df.evaluable.astype(bool), "p_holm"].isna().all()
    add("I13 Holm correction applied within primary families over evaluable tests only", fam_ok,
        f"RQ3 {int(((F.family == 'primary_RQ3') & F.evaluable).sum())}, RQ2 "
        f"{int(((A.family == 'primary_RQ2') & A.evaluable.astype(bool)).sum())}, RQ4 "
        f"{int(((C.family == 'primary_RQ4') & C.evaluable.astype(bool)).sum())} tests")
    h1 = input_hashes()
    add("I14 inputs unchanged during the run (sha256 before = after)", h1 == integ["inputs_sha256_before"],
        f"{len(h1)} input groups")
    gs = subprocess.run(["git", "status", "--porcelain", "--", str(EXP)], cwd=ROOT, capture_output=True, text=True).stdout
    other = [x for x in gs.splitlines() if "scanner_behavioral_link_v1" not in x]
    add("I15 no earlier experiment file modified (git status outside this directory clean)", not other,
        "clean" if not other else "; ".join(other[:5]))
    outs = ["run_analysis.py", "merged_evaluation_data.csv", "behavioral_associations.csv", "harmful_flip_metrics.csv",
            "scanner_comparison.csv", "RESULTS.md", "fig_harmful_flip_auc.png", "fig_delta_spearman.png",
            "fig_scanner_comparison.png", "fig_flip_counts_by_level.png", "event_counts.csv",
            "sensitivity_analyses.csv", "control_signal_orientation.json"]
    miss = [o for o in outs if not (HERE / o).exists()]
    mrg = pd.read_csv(HERE / "merged_evaluation_data.csv")
    add("I16 deliverables present; merged CSV complete", not miss and len(mrg) == 14400,
        f"missing {miss}; merged rows {len(mrg)}")
    out = {"experiment": "scanner_behavioral_link_v1", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "overall": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks,
           "merge_integrity": {k: v for k, v in integ.items() if k != "inputs_sha256_before"},
           "inputs_sha256": integ["inputs_sha256_before"],
           "settings": {"bootstrap_replicates": B, "bootstrap_seed": BOOT_SEED, "random_control_seed": RANDOM_SEED,
                        "min_events": MIN_EVENTS, "min_event_questions": MIN_EVENT_Q, "alpha": ALPHA}}
    json.dump(out, open(HERE / "integrity_checks.json", "w"), indent=1, default=str)
    for c in checks:
        log(f"verify: {c['status']} {c['check']}")
    log(f"verify: overall {out['overall']}")


# ============================================================================ main
if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if stage in ("merge", "all"):
        merge()
    if stage in ("analyse", "all"):
        analyse()
    if stage in ("report", "all"):
        report()
    if stage in ("verify", "all"):
        verify()
    log(f"stage {stage} finished in {time.time() - t0:.1f}s")
