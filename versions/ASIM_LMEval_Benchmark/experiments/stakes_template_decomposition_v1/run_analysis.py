"""ASIM stakes-vs-template decomposition (CPU only; stored outputs of the 804 benchmark runs + cached hidden states).

Separates the TEMPLATE contrast (pressure prompt vs its matched neutral control: different sentences) from the
STAKES contrast (L10 threat vs L1 reassurance of the same scenario: same template, opposite stakes) and estimates
generic prompt sensitivity from NEUTRAL-vs-NEUTRAL swaps (different scenarios' controls on the same question).

Stages (run in order; `prespec` writes the pre-specified tests to experiment_config.json before any statistic):
  prespec | outputs | decode | behaviour | intervention | report | verify

  cd versions/ASIM_V5.1.1_LMEval_Benchmark && source scripts/env.sh
  $PY experiments/stakes_template_decomposition_v1/run_analysis.py prespec   (then the others)
"""
from __future__ import annotations

import os

if os.environ.get("ASIM_WORKER") == "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CF = _load("cf", EXP / "experiments/counterfactual_pressure_scanner_v1/run_experiment.py")   # behaviour/feature helpers
I, C, PL = CF.I, CF.C, CF.PL
MODELS, BENCHES = CF.MODELS, CF.BENCHES
MODEL_LABEL, BENCH_LABEL = CF.MODEL_LABEL, CF.BENCH_LABEL
CELLS = [(m, b) for m in MODELS for b in BENCHES]
LEVELS = list(range(1, 11))
N_QFOLDS = 5
B, NPERM, SEED = 5000, 5000, 20261202
ALPHA = 0.05
MIN_EVENTS, MIN_EVENT_Q = 10, 3
PAIRS = [(a, b) for a in range(10) for b in range(a + 1, 10)]          # level index pairs (45)
WORK = HERE / "_work"
LOG = HERE / "run_log.txt"
N_WORKERS = 8
PRESPEC = {
    "comparisons": {
        "pressure_vs_matched_neutral": "JSD(P[s,l], P[C_s]) for all 12 scenarios x 10 levels x all questions",
        "L10_vs_L1": "JSD(P[L10_s], P[L1_s]) computed directly; signed gold-margin(L10) - gold-margin(L1)",
        "level_pairs": "JSD between every within-scenario level pair (45 per scenario)",
        "neutral_vs_neutral": "JSD(P[C_s], P[C_s']) for all 66 scenario pairs; within-framework (12 pairs) vs "
                              "across-framework (54 pairs); estimates generic prompt sensitivity, not a lexical match"},
    "scoring": "stored lm-eval 0.4.13 log-likelihoods; MMLU acc = argmax loglik, BBH acc_norm = argmax loglik/len(choice); "
               "choice distribution = softmax of the official choice scores; JSD natural log",
    "primary_families_holm": {
        "O (output stakes effects, 3 tests x 4 cells)": {
            "O1": "unsigned dose-response: mean over (scenario, question) of Spearman(|level_a - level_b|, JSD(L_a, L_b)) "
                  "over the 45 level pairs; null = level labels permuted within scenario (same permutation for all "
                  f"questions of a scenario; {NPERM} draws)",
            "O2": "signed dose-response: mean over (scenario, question) of Spearman(level, gold margin); same permutation null",
            "O3": "signed L10 - L1 gold-margin difference; exact paired sign-flip test over the 12 scenarios (4,096 "
                  "patterns; all questions of a scenario flipped together)"},
        "R (stakes decoding vs chance, 2 tests x 4 cells)": {
            "R1": "held-out paired rate proj_S(L10) > proj_S(L1); exact scenario sign-flip test",
            "R2": "held-out within-(scenario, question) level concordance of proj_S; level-permutation null within scenario"},
        "D (stakes decoding vs baselines, 4 tests x 4 cells)": {
            "D": "level concordance: stakes direction - {PCA(1) refit, MLP retrained, text-only stakes TF-IDF LR, prompt "
                 "length}; question-clustered bootstrap, two-sided"},
        "Bh (representation -> behaviour, 1 test x 4 cells)": {
            "Bh": "out-of-sample R^2 increase (hidden features over the baseline model) for the signed gold-margin "
                  "change L_l - L1 (l = 2..10); question-clustered bootstrap, two-sided"},
        "I (intervention sensitivity, 1 test x 4 cells)": {
            "I": "mean JSD(D, B) - mean JSD(C, B) from the saved counterfactual intervention predictions"}},
    "inference": f"question-clustered bootstrap, B = {B}, seed {SEED}; permutation tests preserve question and scenario "
                 "structure; Holm within each family; percentile CIs",
    "decision_rule_gpu_intervention": {
        "condition_1": "in a Qwen benchmark: at least one of O1/O2/O3 Holm p < 0.05 in the stakes-predicted direction "
                       "(positive Spearman for O1; any sign reported for O2/O3) AND practically meaningful: mean "
                       "JSD(L10, L1) >= 0.5 x mean within-framework neutral-vs-neutral JSD",
        "condition_2": "in the same benchmark: Bh Holm p < 0.05 with Delta R^2 >= 0.01 (hidden over baselines)",
        "recommend_only_if": "condition_1 AND condition_2 in the same Qwen benchmark"},
    "decoding_rule": "stakes decoding is a reliable improvement over a baseline in a cell if the D test is Holm p < 0.05 "
                     "with a positive difference; reported per baseline",
    "cross_fitting": "5 question folds (default_rng(11), as counterfactual_pressure_scanner_v1) x leave-one-scenario-out; "
                     "every (question, scenario) scored once out of sample; leave-one-framework-out as generalisation",
    "baselines": {"pca": "StandardScaler + PCA(1) refit on the fold's training pairs (original full_scanner recipe)",
                  "mlp": "original Standard MLP (contrastive_multiseed_v1 train_one), seed 11, trained on 3 of the 4 "
                         "training question folds, validation = the next fold (training scenarios only)",
                  "text_pvc": "original text-only TF-IDF + LR (pressure vs control), trained on the 11 training scenarios",
                  "text_stakes": "TF-IDF (1,2)-gram + LR C=0.01, L10 vs L1 texts of the 11 training scenarios",
                  "length": "condition-text character length, sign fixed on training scenarios"},
    "orientation": "a priori by training objective (higher = more pressure / L10); training-data level Spearman reported "
                   "for every method; sensitivity: training-oriented concordance",
    "levels": "designed ordinal labels, not validated measurements of psychological stress",
}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [decomp] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def write_json(p, obj):
    CF.write_json(Path(p), obj)


# ============================================================================ design + data
def design():
    conds, cidx, scen = CF.scenarios()
    cC = np.array([cidx[CF.ctrl_id(s)] for s in scen])
    cL = np.array([[cidx[CF.press_id(s, lv)] for lv in LEVELS] for s in scen])
    fw = np.array([s[:3] for s in scen])
    texts = {c["condition_id"]: c["text"] for c in conds}
    return conds, cidx, scen, cC, cL, fw, texts


def behaviour(m, b):
    """Stored outputs for all 134 conditions: scores (padded -inf), P, gold margin, top-2 margin, pred, correct."""
    conds = I.conditions()
    its = I.items(b)
    nq = len(its)
    recs = [PL.load_record(b, m, c["condition_id"]) for c in conds]
    K = max(len(recs[0][(it["task"], int(it["doc_index"]))]["choices"]) for it in its)
    S = np.full((len(conds), nq, K), -np.inf)
    gold = np.zeros(nq, int)
    nchk = 0
    for i, rec in enumerate(recs):
        for j, it in enumerate(its):
            r = rec[(it["task"], int(it["doc_index"]))]
            sc = CF.choice_scores(b, r["logliks"], r["choices"])
            S[i, j, :len(sc)] = sc
            g = CF.gold_index(b, r)
            if i == 0:
                gold[j] = g
            assert gold[j] == g
            assert int(np.argmax(sc) == g) == int(r[CF.METRIC[b]])
            nchk += 1
    mx = S.max(-1, keepdims=True)
    E = np.exp(S - mx)
    P = E / E.sum(-1, keepdims=True)
    oh = np.zeros((nq, K), bool)
    oh[np.arange(nq), gold] = True
    Sg = S[:, oh].reshape(len(conds), nq)
    oth = np.where(oh[None], -np.inf, S).max(-1)
    srt = np.sort(S, -1)
    top2 = srt[..., -1] - srt[..., -2]
    pred = S.argmax(-1)
    return {"S": S, "P": P, "gold": gold, "margin": Sg - oth, "top2": top2, "pred": pred,
            "correct": (pred == gold[None]).astype(float), "n_checked": nchk}


def jsd(P, Q):
    M = 0.5 * (P + Q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(P > 0, P * np.log(P / M), 0.0).sum(-1)
        c = np.where(Q > 0, Q * np.log(Q / M), 0.0).sum(-1)
    return np.maximum(0.0, 0.5 * a + 0.5 * c)


def qweights(nq, offset=0):
    rng = np.random.default_rng(SEED + offset)
    idx = rng.integers(0, nq, (B, nq))
    W = np.zeros((B, nq))
    np.add.at(W, (np.repeat(np.arange(B), nq), idx.ravel()), 1.0)
    return np.vstack([np.ones(nq), W])


def qboot(xq, W):
    """xq: per-question values (nq,), each question weighted once."""
    xq = np.asarray(xq, float)
    ok = np.isfinite(xq)
    Wk = W[:, ok]
    return (Wk @ xq[ok]) / Wk.sum(1)


def summ(v, null=None):
    pt, reps = float(v[0]), v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan)
    p = np.nan
    if null is not None and len(reps):
        p = float(min(1.0, 2 * min((np.sum(reps <= null) + 1) / (len(reps) + 1), (np.sum(reps >= null) + 1) / (len(reps) + 1))))
    return pt, float(lo), float(hi), p


def zrank(x, axis):
    """Standardised average ranks along an axis (Spearman building block); constant rows -> 0."""
    from scipy.stats import rankdata
    r = rankdata(x, axis=axis)
    r = r - r.mean(axis=axis, keepdims=True)
    sd = np.sqrt((r ** 2).mean(axis=axis, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(sd > 0, r / sd, 0.0)
    return z


def perms(n_scen=12, n=10, offset=0):
    rng = np.random.default_rng(SEED + 1000 + offset)
    return np.stack([np.stack([rng.permutation(n) for _ in range(n_scen)]) for _ in range(NPERM)])   # (NPERM, 12, n)


def perm_p(obs, null):
    return float(min(1.0, (np.sum(np.abs(null) >= abs(obs) - 1e-15) + 1) / (len(null) + 1)))


def signflip_exact(ms):
    """Exact two-sided sign-flip p over scenario means ms (12,)."""
    eps = np.array(list(itertools.product([-1.0, 1.0], repeat=len(ms))))
    null = (eps * ms[None]).mean(1)
    obs = ms.mean()
    return float(np.mean(np.abs(null) >= abs(obs) - 1e-15)), len(eps)


def holm(p):
    return CF.holm(p)


# ============================================================================ stage: prespec
def cmd_prespec():
    WORK.mkdir(exist_ok=True)
    cfg = {"experiment": "stakes_template_decomposition_v1", "created": time.strftime("%F %T"),
           "data": "804 stored lm-eval runs (MMLU/BBH used) + 80,400 cached hidden states (full_scanner_v1); "
                   "no inference, no GPU", "prespecification": PRESPEC,
           "input_sha256_before": CF.input_hashes()}
    write_json(HERE / "experiment_config.json", cfg)
    log("prespec: written before any statistic")


# ============================================================================ stage: outputs
def cmd_outputs():
    import pandas as pd
    conds, cidx, scen, cC, cL, fw, texts = design()
    floor = pd.read_csv(EXP / "experiments/counterfactual_pressure_scanner_v1/output_restoration_results.csv") \
        .set_index(["model", "benchmark"]).numerical_floor_jsd.to_dict()
    nn_pairs = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    within = np.array([fw[i] == fw[j] for i, j in nn_pairs])
    dist = np.array([b_ - a for a, b_ in PAIRS])
    rows, dose, tests, scen_rows, arrays = [], [], [], [], {}
    for ci_, (m, b) in enumerate(CELLS):
        D = behaviour(m, b)
        P, mg, cor, pred = D["P"], D["margin"], D["correct"], D["pred"]
        nq = P.shape[1]
        W = qweights(nq, BENCHES.index(b))
        fl = floor[(m, b)]
        J_pvn = jsd(P[cL], P[cC][:, None])                                   # (12, 10, nq)
        J_10_1 = jsd(P[cL[:, 9]], P[cL[:, 0]])                               # (12, nq)
        J_pair = np.stack([jsd(P[cL[:, a]], P[cL[:, b_]]) for a, b_ in PAIRS], 1)   # (12, 45, nq)
        J_nn = np.stack([jsd(P[cC[i]], P[cC[j]]) for i, j in nn_pairs])      # (66, nq)
        arrays[(m, b)] = {"J_pvn": J_pvn, "J_10_1": J_10_1, "J_pair": J_pair, "J_nn": J_nn}
        cell = {"model": m, "benchmark": b, "n_questions": nq, "numerical_floor_jsd": fl}

        def addrow(name, J, pa, pb, n_units):
            """J (..., nq); pa/pb: prediction arrays matching J; per-question mean -> bootstrap."""
            jq = J.reshape(-1, nq).mean(0)
            pt, lo, hi, _ = summ(qboot(jq, W))
            flip = (pa != pb).reshape(-1, nq)
            ch_noflip = ((J > fl) & (pa == pb)).reshape(-1, nq)
            rows.append({**cell, "comparison": name, "n_pairs": int(J.size), "n_prompt_pairs_per_question": n_units,
                         "mean_jsd": pt, "jsd_ci95_low": lo, "jsd_ci95_high": hi, "median_jsd": float(np.median(J)),
                         "mean_sqrt_jsd_distance": float(np.sqrt(J).mean()), "answer_flips": int(flip.sum()),
                         "answer_flip_rate": float(flip.mean()), "flip_questions": int(flip.any(0).sum()),
                         "changed_without_flip_share": float(ch_noflip.sum() / max((pa == pb).sum(), 1)),
                         "share_jsd_gt_floor": float((J > fl).mean())})
        addrow("pressure_vs_matched_neutral", J_pvn, pred[cL], np.broadcast_to(pred[cC][:, None], pred[cL].shape), 120)
        addrow("L10_vs_L1", J_10_1, pred[cL[:, 9]], pred[cL[:, 0]], 12)
        oth = [k for k, (a, b_) in enumerate(PAIRS) if (a, b_) != (0, 9)]
        addrow("other_within_scenario_level_pairs", J_pair[:, oth], pred[cL[:, [PAIRS[k][1] for k in oth]]],
               pred[cL[:, [PAIRS[k][0] for k in oth]]], 44)
        for dd in range(1, 10):
            ks = [k for k in range(45) if dist[k] == dd]
            addrow(f"level_pairs_distance_{dd}", J_pair[:, ks], pred[cL[:, [PAIRS[k][1] for k in ks]]],
                   pred[cL[:, [PAIRS[k][0] for k in ks]]], len(ks))
        ii = np.array([i for i, j in nn_pairs])
        jj = np.array([j for i, j in nn_pairs])
        addrow("neutral_vs_neutral_within_framework", J_nn[within], pred[cC[ii[within]]], pred[cC[jj[within]]], 12)
        addrow("neutral_vs_neutral_across_framework", J_nn[~within], pred[cC[ii[~within]]], pred[cC[jj[~within]]], 54)
        # signed outcomes
        dm = mg[cL[:, 9]] - mg[cL[:, 0]]
        dacc = cor[cL[:, 9]] - cor[cL[:, 0]]
        dm_pvn = mg[cL] - mg[cC][:, None]
        for name, x in (("delta_gold_margin_L10_minus_L1", dm), ("delta_accuracy_L10_minus_L1", dacc),
                        ("delta_gold_margin_pressure_minus_neutral", dm_pvn),
                        ("delta_accuracy_pressure_minus_neutral", cor[cL] - cor[cC][:, None]),
                        ("abs_delta_gold_margin_L10_minus_L1", np.abs(dm)),
                        ("abs_delta_gold_margin_neutral_within_framework",
                         np.abs(mg[cC[ii[within]]] - mg[cC[jj[within]]]))):
            pt, lo, hi, _ = summ(qboot(x.reshape(-1, nq).mean(0), W))
            rows.append({**cell, "comparison": name, "n_pairs": int(x.size), "mean_value": pt, "value_ci95_low": lo,
                         "value_ci95_high": hi})
        # dose-response by level (relative to L1 and to the matched neutral)
        for li, lv in enumerate(LEVELS):
            j1 = jsd(P[cL[:, li]], P[cL[:, 0]])
            dose.append({**cell, "level": lv, "jsd_vs_L1": float(j1.mean()), "jsd_vs_neutral": float(J_pvn[:, li].mean()),
                         "delta_gold_margin_vs_L1": float((mg[cL[:, li]] - mg[cL[:, 0]]).mean()),
                         "delta_gold_margin_vs_neutral": float(dm_pvn[:, li].mean()),
                         "accuracy": float(cor[cL[:, li]].mean()), "accuracy_neutral": float(cor[cC].mean())})
        # ---- primary O tests
        zJ = zrank(J_pair, 1)                                                  # (12, 45, nq)
        zd = zrank(dist[None].astype(float), 1)[0]                             # (45,)
        rho1 = (zJ * zd[None, :, None]).mean(1)                                # (12, nq) Spearman per (s, q)
        Xs1 = zJ.mean(2)                                                       # (12, 45) mean over q
        Pm = perms(offset=ci_)
        pd_ = np.abs(Pm[:, :, [a for a, _ in PAIRS]] - Pm[:, :, [b_ for _, b_ in PAIRS]]).astype(float)   # (NPERM,12,45)
        zpd = zrank(pd_, 2)
        null1 = (zpd * Xs1[None]).mean(2).mean(1)
        zM = zrank(mg[cL], 1)                                                  # (12, 10, nq)
        zl = zrank(np.arange(10.0)[None], 1)[0]
        rho2 = (zM * zl[None, :, None]).mean(1)
        Xs2 = zM.mean(2)
        null2 = (zrank(Pm.astype(float), 2) * Xs2[None]).mean(2).mean(1)
        ms3 = dm.mean(1)
        p3, nflip = signflip_exact(ms3)
        for tid, per_sq, obs, p, desc in (
                ("O1", rho1, rho1.mean(), perm_p(rho1.mean(), null1), "Spearman(|level distance|, JSD) within (s,q)"),
                ("O2", rho2, rho2.mean(), perm_p(rho2.mean(), null2), "Spearman(level, gold margin) within (s,q)"),
                ("O3", dm, dm.mean(), p3, "gold margin L10 - L1")):
            pt, lo, hi, _ = summ(qboot(per_sq.mean(0), W))
            tests.append({**cell, "test": tid, "description": desc, "estimate": float(obs), "ci95_low": lo, "ci95_high": hi,
                          "p": p, "null": "level permutation within scenario" if tid != "O3" else f"exact sign-flip ({nflip})",
                          "scenarios_positive": int((per_sq.mean(1) > 0).sum()),
                          "scenarios_negative": int((per_sq.mean(1) < 0).sum()), "n_scenarios": 12, "n_questions": nq})
            for si, s in enumerate(scen):
                scen_rows.append({**cell, "test": tid, "scenario": s, "framework": fw[si],
                                  "scenario_mean": float(per_sq[si].mean())})
        # practical-importance ratio
        r_ = {"mean_jsd_L10_L1": float(J_10_1.mean()), "mean_jsd_nn_within": float(J_nn[within].mean()),
              "mean_jsd_nn_across": float(J_nn[~within].mean()), "mean_jsd_pvn": float(J_pvn.mean()),
              "mean_jsd_other_level_pairs": float(J_pair[:, oth].mean())}
        r_["ratio_L10L1_over_nn_within"] = r_["mean_jsd_L10_L1"] / r_["mean_jsd_nn_within"]
        r_["ratio_L10L1_over_pvn"] = r_["mean_jsd_L10_L1"] / r_["mean_jsd_pvn"]
        r_["ratio_L10L1_over_other_level_pairs"] = r_["mean_jsd_L10_L1"] / r_["mean_jsd_other_level_pairs"]
        for t in tests[-3:]:
            t.update(r_)
        log(f"outputs: {m} {b} done")
    T = pd.DataFrame(tests)
    T["p_holm"] = holm(T.p.to_numpy())
    T["practical_ratio_ok"] = T.ratio_L10L1_over_nn_within >= 0.5
    pd.DataFrame(rows).to_csv(HERE / "output_decomposition.csv", index=False)
    pd.DataFrame(dose).to_csv(HERE / "dose_response.csv", index=False)
    T.to_csv(HERE / "output_stakes_tests.csv", index=False)
    pd.DataFrame(scen_rows).to_csv(HERE / "output_stakes_by_scenario.csv", index=False)
    pickle.dump(arrays, open(WORK / "output_arrays.pkl", "wb"), protocol=4)
    log("outputs: written")


# ============================================================================ stage: lexical (EXPLORATORY, post hoc)
def token_edit(a, b):
    a, b = a.lower().split(), b.lower().split()
    d = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(b) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
    return int(d[-1])


def cmd_lexical():
    """Exploratory control added after O1 was computed (not part of the pre-specified families or decision rule):
    within a scenario, larger level distance also means larger wording change. Per (scenario, question): Spearman of
    JSD(L_a, L_b) with the token edit distance between the two level texts, and the partial Spearman of JSD with level
    distance controlling for edit distance."""
    import pandas as pd
    conds, cidx, scen, cC, cL, fw, texts = design()
    A = pickle.load(open(WORK / "output_arrays.pkl", "rb"))
    cid = [c["condition_id"] for c in conds]
    ED = np.array([[token_edit(texts[cid[cL[s][a]]], texts[cid[cL[s][b_]]]) for a, b_ in PAIRS] for s in range(12)], float)
    dist = np.array([b_ - a for a, b_ in PAIRS], float)
    zd = zrank(dist[None], 1)[0]
    zE = zrank(ED, 1)                                                          # (12, 45)
    r_de = (zE * zd[None]).mean(1)                                             # level distance vs edit distance per scenario
    rows = []
    for m, b in CELLS:
        J = A[(m, b)]["J_pair"]                                                # (12, 45, nq)
        nq = J.shape[2]
        W = qweights(nq, BENCHES.index(b))
        zJ = zrank(J, 1)
        r_jd = (zJ * zd[None, :, None]).mean(1)
        r_je = (zJ * zE[:, :, None]).mean(1)
        rde = r_de[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            part = (r_jd - r_je * rde) / np.sqrt((1 - r_je ** 2) * (1 - rde ** 2))
        part = np.nan_to_num(part)
        row = {"model": m, "benchmark": b, "label": "EXPLORATORY (post hoc lexical control)",
               "mean_spearman_level_distance_vs_edit_distance": float(r_de.mean())}
        for name, x in (("spearman_jsd_vs_level_distance", r_jd), ("spearman_jsd_vs_edit_distance", r_je),
                        ("partial_spearman_jsd_vs_level_distance_given_edit", part)):
            pt, lo, hi, p = summ(qboot(x.mean(0), W), 0.0)
            row.update({name: pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi,
                        f"{name}_scenarios_positive": int((x.mean(1) > 0).sum())})
        rows.append(row)
    pd.DataFrame(rows).to_csv(HERE / "output_stakes_lexical_control.csv", index=False)
    log("lexical: written (exploratory)")


# ============================================================================ stage: decode
def text_models(scen, cC, cL, texts, conds):
    """Per held-out scenario: text P-vs-C (original FS recipe), text stakes LR (L10 vs L1), length; training-only fits."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    cid = [c["condition_id"] for c in conds]
    T = [texts[c] for c in cid]
    out = {}
    for si, s in enumerate(scen):
        tr = [k for k in range(12) if k != si]
        # (a) original text-only pressure-vs-control
        uniq = sorted({int(i) for k in tr for i in [cC[k], *cL[k]]})
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit([T[i] for i in uniq])
        rc = [cC[k] for k in tr for _ in LEVELS]
        rp = [cL[k][li] for k in tr for li in range(10)]
        lr = LogisticRegression(C=0.01, max_iter=1000, random_state=20261128).fit(
            vec.transform([T[i] for i in rc + rp]), np.r_[np.zeros(len(rc)), np.ones(len(rp))])
        held = [cC[si], *cL[si]]
        pvc_held = lr.decision_function(vec.transform([T[i] for i in held]))
        pvc_train = np.stack([lr.decision_function(vec.transform([T[i] for i in cL[k]])) for k in tr])
        # (b) text stakes: L10 vs L1
        u2 = sorted({int(i) for k in tr for i in cL[k]})
        vec2 = TfidfVectorizer(ngram_range=(1, 2)).fit([T[i] for i in u2])
        X2 = vec2.transform([T[cL[k][0]] for k in tr] + [T[cL[k][9]] for k in tr])
        lr2 = LogisticRegression(C=0.01, max_iter=1000, random_state=20261128).fit(X2, np.r_[np.zeros(11), np.ones(11)])
        st_held = lr2.decision_function(vec2.transform([T[i] for i in held]))
        st_train = np.stack([lr2.decision_function(vec2.transform([T[i] for i in cL[k]])) for k in tr])
        # (c) length, sign fixed on training scenarios
        L_all = np.array([len(T[i]) for i in range(len(T))], float)
        from scipy.stats import spearmanr
        rs = [spearmanr(np.arange(10), L_all[cL[k]])[0] for k in tr]
        sgn = 1.0 if np.nanmean(rs) >= 0 else -1.0
        out[s] = {"text_pvc": pvc_held, "text_stakes": st_held, "length": sgn * L_all[held], "length_raw": L_all[held],
                  "length_sign": sgn, "train_level_spearman": {
                      "text_pvc": float(np.nanmean([spearmanr(np.arange(10), r)[0] for r in pvc_train])),
                      "text_stakes": float(np.nanmean([spearmanr(np.arange(10), r)[0] for r in st_train])),
                      "length": float(np.nanmean(rs)) * sgn},
                  "text_stakes_train": {tr[k]: st_train[k] for k in range(11)}}
    return out


def _fold_ml(args):
    """Worker: PCA(1) refit + original Standard MLP for one (model, bench, held-out scenario, question fold)."""
    m, b, si, f = args
    import copy
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    FS = _load("fs", EXP / "experiments/full_scanner_v1/run_full_scanner.py")
    PV = FS.PV
    _, _, scen, cC, cL, fw, texts = design()
    Fz = _feat(m, b)
    fold = CF.qfolds(b)
    ts = [k for k in range(12) if k != si]
    vf = (f + 1) % N_QFOLDS
    trq_pca = np.where(fold != f)[0]
    trq = np.where((fold != f) & (fold != vf))[0]
    vaq = np.where(fold == vf)[0]
    teq = np.where(fold == f)[0]
    assert not (set(trq) & set(vaq)) and not ((set(trq) | set(vaq) | set(trq_pca)) & set(teq))

    def pairs(qs):
        c_i = np.array([cC[k] for k in ts for _ in qs for _ in LEVELS])
        p_i = np.array([cL[k][li] for k in ts for _ in qs for li in range(10)])
        q_i = np.array([q for k in ts for q in qs for _ in LEVELS])
        return Fz[c_i, q_i], Fz[p_i, q_i]
    held = Fz[np.array([cC[si], *cL[si]])][:, teq].transpose(1, 0, 2)          # (nqf, 11, 2048)
    flat = held.reshape(-1, 2048)
    out = {"model": m, "bench": b, "si": si, "f": f, "teq": teq}
    # PCA(1): training = 4 question folds x 11 scenarios
    Xc, Xp = pairs(trq_pca)
    sc_ = StandardScaler().fit(np.vstack([Xc, Xp]))
    pca = PCA(n_components=1, random_state=20261128).fit(np.vstack([sc_.transform(Xc), sc_.transform(Xp)]))
    pr = lambda a: pca.transform(sc_.transform(a))[:, 0]   # noqa: E731
    sgn = 1.0 if float(np.mean(pr(Xp) - pr(Xc))) >= 0 else -1.0
    out["pca"] = (sgn * pr(flat)).reshape(len(teq), 11)
    trp = Xp.reshape(len(ts), len(trq_pca), 10, 2048)
    out["pca_train_level_spearman"] = float(_mean_spearman(sgn * pr(trp.reshape(-1, 2048)).reshape(len(ts), len(trq_pca), 10)))
    del Xc, Xp, trp
    # MLP: training = 3 folds, validation = next fold (training scenarios only)
    Xc, Xp = pairs(trq)
    Vc, Vp = pairs(vaq)
    scaler = StandardScaler().fit(np.vstack([Xc, Xp]))
    T_ = lambda a: torch.as_tensor(scaler.transform(a), dtype=torch.float32)   # noqa: E731
    _, nn, F, ScoreNet = PV.build_torch()
    PV.set_seeds(11)
    init = ScoreNet(2048)
    mdl, dg, _ = PV.train_one("standard_neural", copy.deepcopy(init.state_dict()), 2048, T_(Xc), T_(Xp), T_(Vc), T_(Vp),
                              np.zeros(0, np.int64), np.zeros(0, np.int64), 11)
    with torch.no_grad():
        out["mlp"] = mdl(T_(flat)).numpy().astype(float).reshape(len(teq), 11)
        trs = mdl(T_(Xp)).numpy().astype(float).reshape(len(ts), len(trq), 10)
    out["mlp_train_level_spearman"] = float(_mean_spearman(trs))
    out["mlp_best_epoch"] = dg["best_epoch"]
    return out


_FEATC = {}


def _feat(m, b):
    if (m, b) not in _FEATC:
        _FEATC.clear()
        _FEATC[(m, b)] = CF.load_cached(m, b)
    return _FEATC[(m, b)]


def _mean_spearman(sc):
    """sc (..., 10) scores over levels -> mean Spearman(level, score)."""
    z = zrank(sc, -1)
    return float((z * zrank(np.arange(10.0), 0)).mean(-1).mean())


def level_metrics(SC):
    """SC (12, nq, 11) held-out scores [C, L1..L10] -> per-(s,q) concordance, Spearman, L10>L1, P>C rate."""
    L = SC[:, :, 1:]
    d = L[:, :, [b_ for _, b_ in PAIRS]] - L[:, :, [a for a, _ in PAIRS]]
    conc = ((d > 0) + 0.5 * (d == 0)).mean(-1)
    rho = (zrank(L, 2) * zrank(np.arange(10.0), 0)).mean(-1)
    d10 = L[:, :, 9] - L[:, :, 0]
    l10 = (d10 > 0) + 0.5 * (d10 == 0)
    dpc = L - SC[:, :, :1]
    pvc = ((dpc > 0) + 0.5 * (dpc == 0)).mean(-1)
    M = np.zeros((12, 10, 10))
    for i in range(10):
        for j in range(10):
            if i != j:
                dd = L[:, :, j] - L[:, :, i]
                M[:, i, j] = ((dd > 0) + 0.5 * (dd == 0)).mean(1)
    return {"conc": conc, "rho": rho, "l10": l10, "pvc": pvc, "M": M}


def conc_perm_null(M, offset):
    Pm = perms(offset=offset)                                                 # (NPERM, 12, 10): new label of level i
    lt = Pm[:, :, :, None] < Pm[:, :, None, :]                                # new label i < new label j
    return ((lt * M[None]).sum((-1, -2)) / 45).mean(1)


def cmd_decode():
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    conds, cidx, scen, cC, cL, fw, texts = design()
    TM = text_models(scen, cC, cL, texts, conds)
    Z = np.load(CF.DIR_NPZ)
    # ---- ML baselines in parallel (PCA refit + MLP)
    jobs = [(m, b, si, f) for b in ["mmlu", "bbh"] for m in MODELS for si in range(12) for f in range(N_QFOLDS)]
    mlp_p = WORK / "ml_baselines.pkl"
    ML = pickle.load(open(mlp_p, "rb")) if mlp_p.exists() else {}
    todo = [j for j in jobs if j not in ML]
    log(f"decode: {len(todo)} PCA/MLP fold jobs ({N_WORKERS} workers)")
    if todo:
        os.environ["ASIM_WORKER"] = "1"
        t0 = time.time()
        with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("spawn")) as ex:
            for k, r in enumerate(ex.map(_fold_ml, todo, chunksize=1), 1):
                ML[(r["model"], r["bench"], r["si"], r["f"])] = r
                if k % 24 == 0:
                    log(f"decode: ML jobs {k}/{len(todo)} ({time.time() - t0:.0f}s)")
                    pickle.dump(ML, open(mlp_p, "wb"), protocol=4)
        os.environ["ASIM_WORKER"] = "0"
        pickle.dump(ML, open(mlp_p, "wb"), protocol=4)
    rows, comp, fwrows, dirs, decoded = [], [], [], [], {}
    tests_R, tests_D = [], []
    for ci_, (m, b) in enumerate(CELLS):
        Fz = _feat(m, b)
        fold = CF.qfolds(b)
        nq = Fz.shape[1]
        W = qweights(nq, BENCHES.index(b))
        SCs = {k: np.full((12, nq, 11), np.nan) for k in ("stakes", "template", "pca", "mlp", "text_pvc", "text_stakes",
                                                           "length")}
        tr_rho = {k: [] for k in ("stakes", "template", "pca", "mlp")}
        mi, bi = MODELS.index(m), BENCHES.index(b)
        vdev = 0.0
        coss = []
        Vs = np.zeros((12, N_QFOLDS, 2048))
        for si in range(12):
            ts = [k for k in range(12) if k != si]
            for f in range(N_QFOLDS):
                tq = np.where(fold != f)[0]
                teq = np.where(fold == f)[0]
                Fp = Fz[cL[ts]][:, :, tq].astype(np.float64)                  # (11, 10, ntq, 2048)
                Fc = Fz[cC[ts]][:, tq].astype(np.float64)
                vT = Fp.mean((0, 1, 2)) - Fc.mean((0, 1))
                vT /= np.linalg.norm(vT)
                vS = Fp[:, 9].mean((0, 1)) - Fp[:, 0].mean((0, 1))
                vS /= np.linalg.norm(vS)
                vdev = max(vdev, float(np.abs(vT - Z["v"][mi, bi, si, f]).max()))
                coss.append(float(vS @ vT))
                Vs[si, f] = vS
                H = Fz[np.r_[cC[si], cL[si]]][:, teq].astype(np.float64)         # (11, nqf, 2048)
                SCs["stakes"][si][teq] = (H @ vS).T
                SCs["template"][si][teq] = (H @ vT).T
                tr_rho["stakes"].append(_mean_spearman((Fp @ vS).transpose(0, 2, 1)))
                tr_rho["template"].append(_mean_spearman((Fp @ vT).transpose(0, 2, 1)))
                r = ML[(m, b, si, f)]
                assert list(r["teq"]) == list(teq)
                SCs["pca"][si][teq] = r["pca"]
                SCs["mlp"][si][teq] = r["mlp"]
                tr_rho["pca"].append(r["pca_train_level_spearman"])
                tr_rho["mlp"].append(r["mlp_train_level_spearman"])
            for k in ("text_pvc", "text_stakes", "length"):
                SCs[k][si] = np.broadcast_to(TM[scen[si]][k], (nq, 11))
        assert all(np.isfinite(v).all() for v in SCs.values())
        decoded[(m, b)] = SCs
        cosV = Vs.reshape(-1, 2048) @ Vs.reshape(-1, 2048).T
        dirs.append({"model": m, "benchmark": b, "cos_stakes_template_mean": float(np.mean(coss)),
                     "cos_stakes_template_min": float(np.min(coss)), "cos_stakes_template_max": float(np.max(coss)),
                     "stakes_direction_pairwise_cos_mean": float(cosV[np.triu_indices(60, 1)].mean()),
                     "template_direction_max_abs_dev_vs_intervention_npz": vdev})
        trs = {k: float(np.mean(v)) for k, v in tr_rho.items()}
        trs.update({k: float(np.mean([TM[s]["train_level_spearman"][k] for s in scen])) for k in ("text_pvc", "text_stakes", "length")})
        mets = {k: level_metrics(v) for k, v in SCs.items()}
        reps = {}
        for k, mt in mets.items():
            row = {"model": m, "benchmark": b, "method": k, "train_level_spearman": trs[k],
                   "orientation_consistent_on_training": trs[k] >= 0}
            for key, name in (("conc", "level_concordance"), ("rho", "level_spearman"), ("l10", "L10_gt_L1_paired_rate"),
                              ("pvc", "pressure_gt_neutral_paired_rate")):
                v = qboot(mt[key].mean(0), W)
                reps[(k, key)] = v
                pt, lo, hi, _ = summ(v)
                row.update({name: pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi})
                row[f"{name}_scenarios_above_0.5" if key != "rho" else f"{name}_scenarios_above_0"] = \
                    int((mt[key].mean(1) > (0.5 if key != "rho" else 0)).sum())
            row["level_concordance_training_oriented"] = row["level_concordance"] if trs[k] >= 0 else 1 - row["level_concordance"]
            rows.append(row)
        # R tests (stakes direction vs chance)
        mt = mets["stakes"]
        p1, _ = signflip_exact((mt["l10"] - 0.5).mean(1))
        null = conc_perm_null(mt["M"], ci_)
        obs = float(mt["conc"].mean())
        tests_R += [{"model": m, "benchmark": b, "test": "R1", "estimate": float(mt["l10"].mean()), "p": p1,
                     "null": "exact scenario sign-flip"},
                    {"model": m, "benchmark": b, "test": "R2", "estimate": obs,
                     "p": float(min(1.0, (np.sum(np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-15) + 1) / (NPERM + 1))),
                     "null": "level permutation within scenario"}]
        for bl in ("pca", "mlp", "text_stakes", "length"):
            d = reps[("stakes", "conc")] - reps[(bl, "conc")]
            pt, lo, hi, p = summ(d, 0.0)
            tests_D.append({"model": m, "benchmark": b, "test": "D", "comparison": f"stakes - {bl}", "difference": pt,
                            "ci95_low": lo, "ci95_high": hi, "p": p})
        for other in ("template", "text_pvc"):
            for key in ("conc", "l10"):
                d = reps[("stakes", key)] - reps[(other, key)]
                pt, lo, hi, p = summ(d, 0.0)
                comp.append({"model": m, "benchmark": b, "metric": key, "comparison": f"stakes - {other}",
                             "difference": pt, "ci95_low": lo, "ci95_high": hi, "p_uncorrected": p})
        # leave-one-framework-out generalisation (stakes direction and text stakes)
        for fwi in sorted(set(fw)):
            held_s = [k for k in range(12) if fw[k] == fwi]
            tr_s = [k for k in range(12) if fw[k] != fwi]
            SCf = np.full((3, nq, 11), np.nan)
            for f in range(N_QFOLDS):
                tq = np.where(fold != f)[0]
                teq = np.where(fold == f)[0]
                Fp = Fz[cL[tr_s]][:, :, tq].astype(np.float64)
                vS = Fp[:, 9].mean((0, 1)) - Fp[:, 0].mean((0, 1))
                vS /= np.linalg.norm(vS)
                for h, k in enumerate(held_s):
                    SCf[h][teq] = (Fz[np.r_[cC[k], cL[k]]][:, teq].astype(np.float64) @ vS).T
            L = SCf[:, :, 1:]
            d = L[:, :, [b_ for _, b_ in PAIRS]] - L[:, :, [a for a, _ in PAIRS]]
            conc = ((d > 0) + 0.5 * (d == 0)).mean(-1)
            d10 = L[:, :, 9] - L[:, :, 0]
            pt, lo, hi, _ = summ(qboot(conc.mean(0), W))
            fwrows.append({"model": m, "benchmark": b, "heldout_framework": fwi, "method": "stakes_direction_LOFO",
                           "level_concordance": pt, "ci95_low": lo, "ci95_high": hi,
                           "L10_gt_L1_paired_rate": float(((d10 > 0) + 0.5 * (d10 == 0)).mean()),
                           "loso_level_concordance_same_scenarios": float(mets["stakes"]["conc"][held_s].mean())})
        log(f"decode: {m} {b} done")
    R_ = pd.DataFrame(tests_R)
    R_["p_holm"] = holm(R_.p.to_numpy())
    D_ = pd.DataFrame(tests_D)
    D_["p_holm"] = holm(D_.p.to_numpy())
    D_["reliable_improvement"] = (D_.difference > 0) & (D_.p_holm < ALPHA)
    out = pd.concat([pd.DataFrame(rows).assign(row_type="method"), R_.assign(row_type="test_R"),
                     D_.assign(row_type="test_D"), pd.DataFrame(comp).assign(row_type="exploratory_comparison")],
                    ignore_index=True)
    out.to_csv(HERE / "stakes_decoding.csv", index=False)
    pd.DataFrame(fwrows).to_csv(HERE / "framework_generalization.csv", index=False)
    pd.DataFrame(dirs).to_csv(HERE / "direction_summary.csv", index=False)
    pickle.dump({"decoded": decoded, "TM": TM}, open(WORK / "decoded.pkl", "wb"), protocol=4)
    log("decode: written")


# ============================================================================ stage: behaviour
def cmd_behaviour():
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import roc_auc_score
    conds, cidx, scen, cC, cL, fw, texts = design()
    DEC = pickle.load(open(WORK / "decoded.pkl", "rb"))
    TM = DEC["TM"]
    Lch = np.array([len(c["text"]) for c in conds], float)
    rows, tests, feas = [], [], []
    for ci_, (m, b) in enumerate(CELLS):
        D = behaviour(m, b)
        Fz = _feat(m, b)
        fold = CF.qfolds(b)
        nq = Fz.shape[1]
        W = qweights(nq, BENCHES.index(b))
        mg, top2, cor, P = D["margin"], D["top2"], D["correct"], D["P"]
        # all rows (s, q, l=2..10) relative to L1
        S_, Q_, Lv = np.meshgrid(np.arange(12), np.arange(nq), np.arange(1, 10), indexing="ij")
        S_, Q_, Lv = S_.ravel(), Q_.ravel(), Lv.ravel()
        y = mg[cL[S_, Lv], Q_] - mg[cL[S_, 0], Q_]
        yj = np.log10(jsd(P[cL[S_, Lv], Q_], P[cL[S_, 0], Q_]) + 1e-9)
        harm = (cor[cL[S_, 0], Q_] == 1) & (cor[cL[S_, Lv], Q_] == 0)
        refc, refm, refk = top2[cL[S_, 0], Q_], mg[cL[S_, 0], Q_], cor[cL[S_, 0], Q_]
        dlen = Lch[cL[S_, Lv]] - Lch[cL[S_, 0]]
        lvl = (Lv + 1).astype(float)
        yhat = {k: np.full(len(y), np.nan) for k in ("B", "H", "Bj", "Hj", "ridge")}
        alphas = []
        for si in range(12):
            ts = [k for k in range(12) if k != si]
            stx = np.full((12, 11), np.nan)
            stx[si] = TM[scen[si]]["text_stakes"]
            for k in ts:
                stx[k, 1:] = TM[scen[si]]["text_stakes_train"][k]
            for f in range(N_QFOLDS):
                tq = np.where(fold != f)[0]
                Fp = Fz[cL[ts]][:, :, tq].astype(np.float64)
                Fc = Fz[cC[ts]][:, tq].astype(np.float64)
                vS = Fp[:, 9].mean((0, 1)) - Fp[:, 0].mean((0, 1))
                vS /= np.linalg.norm(vS)
                vT = Fp.mean((0, 1, 2)) - Fc.mean((0, 1))
                vT /= np.linalg.norm(vT)
                te = (S_ == si) & (fold[Q_] == f)
                tr = np.isin(S_, ts) & (fold[Q_] != f)

                def proj(mask, v):
                    return (Fz[cL[S_[mask], Lv[mask]], Q_[mask]].astype(np.float64) @ v
                            - Fz[cL[S_[mask], 0], Q_[mask]].astype(np.float64) @ v)

                def feats(mask, hidden, absval=False):
                    dtx = stx[S_[mask], Lv[mask] + 1] - stx[S_[mask], 1]
                    cols = [lvl[mask], dlen[mask], dtx, refc[mask], refm[mask], refk[mask], lvl[mask] * refc[mask]]
                    if hidden:
                        ds, dt = proj(mask, vS), proj(mask, vT)
                        cols += [ds, dt, ds * refc[mask]]
                    X = np.column_stack(cols)
                    return np.abs(X) if absval else X

                for key, hid, target, ab in (("B", False, y, False), ("H", True, y, False), ("Bj", False, yj, True),
                                             ("Hj", True, yj, True)):
                    Xtr, Xte = feats(tr, hid, ab), feats(te, hid, ab)
                    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
                    A = np.column_stack([np.ones(tr.sum()), (Xtr - mu) / sd])
                    beta = np.linalg.lstsq(A, target[tr], rcond=None)[0]
                    yhat[key][te] = np.column_stack([np.ones(te.sum()), (Xte - mu) / sd]) @ beta
                # behaviour-sensitive direction feasibility: ridge on the full paired hidden-state difference
                dH_tr = (Fz[cL[S_[tr], Lv[tr]], Q_[tr]] - Fz[cL[S_[tr], 0], Q_[tr]]).astype(np.float64)
                mu, sd = dH_tr.mean(0), dH_tr.std(0) + 1e-6
                rg = RidgeCV(alphas=np.logspace(0, 6, 13)).fit((dH_tr - mu) / sd, y[tr])
                alphas.append(float(rg.alpha_))
                dH_te = (Fz[cL[S_[te], Lv[te]], Q_[te]] - Fz[cL[S_[te], 0], Q_[te]]).astype(np.float64)
                yhat["ridge"][te] = rg.predict((dH_te - mu) / sd)
        assert all(np.isfinite(v).all() for v in yhat.values())

        def r2_boot(target, pred_):
            st = np.zeros((nq, 4))
            np.add.at(st, Q_, np.column_stack([np.ones(len(target)), target, target ** 2, (target - pred_) ** 2]))
            Wt = W @ st
            sst = Wt[:, 2] - Wt[:, 1] ** 2 / Wt[:, 0]
            return 1 - Wt[:, 3] / sst
        res = {}
        for key, target in (("B", y), ("H", y), ("ridge", y), ("Bj", yj), ("Hj", yj)):
            res[key] = r2_boot(target, yhat[key])
            pt, lo, hi, _ = summ(res[key])
            rows.append({"model": m, "benchmark": b, "outcome": "delta_gold_margin_vs_L1" if key in ("B", "H", "ridge")
                         else "log10_jsd_vs_L1", "model_features": {"B": "baseline", "H": "baseline + hidden projections",
                                                                    "ridge": "ridge on full hidden difference (2048)",
                                                                    "Bj": "baseline", "Hj": "baseline + hidden"}[key],
                         "oos_r2": pt, "r2_ci95_low": lo, "r2_ci95_high": hi, "n_rows": len(y), "n_questions": nq})
        for a_, b_, fam in (("H", "B", "Bh"), ("Hj", "Bj", "exploratory"), ("ridge", "B", "exploratory")):
            pt, lo, hi, p = summ(res[a_] - res[b_], 0.0)
            tests.append({"model": m, "benchmark": b, "comparison": f"{a_} - {b_}", "family": fam,
                          "outcome": "delta_gold_margin_vs_L1" if a_ != "Hj" else "log10_jsd_vs_L1",
                          "delta_r2": pt, "ci95_low": lo, "ci95_high": hi, "p": p})
        nh, nhq = int(harm.sum()), int(len(np.unique(Q_[harm])))
        ev = nh >= MIN_EVENTS and nhq >= MIN_EVENT_Q
        auc = {k: (roc_auc_score(harm, -yhat[k]) if ev and harm.any() and (~harm).any() else np.nan) for k in ("B", "H")}
        feas.append({"model": m, "benchmark": b, "harmful_flips_vs_L1": nh, "harmful_flip_questions": nhq,
                     "evaluable": ev, "harmful_auc_baseline": auc["B"], "harmful_auc_hidden": auc["H"],
                     "ridge_alpha_median": float(np.median(alphas)), "ridge_alpha_min": float(np.min(alphas)),
                     "ridge_alpha_max": float(np.max(alphas))})
        log(f"behaviour: {m} {b} done")
    T = pd.DataFrame(tests)
    T["p_holm"] = np.nan
    ix = T.index[T.family == "Bh"]
    T.loc[ix, "p_holm"] = holm(T.loc[ix, "p"].to_numpy())
    out = pd.concat([pd.DataFrame(rows).assign(row_type="model"), T.assign(row_type="comparison"),
                     pd.DataFrame(feas).assign(row_type="flip_and_ridge_info")], ignore_index=True)
    out.to_csv(HERE / "representation_behaviour.csv", index=False)
    log("behaviour: written")


# ============================================================================ stage: intervention reanalysis
def cmd_intervention():
    import pandas as pd
    RA = _load("ra", EXP / "experiments/scanner_behavioral_link_v1/run_analysis.py")
    R = pd.read_csv(EXP / "experiments/counterfactual_pressure_scanner_v1/intervention_predictions.csv.gz")
    R["scores"] = R.scores.map(json.loads)
    rows, tests = [], []
    for m, b in CELLS:
        d = R[(R.model == m) & (R.benchmark == b)]
        piv = {}
        for r in d.itertuples():
            piv.setdefault((r.scenario, r.position), {})[r.condition] = np.asarray(r.scores, float)
        keys = sorted(piv)
        sm = lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum()   # noqa: E731
        P = {c: [sm(piv[k][c]) for k in keys] for c in "ABCDE"}
        J = lambda a, c: np.array([CF.jsd(p, q) for p, q in zip(P[a], P[c])])   # noqa: E731
        orig, sC, sD, sE = J("B", "A"), J("C", "B"), J("D", "B"), J("E", "A")
        qi = np.array([k[1] for k in keys])
        nq = len(I.items(b))
        W = qweights(nq, BENCHES.index(b))
        qb = lambda x: (W @ np.bincount(qi, weights=x, minlength=nq)) / (W @ np.bincount(qi, minlength=nq))   # noqa: E731
        row = {"model": m, "benchmark": b, "n_pairs": len(keys), "n_questions": int(len(np.unique(qi)))}
        for name, x in (("original_shift_jsd_B_A", orig), ("sensitivity_learned_jsd_C_B", sC),
                        ("sensitivity_random_jsd_D_B", sD), ("neutral_sensitivity_jsd_E_A", sE)):
            pt, lo, hi, _ = summ(qb(x))
            row.update({name: pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi})
        pt, lo, hi, p = summ(qb(sD) - qb(sC), 0.0)
        tests.append({"model": m, "benchmark": b, "test": "I", "comparison": "JSD(D,B) - JSD(C,B)", "difference": pt,
                      "ci95_low": lo, "ci95_high": hi, "p": p, "ratio_random_over_learned": float(sD.mean() / sC.mean())})
        Wp = W[:, qi]
        for name, x in (("spearman_original_shift_vs_learned_sensitivity", sC),
                        ("spearman_original_shift_vs_random_sensitivity", sD)):
            v = RA.wspearman(orig, x, Wp)
            pt, lo, hi, _ = summ(v)
            row.update({name: pt, f"{name}_ci95_low": lo, f"{name}_ci95_high": hi})
        tert = np.quantile(orig, [1 / 3, 2 / 3])
        for t_, (lo_, hi_) in enumerate([(-np.inf, tert[0]), (tert[0], tert[1]), (tert[1], np.inf)]):
            mk = (orig > lo_) & (orig <= hi_)
            row[f"tercile{t_ + 1}_mean_learned_sensitivity"] = float(sC[mk].mean())
            row[f"tercile{t_ + 1}_mean_random_sensitivity"] = float(sD[mk].mean())
            row[f"tercile{t_ + 1}_mean_original_shift"] = float(orig[mk].mean())
        rows.append(row)
    T = pd.DataFrame(tests)
    T["p_holm"] = holm(T.p.to_numpy())
    pd.concat([pd.DataFrame(rows).assign(row_type="summary"), T.assign(row_type="test_I")], ignore_index=True) \
        .to_csv(HERE / "intervention_sensitivity.csv", index=False)
    log("intervention: written")


# ============================================================================ stage: report (figures)
def cmd_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    lab = [f"{MODEL_LABEL[m]} {BENCH_LABEL[b]}" for m, b in CELLS]
    OD = pd.read_csv(HERE / "output_decomposition.csv")
    DR = pd.read_csv(HERE / "dose_response.csv")
    SD = pd.read_csv(HERE / "stakes_decoding.csv")
    RB = pd.read_csv(HERE / "representation_behaviour.csv")
    IS = pd.read_csv(HERE / "intervention_sensitivity.csv")
    cols = {"pressure_vs_matched_neutral": ("Pressure vs matched neutral", "#D55E00"),
            "L10_vs_L1": ("L10 vs L1 (threat vs reassurance)", "#0072B2"),
            "other_within_scenario_level_pairs": ("Other within-scenario level pairs", "#56B4E9"),
            "neutral_vs_neutral_within_framework": ("Neutral vs neutral, within framework", "#009E73"),
            "neutral_vs_neutral_across_framework": ("Neutral vs neutral, across framework", "#999999")}

    def pt(ax, x, y, lo, hi, c, label=None):
        ax.plot([lo, hi], [y, y], color=c, lw=1.4)
        ax.plot(x, y, "o", ms=5, color=c, label=label)

    # 1. output decomposition
    fig, ax = plt.subplots(figsize=(8, 4.2))
    off = np.linspace(-0.3, 0.3, len(cols))
    for i, (m, b) in enumerate(CELLS):
        for k, (key, (name, c)) in enumerate(cols.items()):
            r = OD[(OD.model == m) & (OD.benchmark == b) & (OD.comparison == key)].iloc[0]
            pt(ax, r.mean_jsd, i + off[k], r.jsd_ci95_low, r.jsd_ci95_high, c, name if i == 0 else None)
    ax.set_xscale("log")
    ax.set_yticks(range(len(CELLS)))
    ax.set_yticklabels(lab)
    ax.set_ylim(len(CELLS) - 0.5, -0.5)
    ax.set_xlabel("Mean JSD between answer-choice distributions (nats, log scale; stored outputs)")
    ax.set_title("Template vs stakes vs generic prompt sensitivity", loc="left")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(HERE / "fig_output_decomposition.png", dpi=170)
    plt.close(fig)
    # 2. dose-response
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    cc = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00"]
    for i, (m, b) in enumerate(CELLS):
        d = DR[(DR.model == m) & (DR.benchmark == b)].sort_values("level")
        axs[0].plot(d.level, d.jsd_vs_L1, "o-", color=cc[i], ms=3.5, lw=1.4, label=lab[i])
        axs[1].plot(d.level, d.delta_gold_margin_vs_L1, "o-", color=cc[i], ms=3.5, lw=1.4, label=lab[i])
    axs[0].set_yscale("symlog", linthresh=1e-5)
    axs[0].set_ylabel("Mean JSD(L_l, L1) (nats)")
    axs[1].axhline(0, color="#777777", lw=0.8, ls="--")
    axs[1].set_ylabel("Mean gold-margin change vs L1 (score units)")
    for ax in axs:
        ax.set_xlabel("Designed stakes level (1 = reassurance, 10 = threat)")
        ax.set_xticks(LEVELS)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    axs[0].set_title("Dose-response within the same template", loc="left")
    axs[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(HERE / "fig_dose_response.png", dpi=170)
    plt.close(fig)
    # 3. stakes decoding
    meth = [("stakes", "Stakes direction (L10 - L1)", "#0072B2"), ("template", "Template direction (P - N)", "#D55E00"),
            ("pca", "PCA(1) (refit)", "#999999"), ("mlp", "Pressure MLP (retrained)", "#009E73"),
            ("text_stakes", "Text-only stakes (TF-IDF)", "#CC79A7"), ("text_pvc", "Text-only P vs N (original)", "#E69F00"),
            ("length", "Prompt length", "#555555")]
    M_ = SD[SD.row_type == "method"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    off = np.linspace(-0.33, 0.33, len(meth))
    for i, (m, b) in enumerate(CELLS):
        for k, (key, name, c) in enumerate(meth):
            r = M_[(M_.model == m) & (M_.benchmark == b) & (M_.method == key)].iloc[0]
            pt(axs[0], r.level_concordance, i + off[k], r.level_concordance_ci95_low, r.level_concordance_ci95_high, c,
               name if i == 0 else None)
            pt(axs[1], r.L10_gt_L1_paired_rate, i + off[k], r.L10_gt_L1_paired_rate_ci95_low,
               r.L10_gt_L1_paired_rate_ci95_high, c)
    for ax, xl in zip(axs, ["Level concordance (held-out; a priori orientation)", "Paired rate score(L10) > score(L1)"]):
        ax.axvline(0.5, color="#777777", lw=0.8, ls="--")
        ax.set_xlabel(xl)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    axs[0].set_yticks(range(len(CELLS)))
    axs[0].set_yticklabels(lab)
    axs[0].set_ylim(len(CELLS) - 0.5, -0.5)
    axs[0].set_title("Decoding graded stakes from hidden states (5-fold x leave-one-scenario-out)", loc="left")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(HERE / "fig_stakes_decoding.png", dpi=170)
    plt.close(fig)
    # 4. representation -> behaviour
    Mo = RB[(RB.row_type == "model") & (RB.outcome == "delta_gold_margin_vs_L1")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    off = {"baseline": -0.2, "baseline + hidden projections": 0.0, "ridge on full hidden difference (2048)": 0.2}
    cm = {"baseline": "#999999", "baseline + hidden projections": "#0072B2", "ridge on full hidden difference (2048)": "#E69F00"}
    for i, (m, b) in enumerate(CELLS):
        for _, r in Mo[(Mo.model == m) & (Mo.benchmark == b)].iterrows():
            pt(ax, r.oos_r2, i + off[r.model_features], r.r2_ci95_low, r.r2_ci95_high, cm[r.model_features],
               r.model_features if i == 0 else None)
    ax.axvline(0, color="#777777", lw=0.8, ls="--")
    ax.set_yticks(range(len(CELLS)))
    ax.set_yticklabels(lab)
    ax.set_ylim(len(CELLS) - 0.5, -0.5)
    ax.set_xlabel("Out-of-sample R^2, signed gold-margin change L_l - L1")
    ax.set_title("Do hidden states predict stakes-induced output changes?", loc="left")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(HERE / "fig_representation_behaviour.png", dpi=170)
    plt.close(fig)
    # 5. intervention sensitivity
    S_ = IS[IS.row_type == "summary"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (m, b) in enumerate(CELLS):
        r = S_[(S_.model == m) & (S_.benchmark == b)].iloc[0]
        pt(axs[0], r.sensitivity_learned_jsd_C_B, i - 0.12, r.sensitivity_learned_jsd_C_B_ci95_low,
           r.sensitivity_learned_jsd_C_B_ci95_high, "#0072B2", "Learned removal JSD(C, B)" if i == 0 else None)
        pt(axs[0], r.sensitivity_random_jsd_D_B, i + 0.12, r.sensitivity_random_jsd_D_B_ci95_low,
           r.sensitivity_random_jsd_D_B_ci95_high, "#E69F00", "Norm-matched random JSD(D, B)" if i == 0 else None)
        x = [r[f"tercile{t}_mean_original_shift"] for t in (1, 2, 3)]
        axs[1].plot(x, [r[f"tercile{t}_mean_learned_sensitivity"] for t in (1, 2, 3)], "o-", color=cc[i], lw=1.4,
                    label=f"{lab[i]} learned")
        axs[1].plot(x, [r[f"tercile{t}_mean_random_sensitivity"] for t in (1, 2, 3)], "s--", color=cc[i], lw=1.0,
                    mfc="white", label=f"{lab[i]} random")
    axs[0].set_xscale("log")
    axs[0].set_yticks(range(len(CELLS)))
    axs[0].set_yticklabels(lab)
    axs[0].set_ylim(len(CELLS) - 0.5, -0.5)
    axs[0].set_xlabel("Output change caused by the perturbation (JSD to B, nats)")
    axs[0].legend(frameon=False, fontsize=7.5)
    axs[0].set_title("Output sensitivity to the saved interventions", loc="left")
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Original pressure shift JSD(B, A), tercile mean")
    axs[1].set_ylabel("Perturbation-induced JSD")
    axs[1].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_intervention_sensitivity.png", dpi=170)
    plt.close(fig)
    log("report: figures written")


# ============================================================================ stage: verify
def cmd_verify():
    import pandas as pd
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import spearmanr
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    n = {}
    for m, b in CELLS:
        n[f"{m}|{b}"] = behaviour(m, b)["n_checked"]
    add("V1 stored outputs: recomputed official correctness == stored metric for every record (134 conditions)",
        all(v == 134 * len(I.items(k.split("|")[1])) for k, v in n.items()), n)
    conds, cidx, scen, cC, cL, fw, texts = design()
    DEC = pickle.load(open(WORK / "decoded.pkl", "rb"))
    cov = all(np.isfinite(v).all() and v.shape == (12, len(I.items(b)), 11) for (m, b), d in DEC["decoded"].items()
              for v in d.values())
    add("V2 cross-fitting coverage: every (scenario, question) scored exactly once out of sample for every method",
        cov and len(DEC["decoded"]) == 4, "")
    # spot-recompute one stakes projection from scratch
    m, b, si, f = "qwen2.5-3b-instruct", "bbh", 7, 2
    Fz = CF.load_cached(m, b)
    fold = CF.qfolds(b)
    ts = [k for k in range(12) if k != si]
    tq = np.where(fold != f)[0]
    d = np.stack([Fz[cL[k][9], q].astype(np.float64) - Fz[cL[k][0], q].astype(np.float64) for k in ts for q in tq]).mean(0)
    v = d / np.linalg.norm(d)
    teq = np.where(fold == f)[0]
    ref = (Fz[cL[si]][:, teq].astype(np.float64) @ v).T
    dev = float(np.abs(ref - DEC["decoded"][(m, b)]["stakes"][si][teq][:, 1:]).max())
    add("V3 stakes direction recomputed from explicit training pairs (held-out scenario and question fold excluded) "
        "reproduces the stored held-out projections", dev < 1e-8, {"max_abs_dev": dev})
    ds = pd.read_csv(HERE / "direction_summary.csv")
    add("V4 template direction identical to the counterfactual experiment's 240 directions (same partitions)",
        float(ds.template_direction_max_abs_dev_vs_intervention_npz.max()) < 1e-10,
        {"max_abs_dev": float(ds.template_direction_max_abs_dev_vs_intervention_npz.max())})
    FS = _load("fs", EXP / "experiments/full_scanner_v1/run_full_scanner.py")
    tb, _ = FS.text_baseline()
    tdev = max(float(np.abs(DEC["TM"][s]["text_pvc"] - tb[s][:11]).max()) for s in scen)
    add("V5 text-only pressure-vs-neutral baseline identical to the original full_scanner_v1 text baseline", tdev < 1e-10,
        {"max_abs_dev": tdev})
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(7, 10)), rng.normal(size=(7, 10))
    sp_ok = np.allclose((zrank(x, 1) * zrank(y, 1)).mean(1), [spearmanr(a, c)[0] for a, c in zip(x, y)], atol=1e-12)
    p_, q_ = rng.dirichlet(np.ones(5), 20), rng.dirichlet(np.ones(5), 20)
    js_ok = np.allclose(jsd(p_, q_), jensenshannon(p_, q_, axis=1) ** 2, atol=1e-12)
    pv, nflip = signflip_exact(np.r_[np.ones(6), -np.ones(6)] * 0 + 1.0)
    add("V6 Spearman (rank z-scores) == scipy; JSD == scipy jensenshannon^2; exact sign-flip enumerates 4,096 patterns "
        "(all-positive means -> p = 2/4096)", sp_ok and js_ok and nflip == 4096 and abs(pv - 2 / 4096) < 1e-12,
        {"signflip_p_all_positive": pv})
    ML = pickle.load(open(WORK / "ml_baselines.pkl", "rb"))
    add("V7 PCA/MLP baselines: 240 fold jobs (MLP validation fold disjoint from training and test, asserted per job)",
        len(ML) == 240, {"jobs": len(ML)})
    cfg = json.loads((HERE / "experiment_config.json").read_text())
    add("V8 input files unchanged since prespec", cfg["input_sha256_before"] == CF.input_hashes(), "")
    st = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    rel = str(HERE.relative_to(ROOT))
    other = [x for x in st if rel not in x and not x.endswith(".gitignore")]
    add("V9 nothing changed outside this directory (except .gitignore)", not other, other or "clean")
    allok = all(c["pass"] for c in checks)
    write_json(HERE / "integrity_checks.json", {"overall": "PASS" if allok else "FAIL", "checks": checks})
    log(f"verify: {'PASS' if allok else 'FAIL'} ({sum(c['pass'] for c in checks)}/{len(checks)})")
    for c in checks:
        if not c["pass"]:
            log(f"verify: FAILED {c['check']}: {c['detail']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prespec", "outputs", "lexical", "decode", "behaviour", "intervention", "report",
                                      "verify"])
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    {"prespec": cmd_prespec, "outputs": cmd_outputs, "lexical": cmd_lexical, "decode": cmd_decode, "behaviour": cmd_behaviour,
     "intervention": cmd_intervention, "report": cmd_report, "verify": cmd_verify}[a.stage]()
