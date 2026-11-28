"""Tier-2 analyses from the per-flow outputs: one pass per scenario x repeat (resumable, parallel by worker index).

For each scenario and repeat it reads 06_Experiments/revision/perflow/<sid>/rep<r>.npz and writes
13_Results/revision/tier2/<sid>/rep<r>.pkl, a dict of DataFrames:
  curves   per learner and size: balanced errors recomputed on subsets of the evaluation flows
           be_tgt_eval      target error on the evaluation part (label-blind 70% of D_T)                     [F1]
           be_val_h1/_h2    source-validation error on two class-stratified halves of D_S^val                  [E]
           be_val_L512/1024/2048  source-validation error on class-balanced subsamples of (L-256)/2 per class   [D3]
           be_val_nd3/_nd2, be_tgt_nd3/_nd2  errors after removing flows with a near-duplicate in the training pool
                            (distance < 1e-3 / 1e-2 in the standardised signed-log space)                     [J]
           be_tgt_common    target error at common sub-type composition (CICIDS2017 temporal only)             [I3]
  signals  label-free scores with U_T drawn uniformly at random (no labels) from the scoring part (30% of D_T),
           and with target mixtures of fixed attack share (1%, 5%, source share, 60%) from the scoring part  [F1, F2]
           plus the black-box shift diagnostics (TPR, FPR of the pilot random forest, unclipped estimate)    [F3]
  oppoint  per learner at its largest size: target TPR at 1% target FPR, McClish standardised partial AUC at
           FPR <= 1% and 5%, TPR and FPR at the source-calibrated 1%-FPR threshold                             [K]
  recal    temporal and variant scenarios: threshold recalibration with m labelled target flows per class drawn from
           the evaluation part, evaluated on the remaining evaluation flows (20 draws per m)                   [L1]
  integrity  per class: index overlap between pools; exact copies (identical final feature vectors) and
           near-duplicates between the training pool and the validation / target sets                       [J, 3.6]
Seeds: every random choice uses numpy default_rng([2026, tag, crc32(sid), rep]); the scoring part is chosen without
looking at labels.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
import zlib

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import pairwise_distances_argmin_min, roc_auc_score  # noqa: E402

from lcurve import tasks as T  # noqa: E402
from lcurve.curves import phi  # noqa: E402
from shiftfc import scenarios, signals as SG  # noqa: E402

sklearn.set_config(working_memory=128)
S = scenarios.S
ROOT = os.path.dirname(os.path.dirname(HERE))
PERFLOW = os.path.join(ROOT, "06_Experiments", "revision", "perflow")
OUT = os.path.join(ROOT, "13_Results", "revision", "tier2")
SCORE_FRAC = 0.30
UT_MAX = 1500
SHARES = (0.01, 0.05, "src", 0.60)
M_RECAL = (5, 10, 25, 50, 100)
EPS = S["eps"]


def rng_for(tag, sid, rep):
    return np.random.default_rng([2026, tag, zlib.crc32(sid.encode()) % (2 ** 31), rep])


def be(pb, pa, wb=None, wa=None, thr=0.5):
    fpr = float((pb > thr).mean()) if wb is None else float(np.average(pb > thr, weights=wb))
    fnr = float((pa <= thr).mean()) if wa is None else float(np.average(pa <= thr, weights=wa))
    return 0.5 * (fpr + fnr)


def nn_dist(Zq, Zref):
    if len(Zq) == 0:
        return np.zeros(0)
    _, d = pairwise_distances_argmin_min(Zq, Zref, metric="euclidean")
    return d


def best_threshold(pb, pa):
    """Threshold minimising balanced error on a calibration sample (predict attack if p > t)."""
    cand = np.unique(np.r_[pb, pa, -np.inf])
    fpr = np.array([(pb > t).mean() for t in cand])
    fnr = np.array([(pa <= t).mean() for t in cand])
    b_ = 0.5 * (fpr + fnr)
    best = np.flatnonzero(b_ == b_.min())
    return cand[best[len(best) // 2]]


def signals_given(Ztr, ytr, Zva_a, Zva_b, uts, m_a, m_b, seed):
    """As shiftfc.signals.compute, but the target samples are supplied (dict tag -> Ut). Same pilot models and U_S."""
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rf = RandomForestClassifier(200, n_jobs=1, random_state=seed).fit(Ztr, ytr)
        hgb = HistGradientBoostingClassifier(min_samples_leaf=min(20, max(1, len(ytr) // 20)), early_stopping=False,
                                             random_state=seed).fit(Ztr, ytr)
    Us = SG.mixture(rng, Zva_a, Zva_b, m_a, m_b)
    tpr = float(rf.predict(Zva_a).mean()); fpr = float(rf.predict(Zva_b).mean())
    pi_s = m_a / (m_a + m_b)
    rows = []
    for tag, (Ut, true_share) in uts.items():
        o = dict(sample=tag, n_ut=len(Ut), true_attack_share=true_share, rf_tpr_val=tpr, rf_fpr_val=fpr, pi_source=pi_s)
        o["c2st_auc"] = SG.c2st(Us, Ut, seed)
        r = float(rf.predict(Ut).mean())
        o["bbse_raw"] = (r - fpr) / (tpr - fpr) if tpr - fpr > 0 else np.nan
        pi_t = SG.bbse_prevalence(rf, Zva_a, Zva_b, Ut)
        o["pi_hat"] = pi_t
        if np.isfinite(pi_t):
            n_tot = m_a + m_b
            ma = int(round(pi_t * n_tot)); mb = n_tot - ma
            o["c2st_adj"] = SG.c2st(SG.mixture(rng, Zva_a, Zva_b, max(ma, 1), max(mb, 1)), Ut, seed)
        else:
            o["c2st_adj"] = o["c2st_auc"]
        o["ks_share"] = SG.ks_share(Us, Ut)
        o["disagree_delta"] = float((rf.predict(Ut) != hgb.predict(Ut)).mean()) - float(
            (rf.predict(Us) != hgb.predict(Us)).mean())
        o["conf_drop"] = float(rf.predict_proba(Us).max(1).mean() - rf.predict_proba(Ut).max(1).mean())
        rows.append(o)
    return rows


def run_job(sc, rep):
    sid = sc["sid"]
    z = np.load(os.path.join(PERFLOW, sid, f"rep{rep}.npz"))
    a_src, a_val, a_tgt = z["idx_a_src"], z["idx_a_val"], z["idx_a_tgt"]
    b_src, b_val, b_tgt = z["idx_b_src"], z["idx_b_val"], z["idx_b_tgt"]
    nvb, nva, ntb, nta = [int(x) for x in z["seg"]]
    c = np.cumsum([0, nvb, nva, ntb, nta])
    Xa, Xb = scenarios.arrays(sc)
    keys = sorted([k for k in z.files if k.startswith("p__")], key=lambda k: (k.split("__")[1], int(k.split("__")[2])))
    res = {}

    # ---------------- label-blind split of D_T (F1), evaluation part used by F1 / L1
    r_split = rng_for(1, sid, rep)
    perm = r_split.permutation(ntb + nta)
    n_score = int(round(SCORE_FRAC * (ntb + nta)))
    score_mask = np.zeros(ntb + nta, bool); score_mask[perm[:n_score]] = True
    sc_b, sc_a = score_mask[:ntb], score_mask[ntb:]
    ev_b, ev_a = ~sc_b, ~sc_a
    # ---------------- validation halves (E) and fixed-budget subsamples (D3)
    r_h = rng_for(2, sid, rep)
    pa_, pb_ = r_h.permutation(nva), r_h.permutation(nvb)
    h1a = np.zeros(nva, bool); h1a[pa_[: nva // 2]] = True
    h1b = np.zeros(nvb, bool); h1b[pb_[: nvb // 2]] = True
    r_d = rng_for(3, sid, rep)
    pa_d, pb_d = r_d.permutation(nva), r_d.permutation(nvb)
    sub = {}
    for L in (512, 1024, 2048):
        k = (L - 256) // 2
        sub[L] = (pb_d[:min(k, nvb)], pa_d[:min(k, nva)])
    # ---------------- near-duplicates (J) and exact copies, final feature set
    Ps_a, Ps_b = phi(Xa[a_src]), phi(Xb[b_src])
    ref = np.vstack([Ps_b, Ps_a])
    mu, sd = ref.mean(0), ref.std(0); sd[sd == 0] = 1
    ref = (ref - mu) / sd
    dva_b = nn_dist((phi(Xb[b_val]) - mu) / sd, ref); dva_a = nn_dist((phi(Xa[a_val]) - mu) / sd, ref)
    dt_b = nn_dist((phi(Xb[b_tgt]) - mu) / sd, ref); dt_a = nn_dist((phi(Xa[a_tgt]) - mu) / sd, ref)
    hA, hB = T.row_hash(Xa), T.row_hash(Xb)
    src_h = set(hA[a_src].tolist()) | set(hB[b_src].tolist())
    integ = []
    for lab, idx_s, idx_v, idx_t, H, dv, dt in (("attack", a_src, a_val, a_tgt, hA, dva_a, dt_a),
                                                ("benign", b_src, b_val, b_tgt, hB, dva_b, dt_b)):
        integ.append(dict(cls=lab, n_src=len(idx_s), n_val=len(idx_v), n_tgt=len(idx_t),
                          idx_overlap_src_val=len(np.intersect1d(idx_s, idx_v)),
                          idx_overlap_src_tgt=len(np.intersect1d(idx_s, idx_t)),
                          idx_overlap_val_tgt=len(np.intersect1d(idx_v, idx_t)),
                          exact_copy_val=int(np.isin(H[idx_v], list(src_h)).sum()),
                          exact_copy_tgt=int(np.isin(H[idx_t], list(src_h)).sum()),
                          nd3_val=int((dv < 1e-3).sum()), nd3_tgt=int((dt < 1e-3).sum()),
                          nd2_val=int((dv < 1e-2).sum()), nd2_tgt=int((dt < 1e-2).sum())))
    res["integrity"] = pd.DataFrame(integ)
    nd = {thr: ((dva_b >= thr), (dva_a >= thr), (dt_b >= thr), (dt_a >= thr)) for thr in (1e-3, 1e-2)}
    # ---------------- common sub-type weights (I3): CICIDS2017 temporal only
    w_common = None
    if sc["kind"] == "temporal" and sc["dataset"] == "cicids":
        v = scenarios.fine(sc["dataset"], sc["family"])
        src_sub = pd.Series(v[np.r_[a_src, a_val]]).value_counts(normalize=True)
        tgt_sub = pd.Series(v[a_tgt])
        common = [s for s in tgt_sub.unique() if s in src_sub.index]
        ps = src_sub[common] / src_sub[common].sum()
        pt = tgt_sub[tgt_sub.isin(common)].value_counts(normalize=True)
        w_common = np.array([ps[s] / pt[s] if s in common else 0.0 for s in tgt_sub.values])
    # ---------------- curves on subsets
    rows, oprows, recal = [], [], []
    learners = sorted(set(k.split("__")[1] for k in keys))
    nmax_L = {L: max(int(k.split("__")[2]) for k in keys if k.split("__")[1] == L) for L in learners}
    r_rc = rng_for(4, sid, rep)
    for k in keys:
        _, L, n = k.split("__"); n = int(n)
        p = z[k].astype(np.float64)
        pvb, pva, ptb, pta = p[c[0]:c[1]], p[c[1]:c[2]], p[c[2]:c[3]], p[c[3]:c[4]]
        r = dict(sid=sid, rep=rep, learner=L, n=n,
                 be_val=be(pvb, pva), be_tgt=be(ptb, pta),
                 be_tgt_eval=be(ptb[ev_b], pta[ev_a]),
                 be_val_h1=be(pvb[h1b], pva[h1a]), be_val_h2=be(pvb[~h1b], pva[~h1a]),
                 n_val_a_h1=int(h1a.sum()))
        for Lb, (ib, ia) in sub.items():
            r[f"be_val_L{Lb}"] = be(pvb[ib], pva[ia]); r[f"n_val_a_L{Lb}"] = len(ia)
        for thr, tag in ((1e-3, "nd3"), (1e-2, "nd2")):
            kb, ka, kt_b, kt_a = nd[thr]
            r[f"be_val_{tag}"] = be(pvb[kb], pva[ka]) if ka.any() and kb.any() else np.nan
            r[f"be_tgt_{tag}"] = be(ptb[kt_b], pta[kt_a]) if kt_a.any() and kt_b.any() else np.nan
        if w_common is not None and w_common.sum() > 0:
            r["be_tgt_common"] = be(ptb, pta, wa=w_common)
        rows.append(r)
        if n == nmax_L[L]:
            yt = np.r_[np.zeros(len(ptb)), np.ones(len(pta))]
            st = np.r_[ptb, pta]
            t1 = np.quantile(ptb, 0.99, method="higher")
            thr_s = np.quantile(pvb, 0.99, method="higher")
            o = dict(sid=sid, rep=rep, learner=L, n=n, tpr_at_tgt_fpr1=float((pta > t1).mean()),
                     fpr_at_tgt_fpr1=float((ptb > t1).mean()),
                     tpr_src_cal=float((pta > thr_s).mean()), fpr_src_cal=float((ptb > thr_s).mean()),
                     be_tgt=be(ptb, pta), n_unique_scores=len(np.unique(st)))
            try:
                o["auc"] = float(roc_auc_score(yt, st))
                o["pauc_mcclish_1"] = float(roc_auc_score(yt, st, max_fpr=0.01))
                o["pauc_mcclish_5"] = float(roc_auc_score(yt, st, max_fpr=0.05))
            except ValueError:
                o["auc"] = o["pauc_mcclish_1"] = o["pauc_mcclish_5"] = np.nan
            oprows.append(o)
        if sc["kind"] in ("temporal", "lovo"):
            eb, ea = np.flatnonzero(ev_b), np.flatnonzero(ev_a)
            for m in M_RECAL:
                if len(ea) < 2 * m or len(eb) < 2 * m:
                    continue
                bes, hits = [], []
                for _ in range(20):
                    cb = r_rc.choice(eb, m, replace=False); ca = r_rc.choice(ea, m, replace=False)
                    t = best_threshold(ptb[cb], pta[ca])
                    rb = np.setdiff1d(eb, cb, assume_unique=True); ra = np.setdiff1d(ea, ca, assume_unique=True)
                    v_ = be(ptb[rb], pta[ra], thr=t)
                    bes.append(v_); hits.append(v_ <= EPS)
                recal.append(dict(sid=sid, rep=rep, learner=L, n=n, m=m, be_default_eval=be(ptb[ev_b], pta[ev_a]),
                                  be_recal_mean=float(np.mean(bes)), share_reach=float(np.mean(hits)),
                                  n_eval_a=len(ea)))
    res["curves"] = pd.DataFrame(rows)
    res["oppoint"] = pd.DataFrame(oprows)
    res["recal"] = pd.DataFrame(recal)
    # ---------------- label-free scores on label-blind and on fixed-share target samples (F1-F3)
    n128 = 128
    if min(len(a_src), len(b_src)) >= n128:
        Ztr = np.vstack([phi(Xb[b_src[:n128]]), phi(Xa[a_src[:n128]])])
        ytr = np.r_[np.zeros(n128), np.ones(n128)]
        mu2, sd2 = Ztr.mean(0), Ztr.std(0); sd2[sd2 == 0] = 1.0
        Ztr = (Ztr - mu2) / sd2
        Zva_a, Zva_b = (phi(Xa[a_val]) - mu2) / sd2, (phi(Xb[b_val]) - mu2) / sd2
        Zt_b, Zt_a = (phi(Xb[b_tgt]) - mu2) / sd2, (phi(Xa[a_tgt]) - mu2) / sd2
        m_a = min(S["signal_attack"], len(a_val), len(a_tgt))
        m_b = min(S["signal_benign"], len(b_val), len(b_tgt))
        Zt = np.vstack([Zt_b, Zt_a]); yt = np.r_[np.zeros(ntb), np.ones(nta)]
        sc_idx = np.flatnonzero(score_mask)
        r_u = rng_for(5, sid, rep)
        pick = r_u.choice(sc_idx, min(UT_MAX, len(sc_idx)), replace=False)
        uts = {"labelblind": (Zt[pick], float(yt[pick].mean()))}
        sa, sb = np.flatnonzero(sc_a), np.flatnonzero(sc_b)
        pi_s = m_a / (m_a + m_b)
        for share in SHARES:
            pi = pi_s if share == "src" else share
            tot = int(min(UT_MAX, len(sa) / pi, len(sb) / (1 - pi)))
            ka, kb = max(1, int(round(pi * tot))), tot - max(1, int(round(pi * tot)))
            ia = r_u.choice(sa, min(ka, len(sa)), replace=False); ib = r_u.choice(sb, min(kb, len(sb)), replace=False)
            uts[f"share_{share}"] = (np.vstack([Zt_b[ib], Zt_a[ia]]), len(ia) / (len(ia) + len(ib)))
        sig = signals_given(Ztr, ytr, Zva_a, Zva_b, uts, m_a, m_b, seed=S["seed"] * 1000 + rep * 10 + 7)
        for s_ in sig:
            s_.update(sid=sid, rep=rep, n_score_part=int(score_mask.sum()), score_frac=SCORE_FRAC)
        res["signals"] = pd.DataFrame(sig)
    else:
        res["signals"] = pd.DataFrame()
    return res


def jobs():
    sys.path.insert(0, HERE)
    from perflow_rerun import primary_scenarios
    sc = primary_scenarios()
    return [(r, rep) for r in sc.to_dict("records") for rep in range(S["repeats"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--reps", default="")
    a = ap.parse_args()
    J = jobs()
    if a.only:
        J = [j for j in J if a.only in j[0]["sid"]]
    if a.reps:
        J = [j for j in J if j[1] in [int(x) for x in a.reps.split(",")]]
    for sc, rep in J[a.worker::a.nworkers]:
        d = os.path.join(OUT, sc["sid"]); p = os.path.join(d, f"rep{rep}.pkl")
        if os.path.exists(p) or not os.path.exists(os.path.join(PERFLOW, sc["sid"], f"rep{rep}.npz")):
            continue
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        res = run_job(sc, rep)
        pd.to_pickle(res, p + ".tmp")
        os.replace(p + ".tmp", p)
        print(time.strftime("%H:%M:%S"), sc["sid"], rep, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
