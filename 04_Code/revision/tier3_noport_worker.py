"""Work package N: the 26 CICIDS2017 source-target scenarios rerun without the Destination Port feature.

Identical to shiftfc.transfer.run_rep (pools, seeds, learners, sizes, standardisation) except that the feature
'Destination Port' is removed and the label-free signals are not computed. Writes curve records with the same columns
as 06_Experiments/shift/curves (be_val, be_tgt, auc_tgt, ...) to 13_Results/revision/tier3_N/<sid>.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from lcurve.curves import make_learner, phi  # noqa: E402
from shiftfc import scenarios  # noqa: E402

S = scenarios.S
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "13_Results", "revision", "tier3_N")


def run_rep(sc, rep, keep):
    Xa, Xb = scenarios.arrays(sc)
    Xa, Xb = Xa[:, keep], Xb[:, keep]
    a_src, a_val, a_tgt, b_src, b_val, b_tgt = scenarios.pools(sc, rep)
    Pva_a, Pva_b, Pt_a, Pt_b = phi(Xa[a_val]), phi(Xb[b_val]), phi(Xa[a_tgt]), phi(Xb[b_tgt])
    nmax = min(len(a_src), len(b_src))
    rec = []
    for n in S["sizes"]:
        if n > nmax:
            break
        Ztr = np.vstack([phi(Xb[b_src[:n]]), phi(Xa[a_src[:n]])])
        ytr = np.r_[np.zeros(n), np.ones(n)]
        mu, sd = Ztr.mean(0), Ztr.std(0); sd[sd == 0] = 1.0
        Ztr = (Ztr - mu) / sd
        Zall = np.vstack([(Pva_b - mu) / sd, (Pva_a - mu) / sd, (Pt_b - mu) / sd, (Pt_a - mu) / sd])
        c = np.cumsum([0, len(Pva_b), len(Pva_a), len(Pt_b), len(Pt_a)])
        for L in S["learners"]:
            if {"kNN1": 1, "kNN5": 5}.get(L, 0) > 2 * n:
                continue
            clf = make_learner(L, n, seed=rep)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(Ztr, ytr)
                p = clf.predict_proba(Zall)[:, 1]
            pvb, pva, ptb, pta = p[c[0]:c[1]], p[c[1]:c[2]], p[c[2]:c[3]], p[c[3]:c[4]]
            r = dict(sid=sc["sid"], kind=sc["kind"], dataset=sc["dataset"], family=sc["family"], heldout=sc["heldout"],
                     rep=rep, learner=L, n=n, n_val_a=len(a_val), n_val_b=len(b_val), n_tgt_a=len(a_tgt),
                     n_tgt_b=len(b_tgt), be_val=0.5 * (float((pvb > 0.5).mean()) + float((pva <= 0.5).mean())),
                     be_tgt=0.5 * (float((ptb > 0.5).mean()) + float((pta <= 0.5).mean())))
            try:
                r["auc_tgt"] = float(roc_auc_score(np.r_[np.zeros(len(ptb)), np.ones(len(pta))], np.r_[ptb, pta]))
            except ValueError:
                r["auc_tgt"] = np.nan
            rec.append(r)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    from perflow_rerun import primary_scenarios
    sc = primary_scenarios()
    sc = sc[sc.dataset == "cicids"]
    feats = scenarios.feature_names("cicids")
    port = feats.index("Destination Port")
    keep = [j for j in range(len(feats)) if j != port]
    os.makedirs(OUT, exist_ok=True)
    jobs = [(r, rep) for r in sc.to_dict("records") for rep in range(S["repeats"])]
    for r, rep in jobs[a.worker::a.nworkers]:
        p = os.path.join(OUT, f"{r['sid']}__rep{rep}.csv")
        if os.path.exists(p):
            continue
        t0 = time.time()
        pd.DataFrame(run_rep(r, rep, keep)).to_csv(p + ".tmp", index=False)
        os.replace(p + ".tmp", p)
        print(time.strftime("%H:%M:%S"), r["sid"], rep, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
