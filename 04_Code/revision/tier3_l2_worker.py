"""Work package L2: augmenting the source training data with labelled target flows (new training runs).

Temporal and held-out-variant scenarios. In each repeat the target set D_T is split without looking at labels into a
scoring part (30%, as in the tier-2 analyses; not used here) and the remainder; from the remainder a labelling pool of up
to 128 flows per class is drawn at random (these are the flows an analyst would label), and the rest is the evaluation
part. Training: n_s source flows per class plus m labelled target flows per class,
  n_s in {B (budget of the M2 forecast, capped at n_max), min(1024, n_max), 2B (capped)},  m in {0,4,8,16,32,64,128}
(m limited by the labelling pool). Same learners, standardisation and seeds as the main runs. Balanced error on the
evaluation part. Scenarios whose evaluation part has fewer than 200 attack flows are flagged (resolution of 1% needs
at least 50 errors' worth of attack flows; 200 attack flows give a step of 0.25 percentage points).
Output: 13_Results/revision/tier3_L2/<sid>.csv (resumable per scenario)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
import zlib

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lcurve.curves import make_learner, phi  # noqa: E402
from shiftfc import scenarios  # noqa: E402

S = scenarios.S
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "13_Results", "revision", "tier3_L2")
MS = (0, 4, 8, 16, 32, 64, 128)
POOL = 128


def rng_for(tag, sid, rep):
    return np.random.default_rng([2026, tag, zlib.crc32(sid.encode()) % (2 ** 31), rep])


def run_scenario(sc, fc):
    sid = sc["sid"]
    Xa, Xb = scenarios.arrays(sc)
    rows = []
    for rep in range(S["repeats"]):
        a_src, a_val, a_tgt, b_src, b_val, b_tgt = scenarios.pools(sc, rep)
        ntb, nta = len(b_tgt), len(a_tgt)
        perm = rng_for(1, sid, rep).permutation(ntb + nta)            # same scoring part as tier2_worker.py
        score = np.zeros(ntb + nta, bool); score[perm[:int(round(0.30 * (ntb + nta)))]] = True
        rest_b, rest_a = np.flatnonzero(~score[:ntb]), np.flatnonzero(~score[ntb:])
        r = rng_for(6, sid, rep)
        lab_a = r.choice(rest_a, min(POOL, len(rest_a) // 2), replace=False)
        lab_b = r.choice(rest_b, min(POOL, len(rest_b) // 2), replace=False)
        ev_a, ev_b = np.setdiff1d(rest_a, lab_a), np.setdiff1d(rest_b, lab_b)
        Pe_b, Pe_a = phi(Xb[b_tgt[ev_b]]), phi(Xa[a_tgt[ev_a]])
        Pl_b, Pl_a = phi(Xb[b_tgt[lab_b]]), phi(Xa[a_tgt[lab_a]])
        nmax = min(len(a_src), len(b_src))
        nmax_grid = max(n for n in S["sizes"] if n <= nmax)
        for L in S["learners"]:
            f = fc.get((sid, L), np.nan)
            B = float(max(4, math.ceil(2 * f - 1e-9))) if np.isfinite(2 * f) else np.inf
            ns_set = {"B": min(B, nmax_grid) if np.isfinite(B) else np.nan, "1024": min(1024, nmax_grid),
                      "2B": min(2 * B, nmax_grid) if np.isfinite(B) else np.nan}
            done = {}
            for tag, ns in ns_set.items():
                if not np.isfinite(ns):
                    continue
                ns = int(ns)
                for m in MS:
                    if m > min(len(lab_a), len(lab_b)):
                        continue
                    if tag == "2B" and m > 0:
                        continue
                    key = (ns, m)
                    if key in done:
                        rows.append(dict(done[key], ns_tag=tag))
                        continue
                    Ztr = np.vstack([phi(Xb[b_src[:ns]]), Pl_b[:m], phi(Xa[a_src[:ns]]), Pl_a[:m]])
                    ytr = np.r_[np.zeros(ns + m), np.ones(ns + m)]
                    k_nn = {"kNN1": 1, "kNN5": 5}.get(L, 0)
                    if k_nn > 2 * (ns + m):
                        continue
                    mu, sd = Ztr.mean(0), Ztr.std(0); sd[sd == 0] = 1.0
                    clf = make_learner(L, ns + m, seed=rep)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf.fit((Ztr - mu) / sd, ytr)
                        pb = clf.predict_proba((Pe_b - mu) / sd)[:, 1]
                        pa = clf.predict_proba((Pe_a - mu) / sd)[:, 1]
                    rec = dict(sid=sid, kind=sc["kind"], dataset=sc["dataset"], family=sc["family"], rep=rep, learner=L,
                               fc=f, budget=B, ns=ns, m=m, be_eval=0.5 * (float((pb > 0.5).mean()) + float((pa <= 0.5).mean())),
                               n_eval_a=len(ev_a), n_eval_b=len(ev_b), pool_a=len(lab_a), pool_b=len(lab_b))
                    done[key] = rec
                    rows.append(dict(rec, ns_tag=tag))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    from perflow_rerun import primary_scenarios
    import common as C
    fcs = C.forecasts()
    fc = {(r.sid, r.learner): float(r.fc_M2) for r in fcs.itertuples()}
    sc = primary_scenarios()
    sc = sc[sc.kind.isin(["temporal", "lovo"])]
    if a.only:
        sc = sc[sc.sid.str.contains(a.only, regex=False)]
    os.makedirs(OUT, exist_ok=True)
    for r in sc.to_dict("records")[a.worker::a.nworkers]:
        p = os.path.join(OUT, r["sid"] + ".csv")
        if os.path.exists(p):
            continue
        t0 = time.time()
        df = run_scenario(r, fc)
        df.to_csv(p + ".tmp", index=False)
        os.replace(p + ".tmp", p)
        print(time.strftime("%H:%M:%S"), r["sid"], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
