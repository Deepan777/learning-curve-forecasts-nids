"""Instrumented rerun of the source-target curves (Phase 1 of the R1 revision).

Identical to shiftfc.transfer.run_rep (same scenarios, pools, seeds, learners, sizes and standardisation) except that
the label-free signals are not recomputed here and that, for every repeat, learner and size, the predicted attack
probabilities on the source validation set and the target set are stored (float32), together with the row indices of
all pools. Nothing in 06_Experiments/shift is read for writing or modified.

  python perflow_rerun.py --out DIR [--worker W --nworkers K] [--only TEXT] [--reps 0,1]

Output per scenario and repeat: DIR/<sid>/rep<r>.npz with
  idx_a_src, idx_a_val, idx_a_tgt, idx_b_src, idx_b_val, idx_b_tgt   row indices into the task's attack / benign arrays
  p__<learner>__<n>    float32 probabilities, concatenated as [benign val, attack val, benign target, attack target]
  seg                  the four segment lengths
A scenario x repeat file is written atomically (checkpoint); existing files are skipped, so a run can resume.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lcurve.curves import make_learner, phi  # noqa: E402
from shiftfc import scenarios  # noqa: E402


def primary_scenarios():
    sc = pd.read_csv(os.path.join(scenarios.SHIFT_DIR, "scenarios.csv"), keep_default_na=False)
    art = set(scenarios.S.get("artefact_features", {}))
    noart = sc.sid.str.endswith("__noart")
    keep = (sc.dataset.isin(art) & noart) | (~sc.dataset.isin(art) & ~noart)
    return sc[keep].reset_index(drop=True)


_HALF_UP = np.nextafter(np.float32(0.5), np.float32(1))


def to_f32(p):
    """float32 copy that keeps every decision at the 0.5 threshold (p > 0.5) identical to the float64 value:
    a probability just above 0.5 that would round to exactly 0.5 is stored as the next float32 above 0.5."""
    q = p.astype(np.float32)
    flip = (p > 0.5) & ~(q > 0.5)
    q[flip] = _HALF_UP
    return q


def run_rep(sc, rep, learners):
    S = scenarios.S
    Xa, Xb = scenarios.arrays(sc)
    a_src, a_val, a_tgt, b_src, b_val, b_tgt = scenarios.pools(sc, rep)
    Pva_a, Pva_b, Pt_a, Pt_b = phi(Xa[a_val]), phi(Xb[b_val]), phi(Xa[a_tgt]), phi(Xb[b_tgt])
    nmax = min(len(a_src), len(b_src))
    out = dict(idx_a_src=a_src, idx_a_val=a_val, idx_a_tgt=a_tgt, idx_b_src=b_src, idx_b_val=b_val, idx_b_tgt=b_tgt,
               seg=np.array([len(b_val), len(a_val), len(b_tgt), len(a_tgt)]))
    for n in S["sizes"]:
        if n > nmax:
            break
        Ztr = np.vstack([phi(Xb[b_src[:n]]), phi(Xa[a_src[:n]])])
        ytr = np.r_[np.zeros(n), np.ones(n)]
        mu, sd = Ztr.mean(0), Ztr.std(0)
        sd[sd == 0] = 1.0
        Ztr = (Ztr - mu) / sd
        Zall = np.vstack([(Pva_b - mu) / sd, (Pva_a - mu) / sd, (Pt_b - mu) / sd, (Pt_a - mu) / sd])
        for L in learners:
            k_nn = {"kNN1": 1, "kNN5": 5}.get(L, 0)
            if k_nn > 2 * n:
                continue
            clf = make_learner(L, n, seed=rep)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(Ztr, ytr)
                p = clf.predict_proba(Zall)[:, 1]
            out[f"p__{L}__{n}"] = to_f32(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--reps", default="")
    a = ap.parse_args()
    sc = primary_scenarios()
    if a.only:
        sc = sc[sc.sid.str.contains(a.only, regex=False)]
    reps = [int(x) for x in a.reps.split(",")] if a.reps else list(range(scenarios.S["repeats"]))
    jobs = [(r, rep) for r in sc.to_dict("records") for rep in reps]
    mine = jobs[a.worker::a.nworkers]
    for r, rep in mine:
        d = os.path.join(a.out, r["sid"])
        p = os.path.join(d, f"rep{rep}.npz")
        if os.path.exists(p):
            continue
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        res = run_rep(r, rep, scenarios.S["learners"])
        np.savez_compressed(p + ".tmp.npz", **res)
        os.replace(p + ".tmp.npz", p)
        print(time.strftime("%H:%M:%S"), r["sid"], rep, f"{time.time() - t0:.0f}s",
              f"{os.path.getsize(p) / 1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
