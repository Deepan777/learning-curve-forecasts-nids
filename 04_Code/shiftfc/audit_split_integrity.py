"""Integrity check of the source-target splits (added November 2026; descriptive, not part of the protocol).

For every primary scenario and repeats 0 and 1, verifies that the source training, source validation and target test
pools share no row index, and measures how many target flows have an exact feature-vector copy in the source training
pool, also after the CIC-IoT2023 artefact features are removed (removing features can create new duplicates).
Output: 06_Experiments/audit/split_integrity.csv and a printed summary.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shiftfc import scenarios  # noqa: E402
from lcurve import config  # noqa: E402

OUT = os.path.join(config.PROJECT_ROOT, "06_Experiments", "audit", "split_integrity.csv")


def share_copied(Xs, Xt):
    keys = {row.tobytes() for row in np.round(Xs, 9)}
    return float(np.mean([row.tobytes() in keys for row in np.round(Xt, 9)])) if len(Xt) else 0.0


def main():
    sc = pd.read_csv(os.path.join(scenarios.SHIFT_DIR, "scenarios.csv"), keep_default_na=False)
    fc = pd.read_csv(os.path.join(config.PROJECT_ROOT, "09_Statistical_Analysis", "shift", "forecasts.csv"), keep_default_na=False)
    prim = set(fc[fc.primary.astype(str) == "True"].sid)
    sc = sc[sc.sid.isin(prim)]
    rows = []
    for r in sc.to_dict("records"):
        Xa, Xb = scenarios.arrays(r)
        for rep in (0, 1):
            a_src, a_val, a_tgt, b_src, b_val, b_tgt = scenarios.pools(r, rep)
            over = [len(np.intersect1d(p, q)) for p, q in ((a_src, a_val), (a_src, a_tgt), (a_val, a_tgt),
                                                            (b_src, b_val), (b_src, b_tgt), (b_val, b_tgt))]
            rows.append(dict(sid=r["sid"], kind=r["kind"], dataset=r["dataset"], rep=rep, index_overlap=int(sum(over)),
                             copied_attack=share_copied(Xa[a_src], Xa[a_tgt]), copied_benign=share_copied(Xb[b_src], Xb[b_tgt])))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    print(f"{d.sid.nunique()} scenarios; repeats 0 and 1")
    print("row-index overlap between pools (sum over all):", int(d.index_overlap.sum()))
    g = d.groupby(["dataset", "kind"])[["copied_attack", "copied_benign"]].agg(["mean", "max"]).round(4)
    print(g.to_string())


if __name__ == "__main__":
    main()
