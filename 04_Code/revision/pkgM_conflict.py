"""Work package M: what Equation (1) bounds.

For each task, 0.5 * sum_v min(p_B(v), p_F(v)) is computed
  (a) on the raw records, before de-duplication and conflict removal (as in lcurve.tasks.conflict_floor; the value
      reported in Supplementary Table S4), with a 95% bootstrap interval (multinomial resampling of each class's records,
      1,000 draws), and
  (b) after exact de-duplication within each class, before conflict removal (each distinct vector counted once).
The filtered task data contain no vector with both labels (checked here: (c) = 0 by construction).
Output: 13_Results/revision/M/conflict_bound.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
from lcurve import data, tasks

SCRIPT = "04_Code/revision/pkgM_conflict.py"
OD = C.outdir("M")
P = C.scenarios.P_ORIG
rng = np.random.default_rng(2026)


def bound_from_counts(cb, ca):
    return 0.5 * float(np.minimum(cb / cb.sum(), ca / ca.sum()).sum()) if cb.sum() and ca.sum() else 0.0


rows = []
inv = tasks.inventory()
for ds in P["datasets"]:
    d = data.LOADERS[ds]()
    H = tasks.row_hash(d.X)
    is_b = d.family == "Benign"
    hb = H[is_b]
    vb, cb_all = np.unique(hb, return_counts=True)
    for fam in sorted(set(d.family[~is_b])):
        if not ((inv.dataset == ds) & (inv.family == fam) & (inv.variant == "main")).any():
            continue
        ha = H[d.family == fam]
        va, ca_all = np.unique(ha, return_counts=True)
        common, ib, ia = np.intersect1d(vb, va, return_indices=True)
        raw = 0.5 * float(np.minimum(cb_all[ib] / len(hb), ca_all[ia] / len(ha)).sum()) if len(common) else 0.0
        dedup = 0.5 * float(np.minimum(1.0 / len(vb), 1.0 / len(va)) * len(common)) if len(common) else 0.0
        # bootstrap of (a): resample each class's records with replacement (multinomial over distinct vectors)
        bs = []
        if len(common):
            pb_, pa_ = cb_all / len(hb), ca_all / len(ha)
            for _ in range(1000):
                nb = rng.multinomial(len(hb), pb_); na = rng.multinomial(len(ha), pa_)
                bs.append(0.5 * float(np.minimum(nb[ib] / len(hb), na[ia] / len(ha)).sum()))
        lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (0.0, 0.0))
        Xa, _, _ = tasks.load(tasks.task_name(ds, fam))
        Xb, _, _ = tasks.load(f"{ds}__Benign")
        after = len(np.intersect1d(tasks.row_hash(Xa), tasks.row_hash(Xb)))
        rows.append(dict(dataset=ds, family=fam, benign_rows=len(hb), attack_rows=len(ha), conflict_vectors=len(common),
                         bound_raw=raw, bound_raw_lo=lo, bound_raw_hi=hi, bound_dedup=dedup,
                         conflicts_in_task_files=after))
    del d, H
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OD, "conflict_bound.csv"), index=False)
C.ledger_many([(f"M.{r.dataset}.{r.family}", f"raw {100 * r.bound_raw:.4f}% [{100 * r.bound_raw_lo:.4f}, "
                f"{100 * r.bound_raw_hi:.4f}]; dedup {100 * r.bound_dedup:.4f}%; vectors {r.conflict_vectors}; "
                f"in task files {r.conflicts_in_task_files}") for r in R.itertuples()],
              "13_Results/revision/M/conflict_bound.csv", SCRIPT)
pd.set_option("display.width", 250)
print(R.round(6).to_string(index=False))
