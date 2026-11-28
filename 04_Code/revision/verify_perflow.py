"""Check that balanced errors and AUC recomputed from stored per-flow probabilities reproduce the v1.0.2 curve
records (06_Experiments/shift/curves) exactly.

  python verify_perflow.py DIR [--only TEXT]
Prints, per scenario and repeat present in DIR, the number of compared records and the maximum absolute difference.
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from shiftfc import scenarios  # noqa: E402


def check(d, only=""):
    worst = 0.0
    n_rec = 0
    rows = []
    for sdir in sorted(glob.glob(os.path.join(d, "*"))):
        sid = os.path.basename(sdir)
        if only and only not in sid:
            continue
        cur = pd.read_csv(os.path.join(scenarios.SHIFT_DIR, "curves", sid + ".csv"), keep_default_na=False)
        for f in sorted(glob.glob(os.path.join(sdir, "rep*.npz"))):
            rep = int(os.path.basename(f)[3:-4])
            z = np.load(f)
            nvb, nva, ntb, nta = z["seg"]
            c = np.cumsum([0, nvb, nva, ntb, nta])
            g = cur[cur.rep == rep]
            m = 0.0
            for r in g.itertuples():
                p = z[f"p__{r.learner}__{r.n}"].astype(np.float64)
                pvb, pva, ptb, pta = p[c[0]:c[1]], p[c[1]:c[2]], p[c[2]:c[3]], p[c[3]:c[4]]
                be_val = 0.5 * (float((pvb > 0.5).mean()) + float((pva <= 0.5).mean()))
                be_tgt = 0.5 * (float((ptb > 0.5).mean()) + float((pta <= 0.5).mean()))
                auc = roc_auc_score(np.r_[np.zeros(len(ptb)), np.ones(len(pta))], np.r_[ptb, pta])
                diffs = [abs(be_val - r.be_val), abs(be_tgt - r.be_tgt)]
                if np.isfinite(r.auc_tgt):
                    diffs.append(abs(auc - r.auc_tgt))
                m = max(m, max(diffs))
            keys = sorted(k for k in z.files if k.startswith("p__"))
            rows.append(dict(sid=sid, rep=rep, records=len(g), arrays=len(keys), max_abs_diff=m))
            worst = max(worst, m)
            n_rec += len(g)
    df = pd.DataFrame(rows)
    return df, worst, n_rec


if __name__ == "__main__":
    only = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--only" else ""
    df, worst, n = check(sys.argv[1], only)
    print(df.to_string(index=False) if len(df) < 40 else df.describe())
    print(f"records compared {n}; max abs difference {worst:.3g}; mismatching arrays "
          f"{int((df.records != df.arrays).sum())}")
