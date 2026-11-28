"""Work package I1 sensitivity: the six CICIDS2017 temporal scenarios with the 60/40 split made by timestamp.

Identical to the primary temporal scenarios (validation carve-out, learners, sizes, seeds, standardisation) except that
attack and benign flows of the family's day are ordered by (timestamp, file row) from the TrafficLabelling files instead
of by file row alone before the first 60% are taken as the source pool. Signals are not computed.
Output: 13_Results/revision/tier3_T/<sid>__rep<r>.csv (curve records as in 06_Experiments/shift/curves).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lcurve import curves, tasks  # noqa: E402
from shiftfc import scenarios  # noqa: E402
import tier3_noport_worker as NP  # noqa: E402

S = scenarios.S
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "13_Results", "revision", "tier3_T")
TS = np.load(os.path.join(ROOT, "13_Results", "revision", "I", "cicids_timestamps.npy"))
_orig_pools = scenarios.pools


def time_pools(sc, rep):
    """As scenarios.pools for kind 'temporal' (CICIDS2017), with the chronological split taken by timestamp."""
    ds, fam = sc["dataset"], sc["family"]
    Xa, oa, pa = curves._get(tasks.task_name(ds, fam))
    Xb, ob, pb = curves._get(f"{ds}__Benign")
    P = scenarios.P_ORIG
    day = pa[0]
    frac = P["chrono_train_frac_cicids"]
    # same random-number stream as curves._pools(..., "chrono", rep); only the ordering key differs
    rng = np.random.default_rng([P["seed"], rep, abs(curves.hash_str(f"{ds}|{fam}|main|chrono")) % (2 ** 31)])
    a = np.lexsort((oa, TS[oa]))
    b_day = np.flatnonzero(pb == day)
    b = b_day[np.lexsort((ob[b_day], TS[ob[b_day]]))]
    ca, cb = int(frac * len(a)), int(frac * len(b))
    a_tr, a_te, b_tr, b_te = a[:ca], a[ca:], b[:cb], b[cb:]
    nta = min(P["n_test_attack_max"], len(a_te)); ntb = min(P["n_test_benign"], len(b_te))
    a_tr, a_te = rng.permutation(a_tr), rng.choice(a_te, nta, replace=False)
    b_tr, b_te = rng.permutation(b_tr), rng.choice(b_te, ntb, replace=False)
    a_src, a_val, b_src, b_val = scenarios._carve_val(a_tr, b_tr)
    return a_src, a_val, a_te, b_src, b_val, b_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    a = ap.parse_args()
    from perflow_rerun import primary_scenarios
    sc = primary_scenarios()
    sc = sc[(sc.dataset == "cicids") & (sc.kind == "temporal")]
    scenarios.pools = time_pools
    keep = list(range(len(scenarios.feature_names("cicids"))))
    os.makedirs(OUT, exist_ok=True)
    jobs = [(r, rep) for r in sc.to_dict("records") for rep in range(S["repeats"])]
    for r, rep in jobs[a.worker::a.nworkers]:
        p = os.path.join(OUT, f"{r['sid']}__rep{rep}.csv")
        if os.path.exists(p):
            continue
        t0 = time.time()
        pd.DataFrame(NP.run_rep(r, rep, keep)).to_csv(p + ".tmp", index=False)
        os.replace(p + ".tmp", p)
        print(time.strftime("%H:%M:%S"), r["sid"], rep, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
