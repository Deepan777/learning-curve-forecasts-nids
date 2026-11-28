"""F1 accuracy comparisons with the boundary forecasts (met at the smallest size) left out of the accuracy denominator.

Identical to the v1.0.2 F1 analysis (shiftfc/analysis.py, core(): paired differences of the within-x2 share among
measurable forecasts, scenario type minus in-distribution, within the dataset-family clusters of the shifted type;
cluster bootstrap, 2,000 resamples, seed 4; two-sided P = twice the smaller tail at zero) except that measurable
forecasts exclude the four boundary forecasts (package A). Holm adjustment over the three comparisons.
Output: 13_Results/revision/A/F1_differences.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgA_F1.py"


def main():
    f = O.primary()
    f["within2"] = f.within
    f["meas"] = f.measurable_acc
    rows, led = [], []
    for k in ("temporal", "benign", "lovo"):
        fams = set(C.cluster_ids(f[f.kind == k]))
        both = f[f.kind.isin(["id", k])]
        both = both[np.isin(C.cluster_ids(both), list(fams))]

        def diff(d, k=k):
            a = d[(d.kind == k) & d.meas].within2.mean()
            b = d[(d.kind == "id") & d.meas].within2.mean()
            return a - b
        est, lo, hi, v = C.cboot(both, diff, seed=4)
        p = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
        rows.append(dict(kind=k, diff=est, lo=lo, hi=hi, p=p, n=len(both)))
    R = pd.DataFrame(rows)
    order = np.argsort(R.p.values)
    adj = np.empty(len(R)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(R) - i) * R.p.values[j])); adj[j] = run
    R["p_holm"] = adj
    R.to_csv(os.path.join(C.outdir("A"), "F1_differences.csv"), index=False)
    for r in R.itertuples():
        led.append((f"A.F1.diff.{r.kind}", f"{100 * r.diff:+.1f} points ({100 * r.lo:+.1f} to {100 * r.hi:+.1f}); "
                    f"P {r.p:.3g}; Holm {r.p_holm:.3g}; n {r.n}"))
    C.ledger_many(led, "13_Results/revision/A/F1_differences.csv", SCRIPT)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
