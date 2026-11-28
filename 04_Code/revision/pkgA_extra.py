"""Derived counts for the Results text under the budget rule (package A), with boundary forecasts handled as in
outcomes.classify:
  failures   measurable forecasts outside x2 (boundary excluded), false assurance and conservative misses, and how many
             of them under-estimate the requirement (F2 as pre-specified, with the boundary forecasts set aside)
  unsafe_never   unsafe (budget rule) forecasts whose target never reached 1%
Output: 13_Results/revision/A/derived_counts.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgA_extra.py"


def main():
    f = O.primary()
    rows, led = [], []
    for k in C.KINDS:
        g = f[(f.kind == k) & ~f.boundary]
        outside = g.measurable_acc & ~g.within
        fail = outside | (g.category == "false_assurance") | (g.category == "conservative_miss")
        # under-estimate: realised requirement above the forecast (false assurance always; conservative miss never)
        under = (outside & (g.log2_ratio < 0)) | (g.category == "false_assurance")
        v = f[(f.kind == k) & f.verifiable]
        uns = v[v.unsafe]
        rows.append(dict(kind=k, failures=int(fail.sum()), under=int((fail & under).sum()), unsafe=len(uns),
                         unsafe_never=int((~np.isfinite(uns.nstar_tgt)).sum())))
        r = rows[-1]
        led.append((f"A.derived.{k}", f"failures {r['failures']}, under-estimates {r['under']}; unsafe {r['unsafe']}, "
                    f"of which target never reached {r['unsafe_never']}"))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.outdir("A"), "derived_counts.csv"), index=False)
    C.ledger_many(led, "13_Results/revision/A/derived_counts.csv", SCRIPT)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
