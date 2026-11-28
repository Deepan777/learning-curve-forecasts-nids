"""Sensitivity: forecast outcomes under the budget rule with the three CIC-IoT2023 artefact features restored.

The 37 CIC-IoT2023 primary scenarios (suffix __noart) are replaced by their all-feature counterparts (same scenario
without the suffix, stored in 06_Experiments/shift/curves); the other 62 scenarios are unchanged. Forecasts are refitted
exactly as in outcomes.base (M2 at n <= 128 on the mean validation curve, eps = 1%) and classified by outcomes.classify.
Output: 13_Results/revision/S/allfeat_forecasts.csv, allfeat_summary.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O
from lcurve.fitting import fit, invert, nstar

SCRIPT = "04_Code/revision/pkgS_allfeat.py"


def base_allfeat(eps=0.01, pilot=128):
    c, _ = C.A.load()
    f0 = C.forecasts()
    sid_map = {s: (s[:-len("__noart")] if s.endswith("__noart") else s) for s in f0.sid.unique()}
    want = set(sid_map.values())
    c = c[c.sid.isin(want)]
    meta = f0.drop_duplicates(["sid", "learner"]).copy()
    meta["sid_af"] = meta.sid.map(sid_map)
    meta = meta.set_index(["sid_af", "learner"])
    rows = []
    for (sid, L), g in c.groupby(["sid", "learner"]):
        if (sid, L) not in meta.index:
            continue
        m = g.groupby("n")[["be_val", "be_tgt"]].mean()
        n = m.index.values.astype(float)
        ev, et = m.be_val.values, m.be_tgt.values
        e0 = 1.0 / (2 * g.n_val_a.iloc[0])
        sel = n <= pilot
        p, _, _ = fit(n[sel], ev[sel], e0, "M2")
        r = meta.loc[(sid, L)]
        rows.append(dict(sid=r.sid, learner=L, kind=r.kind, dataset=r.dataset, family=r.family, heldout=r.heldout,
                         n_max=float(n.max()), fc_M1=np.nan, fc_M2=invert("M2", p, eps),
                         nstar_src=nstar(n, ev, eps), nstar_tgt=nstar(n, et, eps), n=n, ev=ev, et=et,
                         e_tgt_max=float(et[-1])))
    return pd.DataFrame(rows)


def main():
    od = C.outdir("S")
    b = base_allfeat()
    assert len(b) == 495, len(b)
    a = O.classify(b, "fc_M2")
    a.to_csv(os.path.join(od, "allfeat_forecasts.csv"), index=False)
    rows, led = [], []
    for kd in C.KINDS:
        g = a[a.kind == kd]
        v = g[g.verifiable]
        est, lo, hi, _ = C.cboot(v, lambda d: d.unsafe.mean())
        rows.append(dict(kind=kd, forecasts=len(g), verifiable=len(v), unsafe=int(v.unsafe.sum()), rate=est, lo=lo,
                         hi=hi, within=int(g.within.sum()), measurable=int(g.measurable_acc.sum()),
                         finite=int(np.isfinite(g.fc).sum()), unresolved=int((np.isfinite(g.fc) & ~g.verifiable).sum())))
        r = rows[-1]
        led.append((f"S.allfeat.{kd}", f"unsafe {r['unsafe']}/{r['verifiable']} ({100 * est:.1f}%, {100 * lo:.1f}-"
                    f"{100 * hi:.1f}); within {r['within']}/{r['measurable']}; finite {r['finite']}; unresolved "
                    f"{r['unresolved']}"))
    S_ = pd.DataFrame(rows)
    S_.to_csv(os.path.join(od, "allfeat_summary.csv"), index=False)
    from pkgJK_extra import source_of
    a["source"] = [source_of(s, k) for s, k in zip(a.sid, a.kind)]
    bs = []
    for src, g in a.groupby("source"):
        v = g[g.verifiable]
        bs.append(dict(source=src, cell=f"{int(v.unsafe.sum())}/{len(v)}"))
        led.append((f"S.allfeat.by_source.{src}", f"unsafe {int(v.unsafe.sum())}/{len(v)}"))
    pd.DataFrame(bs).to_csv(os.path.join(od, "by_source.csv"), index=False)
    C.ledger_many(led, "13_Results/revision/S/allfeat_summary.csv", SCRIPT)
    print(S_.to_string(index=False))


if __name__ == "__main__":
    main()
