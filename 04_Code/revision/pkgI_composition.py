"""Work package I2 (CICIDS2017 part) and the I4 summary by source of shift, from stored results.

The temporal scenarios are split by whether the later period contains attack sub-types absent from the earlier period
(06_Experiments/audit/temporal_composition.csv, repeat 0). UNSW-NB15 temporal scenarios are 'composition unknown' until
the ground-truth table is matched (I2, pending data). Budget-rule and protocol outcomes, bounds over finite forecasts.
Outputs in 13_Results/revision/I/: temporal_by_composition.csv, summary_by_source.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgI_composition.py"
OD = C.outdir("I")
f = O.primary()
tc = pd.read_csv(os.path.join(C.ROOT, "06_Experiments", "audit", "temporal_composition.csv"), keep_default_na=False)
newsub = set(tc[tc.subtypes_only_in_target.astype(str).str.len() > 0].sid)
known = set(tc[tc.dataset == "cicids"].sid)
# UNSW-NB15: sub-categories recovered from the ground-truth table (pkgI2_unsw.py). 'new' if any sub-category among the
# resolved target flows is absent from the resolved source flows; 'no new' if none and >= 90% of flows are resolved in
# both periods; otherwise 'composition unknown'.
up = os.path.join(OD, "unsw_temporal_composition.csv")
if os.path.exists(up):
    uc = pd.read_csv(up, keep_default_na=False)
    for r in uc.itertuples():
        if r.src_resolved > 0 and str(r.new_subtypes).strip():
            newsub.add(r.sid); known.add(r.sid)
        elif r.src_resolved >= 0.9 and r.tgt_resolved >= 0.9:
            known.add(r.sid)


def source(r):
    if r.kind != "temporal":
        return {"id": "in-distribution", "benign": "benign change", "lovo": "held-out variant"}[r.kind]
    if r.sid in newsub:
        return "temporal, new sub-types"
    if r.sid in known:
        return "temporal, no new sub-types"
    return "temporal, composition unknown"


f["source"] = [source(r) for r in f.itertuples()]
rows = []
order = ["in-distribution", "benign change", "temporal, no new sub-types", "temporal, composition unknown",
         "temporal, new sub-types", "held-out variant"]
for s_ in order:
    g = f[f.source == s_]
    fin = g[~g.infinite]
    gv, gp = g[g.verifiable], g[g.p_verifiable]
    ku, unres = int(gv.unsafe.sum()), int((~fin.verifiable).sum())
    est, lo, hi, _ = C.cboot(gv, lambda d: d.unsafe.mean(), seed=71)
    rows.append(dict(source=s_, scenarios=g.sid.nunique(), forecasts=len(g), finite=len(fin), verifiable=len(gv),
                     unsafe=ku, rate=est, lo=lo, hi=hi, bound_lower=ku / len(fin) if len(fin) else np.nan,
                     bound_upper=(ku + unres) / len(fin) if len(fin) else np.nan,
                     protocol=f"{int(gp.p_unsafe.sum())}/{len(gp)}"))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OD, "summary_by_source.csv"), index=False)
per = f[f.kind == "temporal"].groupby("sid").agg(verifiable=("verifiable", "sum"), unsafe=("unsafe", "sum"),
                                                 p_verifiable=("p_verifiable", "sum"),
                                                 p_unsafe=("p_unsafe", "sum")).reset_index()
per = per.merge(tc[["sid", "tv_distance", "subtypes_only_in_target"]], on="sid", how="left")
per.to_csv(os.path.join(OD, "temporal_by_composition.csv"), index=False)
C.ledger_many([(f"I.source.{r.source}", f"{r.unsafe}/{r.verifiable} ({r.rate:.3f}; {r.lo:.3f}-{r.hi:.3f}); bounds "
                f"{r.bound_lower:.3f}-{r.bound_upper:.3f}; finite {r.finite}; protocol {r.protocol}; scenarios "
                f"{r.scenarios}") for r in T.itertuples()], "13_Results/revision/I/summary_by_source.csv", SCRIPT)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False))
print(per.to_string(index=False))
