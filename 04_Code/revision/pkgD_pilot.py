"""Work package D1-D2: information used by the pilot, and forecasts from single pilots.

D1  per forecast: training labels used by the pilot in each repeat (2 x largest pilot size), validation labels per repeat
    (attack, benign), and the number of distinct labelled flows over the ten repeats (union of row indices of the
    training prefixes <= 128 and the validation sets, per class). Summaries by scenario type.
D2  per repeat r: M2 fitted to that repeat's source-validation curve at n <= 128 (n_hat_r). Single-pilot accuracy and
    budget-rule unsafe rate per scenario type: mean over the ten replicate analysts and 10th-90th percentile; per
    forecast the 10-90% range of log2 n_hat_r. Mean and quantile pilot curves for the Fig. 4 family.
Outputs in 13_Results/revision/D/.
"""
import math
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O
from lcurve.fitting import fit, invert, nstar

SCRIPT = "04_Code/revision/pkgD_pilot.py"
OD = C.outdir("D")
S = C.S
led = []
f = C.forecasts()

# ---------------- D1
d1 = []
for sid, g in f.groupby("sid"):
    sc = g.iloc[0]
    scd = dict(sid=sid, kind=sc.kind, dataset=sc.dataset, family=sc.family, heldout=sc.heldout)
    ua, ub, per = set(), set(), []
    for rep in range(S["repeats"]):
        a_src, a_val, a_tgt, b_src, b_val, b_tgt = C.scenarios.pools(scd, rep)
        nmax = min(len(a_src), len(b_src))
        npil = max([n for n in S["sizes"] if n <= min(S["pilot_max_n"], nmax)])
        ua |= set(a_src[:npil].tolist()) | set(a_val.tolist())
        ub |= set(b_src[:npil].tolist()) | set(b_val.tolist())
        per.append((2 * npil, len(a_val), len(b_val)))
    per = np.array(per)
    d1.append(dict(sid=sid, kind=sc.kind, dataset=sc.dataset, train_labels_per_rep=int(per[:, 0].max()),
                   val_attack_per_rep=int(per[:, 1].max()), val_benign_per_rep=int(per[:, 2].max()),
                   labels_per_rep=int((per.sum(1)).max()), distinct_attack=len(ua), distinct_benign=len(ub),
                   distinct_total=len(ua) + len(ub)))
D1 = pd.DataFrame(d1)
D1.to_csv(os.path.join(OD, "D1_labels_per_scenario.csv"), index=False)
s1 = []
for kd in ["all"] + C.KINDS:
    g = D1 if kd == "all" else D1[D1.kind == kd]
    r = dict(kind=kd, scenarios=len(g))
    for c in ("train_labels_per_rep", "val_attack_per_rep", "val_benign_per_rep", "labels_per_rep", "distinct_attack",
              "distinct_benign", "distinct_total"):
        r[c + "_median"] = float(g[c].median()); r[c + "_min"] = int(g[c].min()); r[c + "_max"] = int(g[c].max())
    s1.append(r)
S1 = pd.DataFrame(s1)
S1.to_csv(os.path.join(OD, "D1_summary.csv"), index=False)
for r in S1.to_dict("records"):
    for k, v in r.items():
        if k != "kind":
            led.append((f"D1.{r['kind']}.{k}", v))

# ---------------- D2
c = C.curves()
rows = []
for (sid, L), g in c.groupby(["sid", "learner"]):
    piv = g.pivot_table(index="n", columns="rep", values="be_val")
    tgt = g.pivot_table(index="n", columns="rep", values="be_tgt").mean(1)
    n = piv.index.values.astype(float)
    et = tgt.values
    e0 = 1.0 / (2 * g.n_val_a.iloc[0])
    sel = n <= S["pilot_max_n"]
    ob = nstar(n, et, C.EPS)
    for rep in piv.columns:
        fc = np.nan
        if sel.sum() >= 5:
            p, _, _ = fit(n[sel], piv[rep].values[sel], e0, "M2")
            fc = invert("M2", p, C.EPS)
        rows.append(dict(sid=sid, learner=L, rep=int(rep), fc=fc, n=n, et=et, nstar_tgt=ob, n_max=float(n.max()),
                         kind=g.kind.iloc[0], dataset=g.dataset.iloc[0], family=g.family.iloc[0],
                         heldout=g.heldout.iloc[0], e_tgt_max=float(et[-1]), ev=piv[rep].values,
                         nstar_src=nstar(n, piv[rep].values, C.EPS), fc_M1=np.nan, fc_M2=fc))
R = pd.DataFrame(rows)
cls = O.classify(R.assign(fc_M2=R.fc), "fc_M2")
cls["rep"] = R.rep.values
cls.drop(columns=[]).to_csv(os.path.join(OD, "D2_single_pilot_forecasts.csv"), index=False)
# replicate analysts: analyst r observes pilot r for every forecast
rep_rows = []
for rep, g in cls.groupby("rep"):
    for kd in C.KINDS:
        gk = g[g.kind == kd]
        gm, gv = gk[gk.measurable_acc], gk[gk.verifiable]
        rep_rows.append(dict(rep=rep, kind=kd, within=gm.within.mean(), n_meas=len(gm), unsafe=gv.unsafe.mean(),
                             n_ver=len(gv), unsafe_k=int(gv.unsafe.sum())))
RR = pd.DataFrame(rep_rows)
s2 = []
mean_tbl = O.primary()
for kd in C.KINDS:
    g = RR[RR.kind == kd]
    m = mean_tbl[mean_tbl.kind == kd]
    s2.append(dict(kind=kd, within_mean=g.within.mean(), within_p10=g.within.quantile(0.1), within_p90=g.within.quantile(0.9),
                   unsafe_mean=g.unsafe.mean(), unsafe_p10=g.unsafe.quantile(0.1), unsafe_p90=g.unsafe.quantile(0.9),
                   n_ver_range=f"{g.n_ver.min()}-{g.n_ver.max()}",
                   within_mean_curve=m[m.measurable_acc].within.mean(), unsafe_mean_curve=m[m.verifiable].unsafe.mean()))
S2 = pd.DataFrame(s2)
S2.to_csv(os.path.join(OD, "D2_summary.csv"), index=False)
# per-forecast spread of single-pilot forecasts
fin = cls[np.isfinite(cls.fc) & (cls.fc > 0)].copy()
fin["l2"] = np.log2(fin.fc)
spread = fin.groupby(["sid", "learner"]).agg(kind=("kind", "first"), finite=("l2", "size"),
                                              p10=("l2", lambda x: np.quantile(x, 0.1)),
                                              p90=("l2", lambda x: np.quantile(x, 0.9))).reset_index()
spread["range_10_90"] = spread.p90 - spread.p10
inf_counts = cls.groupby(["sid", "learner"]).fc.apply(lambda x: int((~np.isfinite(x)).sum()))
spread.to_csv(os.path.join(OD, "D2_spread_per_forecast.csv"), index=False)
sp = spread[spread.finite >= 5].groupby("kind").range_10_90.agg(["median", lambda x: x.quantile(0.9), "size"])
sp.columns = ["median_log2_range", "p90_log2_range", "forecasts"]
sp.to_csv(os.path.join(OD, "D2_spread_summary.csv"))
for r in S2.to_dict("records"):
    for k, v in r.items():
        if k != "kind":
            led.append((f"D2.{r['kind']}.{k}", v))
for kd, r in sp.iterrows():
    led.append((f"D2.spread.{kd}", f"median 10-90% range of log2 n_hat_r {r.median_log2_range:.2f} (90th pct "
                f"{r.p90_log2_range:.2f}; {int(r.forecasts)} forecasts with >= 5 finite single-pilot forecasts)"))
led.append(("D2.forecasts_with_some_infinite_pilots", int((inf_counts > 0).sum())))
C.ledger_many(led, "13_Results/revision/D/*.csv", SCRIPT)
pd.set_option("display.width", 250)
print(S1.T.to_string())
print(S2.round(3).to_string(index=False))
print(sp.round(2))
print("forecasts with >=1 infinite single-pilot forecast:", int((inf_counts > 0).sum()))
