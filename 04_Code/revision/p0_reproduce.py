"""Phase 0.2: recompute the reference quantities of the revision brief from the stored v1.0.2 results and compare.
Writes 13_Results/revision/p0/reproduction.csv and ledger rows (prefix p0.)."""
import os

import numpy as np
import pandas as pd

import common as C

SCRIPT = "04_Code/revision/p0_reproduce.py"
f = C.forecasts()
rows = []


def put(k, v, expect=None):
    rows.append(dict(key=k, value=v, brief=expect, match=(expect is None) or (abs(float(v) - float(expect)) < 0.051)))


for k in C.KINDS:
    g = f[f.kind == k]
    put(f"{k}.scenarios", g.sid.nunique()); put(f"{k}.forecasts", len(g))
    for cat in ("measurable", "both_beyond", "false_assurance", "conservative_miss"):
        put(f"{k}.cat.{cat}", int((g.category == cat).sum()))
    gm = g[g.category == "measurable"]
    put(f"{k}.within2", int(gm.within2.sum())); put(f"{k}.within2_pct", round(100 * gm.within2.mean(), 1))
    put(f"{k}.target_never", int((~np.isfinite(g.nstar_tgt)).sum()))
    gv = g[g.verifiable]
    put(f"{k}.verifiable", len(gv)); put(f"{k}.unsafe", int(gv.unsafe.sum()))
    put(f"{k}.unsafe_pct", round(100 * gv.unsafe.mean(), 1))
    sub = gv[~(gv.fc_M2 < 4)]
    put(f"{k}.unsafe_excl_subgrid", f"{int(sub.unsafe.sum())}/{len(sub)}")
v = f[f.verifiable]
put("all.verifiable", len(v)); put("all.unsafe", int(v.unsafe.sum())); put("all.unsafe_pct", round(100 * v.unsafe.mean(), 1))
put("shift.verifiable", int((v.kind != "id").sum()))
put("subgrid.n", int((f.fc_M2 < 4).sum()))
put("subgrid.sids", "; ".join(f[f.fc_M2 < 4].sid + "|" + f[f.fc_M2 < 4].learner))
for sig in ("ks_share", "c2st_adj", "c2st_auc", "conf_drop", "disagree_delta", "pilot_width"):
    vv = v[np.isfinite(v[sig])]
    put(f"auroc.all.{sig}", round(C.A.auroc(vv[sig], vv.unsafe), 3))
    vs = vv[vv.kind != "id"]
    put(f"auroc.shift.{sig}", round(C.A.auroc(vs[sig], vs.unsafe), 3))
    r = C.A.lodo_threshold(vv, sig)
    put(f"lodo.{sig}.accepted", int(r.accepted.sum())); put(f"lodo.{sig}.unsafe_acc", int(r.unsafe_accepted.sum()))
    put(f"lodo.{sig}.coverage_pct", round(100 * r.accepted.sum() / r.n.sum(), 1))
    for rr in r.itertuples():
        te = vv[vv.dataset == rr.dataset]
        acc = te[te[sig] <= rr.threshold]
        put(f"lodo.{sig}.fold.{rr.dataset}", f"tau={rr.threshold:.4g} n={rr.n} acc={rr.accepted} unsafe={rr.unsafe_accepted} "
                                              f"acc_id={int((acc.kind == 'id').sum())} acc_shift={int((acc.kind != 'id').sum())} "
                                              f"unsafe_shift={int(acc[acc.kind != 'id'].unsafe.sum())}")
# non-monotone target curves
mc = C.mean_curves()
nonmono = 0; recross = 0
for key, (n, ev, et, _, _) in mc.items():
    if np.any(np.diff(et) > 0):
        nonmono += 1
    hit = np.flatnonzero(et <= C.EPS)
    if len(hit) and np.any(et[hit[0]:] > C.EPS):
        recross += 1
put("curves.n", len(mc)); put("curves.nonmonotone_any_increase", nonmono); put("curves.reach_then_rise_above_eps", recross)
# 55 of 156
gl = f[(f.kind == "lovo") & (f.e_tgt_max > 0.05)]
put("lovo.high_err", len(gl)); put("lovo.high_err_auc95", int((gl.auc_tgt_max >= 0.95).sum()))
# by benchmark (Table S10)
for (k, d), g in f[f.verifiable].groupby(["kind", "dataset"]):
    put(f"bybench.{k}.{d}", f"{int(g.unsafe.sum())}/{len(g)} ({100 * g.unsafe.mean():.0f}%)")
df = pd.DataFrame(rows)
od = C.outdir("p0")
df.to_csv(os.path.join(od, "reproduction.csv"), index=False)
C.ledger_many([(f"p0.{r.key}", r.value) for r in df.itertuples()], "09_Statistical_Analysis/shift/forecasts.csv", SCRIPT)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
print(df[["key", "value"]].to_string(index=False))
