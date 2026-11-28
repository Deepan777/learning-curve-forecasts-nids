"""Aggregation of work packages L2 (labelled target flows) and N (CICIDS2017 without the destination port).

  python pkgLN_analysis.py [L2] [N]
L2  per forecast: mean balanced error on the target evaluation part over repeats, for each source budget (B, 1024, 2B)
    and number m of labelled target flows per class. m* = smallest m at which the mean error is <= 1% (right-censored
    at the largest m available). Kaplan-Meier summaries by scenario type; share of unsafe forecasts (budget rule) made
    safe at each m; comparison with doubling the source budget (2B, m = 0). Scenarios with < 200 attack flows in the
    evaluation part are reported separately.
N   forecasts and outcomes for the 26 CICIDS2017 scenarios rerun without Destination Port, beside the primary results.
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

import common as C
import outcomes as O
from lcurve.fitting import fit, invert, nstar

SCRIPT = "04_Code/revision/pkgLN_analysis.py"
EPS = C.EPS


def pkg_L2():
    fs = glob.glob(os.path.join(C.OUT, "tier3_L2", "*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    od = C.outdir("L2")
    f = O.primary()
    m = d.groupby(["sid", "learner", "kind", "dataset", "ns_tag", "m"]).agg(be=("be_eval", "mean"),
                                                                           n_eval_a=("n_eval_a", "min"),
                                                                           ns=("ns", "first")).reset_index()
    m.to_csv(os.path.join(od, "L2_mean_curves.csv"), index=False)
    rows = []
    for (sid, L), g in m.groupby(["sid", "learner"]):
        r = f[(f.sid == sid) & (f.learner == L)].iloc[0]
        rec = dict(sid=sid, learner=L, kind=r.kind, dataset=r.dataset, verifiable=r.verifiable, unsafe=r.unsafe,
                   small_eval=bool(g.n_eval_a.min() < 200))
        for tag in ("B", "1024"):
            gt = g[g.ns_tag == tag].sort_values("m")
            if not len(gt):
                continue
            hit = gt[gt.be <= EPS]
            rec[f"mstar_{tag}"] = float(hit.m.iloc[0]) if len(hit) else np.nan
            rec[f"mmax_{tag}"] = float(gt.m.max())
            rec[f"be0_{tag}"] = float(gt[gt.m == 0].be.iloc[0]) if (gt.m == 0).any() else np.nan
            for mm in (4, 8, 16, 32, 64, 128):
                x = gt[gt.m == mm]
                rec[f"be_{tag}_m{mm}"] = float(x.be.iloc[0]) if len(x) else np.nan
        g2 = g[g.ns_tag == "2B"]
        rec["be_2B"] = float(g2.be.iloc[0]) if len(g2) else np.nan
        rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(od, "L2_per_forecast.csv"), index=False)
    led, S_ = [], []
    for kd in ("temporal", "lovo"):
        for small in (False, True):
            g = R[(R.kind == kd) & (R.small_eval == small)]
            if not len(g):
                continue
            for tag in ("B", "1024"):
                if f"mstar_{tag}" not in g:
                    continue
                gg = g[np.isfinite(g[f"be0_{tag}"])]
                ev = np.isfinite(gg[f"mstar_{tag}"]).values
                t = np.where(ev, gg[f"mstar_{tag}"], gg[f"mmax_{tag}"]).astype(float)
                ts, sv = O.km(np.where(t == 0, 0.5, t), ev)       # m* = 0: already at target without target labels
                km_med = ts[np.flatnonzero(sv <= 0.5)[0]] if (sv <= 0.5).any() else np.inf
                uns = gg[gg.verifiable & gg.unsafe]
                r = dict(kind=kd, small_eval=small, ns=tag, forecasts=len(gg), reached_by_128=int(ev.sum()),
                         km_median_m=km_med, unsafe_forecasts=len(uns),
                         unsafe_reach_2B=int((uns.be_2B <= EPS).sum()) if tag == "B" else np.nan)
                for mm in (4, 8, 16, 32, 64, 128):
                    c = f"be_{tag}_m{mm}"
                    avail = c in gg and gg[c].notna().any()            # m larger than the labelling pool: not run
                    av_u = c in uns and uns[c].notna().any()           # unsafe forecasts with m flows available
                    r[f"unsafe_made_safe_m{mm}"] = int((uns[c] <= EPS).sum()) if av_u else np.nan
                    r[f"share_reach_m{mm}"] = float((gg[c] <= EPS).mean()) if avail else np.nan
                    r[f"median_be_m{mm}"] = float(gg[c].median()) if c in gg else np.nan
                r["median_be_m0"] = float(gg[f"be0_{tag}"].median())
                S_.append(r)
    S_ = pd.DataFrame(S_)
    S_.to_csv(os.path.join(od, "L2_summary.csv"), index=False)
    for r in S_.to_dict("records"):
        led.append((f"L2.{r['kind']}.{'small' if r['small_eval'] else 'main'}.ns{r['ns']}",
                    "; ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()
                              if k not in ("kind", "small_eval", "ns"))))
    C.ledger_many(led, "13_Results/revision/L2/L2_summary.csv", SCRIPT)
    pd.set_option("display.width", 250)
    print(S_.round(4).T.to_string())


def pkg_N(folder="tier3_N", tag="N"):
    fs = glob.glob(os.path.join(C.OUT, folder, "*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    od = C.outdir(tag)
    f = O.primary()
    rows = []
    for (sid, L), g in d.groupby(["sid", "learner"]):
        mm = g.groupby("n")[["be_val", "be_tgt"]].mean()
        n = mm.index.values.astype(float)
        e0 = 1.0 / (2 * g.n_val_a.iloc[0])
        sel = n <= 128
        p, _, _ = fit(n[sel], mm.be_val.values[sel], e0, "M2")
        rows.append(dict(sid=sid, learner=L, kind=g.kind.iloc[0], dataset="cicids", family=g.family.iloc[0],
                         heldout=g.heldout.iloc[0], n_max=float(n.max()), fc_M1=np.nan, fc_M2=invert("M2", p, EPS),
                         nstar_src=nstar(n, mm.be_val.values, EPS), nstar_tgt=nstar(n, mm.be_tgt.values, EPS),
                         n=n, ev=mm.be_val.values, et=mm.be_tgt.values, e_tgt_max=float(mm.be_tgt.values[-1])))
    b = pd.DataFrame(rows)
    nc = O.classify(b, "fc_M2")
    nc.to_csv(os.path.join(od, f"{tag}_forecasts.csv"), index=False)
    prim = f[f.sid.isin(set(nc.sid))]
    S_ = []
    for kd in C.KINDS:
        a, p_ = nc[nc.kind == kd], prim[prim.kind == kd]
        S_.append(dict(kind=kd, forecasts=len(a), within_rerun=f"{int(a.within.sum())}/{int(a.measurable_acc.sum())}",
                       within_primary=f"{int(p_.within.sum())}/{int(p_.measurable_acc.sum())}",
                       unsafe_rerun=f"{int(a[a.verifiable].unsafe.sum())}/{int(a.verifiable.sum())}",
                       unsafe_primary=f"{int(p_[p_.verifiable].unsafe.sum())}/{int(p_.verifiable.sum())}",
                       boundary_rerun=int(a.boundary.sum()), boundary_primary=int(p_.boundary.sum())))
    S_ = pd.DataFrame(S_)
    S_ = S_[S_.forecasts > 0]
    S_.to_csv(os.path.join(od, f"{tag}_summary.csv"), index=False)
    # by source of shift (sensitivity column of the I4 summary): rerun against the same scenarios in the primary analysis
    from pkgJK_extra import source_of
    bs, led_bs = [], []
    for src in sorted(set(source_of(s, k) for s, k in zip(nc.sid, nc.kind))):
        a = nc[[source_of(s, k) == src for s, k in zip(nc.sid, nc.kind)]]
        p_ = prim[[source_of(s, k) == src for s, k in zip(prim.sid, prim.kind)]]
        cell = (f"{int(a[a.verifiable].unsafe.sum())}/{int(a.verifiable.sum())} "
                f"({int(p_[p_.verifiable].unsafe.sum())}/{int(p_.verifiable.sum())})")
        bs.append(dict(source=src, cell=cell))
        led_bs.append((f"{tag}.by_source.{src}", cell + " rerun (primary, same scenarios)"))
    pd.DataFrame(bs).to_csv(os.path.join(od, "by_source.csv"), index=False)
    C.ledger_many(led_bs, f"13_Results/revision/{tag}/by_source.csv", SCRIPT)
    bf = nc[(nc.family == "BruteForce") & (nc.learner == "HGB")][["sid", "fc", "nstar_tgt", "boundary", "unsafe",
                                                                  "e_tgt_max"]]
    C.ledger_many([(f"{tag}.{r.kind}", f"within {r.within_rerun} (primary {r.within_primary}); unsafe {r.unsafe_rerun} "
                    f"(primary {r.unsafe_primary}); boundary {r.boundary_rerun} (primary {r.boundary_primary})")
                   for r in S_.itertuples()] +
                  [(f"{tag}.bruteforce_hgb.{r.sid}", f"fc {r.fc:.3g}; n*_tgt {r.nstar_tgt}; boundary {r.boundary}; "
                    f"unsafe {r.unsafe}; e_max {r.e_tgt_max:.4f}") for r in bf.itertuples()],
                  f"13_Results/revision/{tag}/{tag}_summary.csv", SCRIPT)
    print(S_.to_string(index=False)); print(bf.to_string(index=False))


def pkg_T():
    pkg_N("tier3_T", "T")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["L2", "N"]:
        print("=====", p)
        globals()[f"pkg_{p}"]()
