"""Work package B: censoring, verifiability and bounds on the unsafe rate; comparators on a common subset.

Outputs in 13_Results/revision/B/:
  bounds.csv            by scenario type (and by benchmark): infinite / finite; known safe, known unsafe, unresolved;
                        lower and upper bounds over all finite forecasts, budget and protocol rule
  infinite.csv          infinite forecasts: whether the target reached 1% within the evaluated range
  verif_vs_unverif.csv  characteristics of verifiable and unverifiable finite forecasts, cluster-bootstrap differences
  comparators.csv       M1, M2 and kappa-corrected M2 on the subset verifiable under all three, paired differences;
                        each method's bounds over its own finite forecasts
Inverse-probability-of-verification weighting is not reported: verifiability is a deterministic function of the
forecast and n_max (B <= n_max), so there is no overlap between verified and unverified forecasts in log2 n_hat and the
missing-at-random model cannot be fitted without extrapolation.
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgB_bounds.py"
OD = C.outdir("B")
led = []
b = O.base()
f = O.primary()
e128 = {(r.sid, r.learner): float(r.ev[list(r.n).index(128.0)]) if 128.0 in list(r.n) else np.nan for r in b.itertuples()}
f["e_val_128"] = [e128[(s, L)] for s, L in zip(f.sid, f.learner)]


def bounds_table(df, group_cols, ver="verifiable", uns="unsafe", proto=False):
    rows = []
    for key, g in df.groupby(group_cols) if group_cols else [(("all",), df)]:
        key = key if isinstance(key, tuple) else (key,)
        fin = g[~g.infinite]
        ku = int((fin[ver] & fin[uns]).sum())
        ks = int((fin[ver] & ~fin[uns]).sum())
        unres_all = fin[~fin[ver]]
        if proto:               # protocol rule: unverifiable forecasts whose target was reached are known safe
            ks += int(np.isfinite(unres_all.nstar_tgt).sum())
            unres = int((~np.isfinite(unres_all.nstar_tgt)).sum())
        else:
            unres = len(unres_all)
        n = len(fin)
        r = dict(zip(group_cols or ["group"], key))
        r.update(forecasts=len(g), infinite=int(g.infinite.sum()), finite=n, known_safe=ks, known_unsafe=ku,
                 unresolved=unres, verifiable_rate=ku / max(ku + int((fin[ver] & ~fin[uns]).sum()), 1),
                 lower=ku / n if n else np.nan, upper=(ku + unres) / n if n else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


out = []
for rule, ver, uns, proto in (("budget", "verifiable", "unsafe", False), ("protocol", "p_verifiable", "p_unsafe", True)):
    for gc in (["kind"], ["kind", "dataset"]):
        t = bounds_table(f, gc, ver, uns, proto)
        t.insert(0, "rule", rule)
        t.insert(1, "level", "+".join(gc))
        out.append(t)
bt = pd.concat(out, ignore_index=True)
bt.to_csv(os.path.join(OD, "bounds.csv"), index=False)
for r in bt.itertuples():
    tag = r.kind + ("" if pd.isna(getattr(r, "dataset", np.nan)) else "." + str(r.dataset))
    led.append((f"B.{r.rule}.{tag}", f"finite {r.finite}; known unsafe {r.known_unsafe}; known safe {r.known_safe}; "
                f"unresolved {r.unresolved}; infinite {r.infinite}; bounds {r.lower:.3f}-{r.upper:.3f}"))

inf = f[f.infinite].groupby("kind").agg(infinite=("sid", "size"),
                                        target_reached=("nstar_tgt", lambda x: int(np.isfinite(x).sum()))).reset_index()
inf.to_csv(os.path.join(OD, "infinite.csv"), index=False)
for r in inf.itertuples():
    led.append((f"B.infinite.{r.kind}", f"{r.infinite} infinite; target reached in {r.target_reached}"))

# ---- verifiable vs unverifiable (finite forecasts, budget rule)
fin = f[~f.infinite].copy()
fin["log2_fc"] = np.log2(np.maximum(fin.fc, 1e-9))
fin["log2_nmax"] = np.log2(fin.n_max)
vars_ = ["log2_fc", "log2_nmax", "e_val_128", "e_tgt_max", "c2st_auc", "c2st_adj", "ks_share", "pilot_width"]
rows = []
for kd in ["all"] + C.KINDS:
    g = fin if kd == "all" else fin[fin.kind == kd]
    for v in vars_:
        def diff(d, v=v):
            a, c = d[d.verifiable][v], d[~d.verifiable][v]
            return a.mean() - c.mean() if len(a) and len(c) else np.nan
        est, lo, hi, _ = C.cboot(g, diff, seed=21)
        rows.append(dict(kind=kd, variable=v, n_verifiable=int(g.verifiable.sum()), n_unverifiable=int((~g.verifiable).sum()),
                         mean_verifiable=g[g.verifiable][v].mean(), mean_unverifiable=g[~g.verifiable][v].mean(),
                         diff=est, lo=lo, hi=hi))
vv = pd.DataFrame(rows)
# share verifiable by classifier and benchmark
shares = fin.groupby(["kind", "learner"]).verifiable.mean().unstack()
shares.to_csv(os.path.join(OD, "verifiable_share_by_learner.csv"))
fin.groupby(["kind", "dataset"]).verifiable.mean().unstack().to_csv(os.path.join(OD, "verifiable_share_by_dataset.csv"))
vv.to_csv(os.path.join(OD, "verif_vs_unverif.csv"), index=False)
for r in vv.itertuples():
    led.append((f"B.verif_diff.{r.kind}.{r.variable}", f"{r.mean_verifiable:.3f} vs {r.mean_unverifiable:.3f}; diff "
                f"{r.diff:.3f} [{r.lo:.3f}, {r.hi:.3f}] (n {r.n_verifiable}/{r.n_unverifiable})"))

# ---- comparators: M1, M2, kappa-corrected M2 (kappa calibrated without boundary forecasts)
m2 = f.copy()
m1 = O.classify(b, "fc_M1")
kap = []
for d in sorted(b.dataset.unique()):
    idm = m2[(m2.kind == "id") & (m2.dataset != d) & m2.measurable_acc]
    kap.append((d, float(np.quantile(idm.nstar_tgt / idm.fc, 0.9))))
kap = dict(kap)
bk = b.copy()
bk["fc_kappa"] = bk.fc_M2 * bk.dataset.map(kap)
mk = O.classify(bk, "fc_kappa")
led += [(f"B.kappa.{d}", round(v, 3)) for d, v in kap.items()]
key = ["sid", "learner"]
J = m2[key + ["kind", "dataset", "family", "verifiable", "unsafe", "infinite"]].merge(
    m1[key + ["verifiable", "unsafe", "infinite"]], on=key, suffixes=("", "_M1")).merge(
    mk[key + ["verifiable", "unsafe", "infinite"]].rename(columns={"verifiable": "verifiable_k", "unsafe": "unsafe_k",
                                                                    "infinite": "infinite_k"}), on=key)
common_ = J[J.verifiable & J.verifiable_M1 & J.verifiable_k]
crow = []
for kd in ["all"] + C.KINDS:
    g = common_ if kd == "all" else common_[common_.kind == kd]
    r = dict(kind=kd, common_verifiable=len(g), unsafe_M2=int(g.unsafe.sum()), unsafe_M1=int(g.unsafe_M1.sum()),
             unsafe_kappa=int(g.unsafe_k.sum()))
    for a_, c_, nm, sd in (("unsafe_M1", "unsafe", "M1_minus_M2", 31), ("unsafe_k", "unsafe", "kappa_minus_M2", 32)):
        est, lo, hi, _ = C.cboot(g, lambda d, a=a_, c=c_: d[a].mean() - d[c].mean(), seed=sd)
        r[nm], r[nm + "_lo"], r[nm + "_hi"] = est, lo, hi
    for lab, df in (("M2", m2), ("M1", m1), ("kappa", mk)):
        gg = df if kd == "all" else df[df.kind == kd]
        t = bounds_table(gg, [], "verifiable", "unsafe")
        r[f"{lab}_finite"] = int(t.finite[0]); r[f"{lab}_bounds"] = f"{t.lower[0]:.3f}-{t.upper[0]:.3f}"
        r[f"{lab}_verifiable"] = int(gg.verifiable.sum()); r[f"{lab}_unsafe"] = int(gg[gg.verifiable].unsafe.sum())
    crow.append(r)
cp = pd.DataFrame(crow)
cp.to_csv(os.path.join(OD, "comparators.csv"), index=False)
for r in cp.to_dict("records"):
    for kk, v in r.items():
        if kk != "kind":
            led.append((f"B.comp.{r['kind']}.{kk}", v))
C.ledger_many(led, "13_Results/revision/B/*.csv", SCRIPT)
pd.set_option("display.width", 250)
print(bt[bt.level == "kind"].round(3).to_string(index=False))
print(bt[bt.level != "kind"].round(3).to_string(index=False))
print(inf.to_string(index=False))
print(vv[vv.kind.isin(["all", "lovo", "temporal"])].round(3).to_string(index=False))
print(shares.round(2))
print(kap)
print(cp.round(3).T.to_string())
