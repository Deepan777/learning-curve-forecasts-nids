"""Work package H: dependence, weighting and generalisation across benchmarks.

Outputs in 13_Results/revision/H/:
  per_benchmark.csv   accuracy and unsafe rate (budget and protocol rule) per scenario type and benchmark, with
                      dataset-family cluster-bootstrap intervals within the benchmark, and bounds (package B)
  weighting.csv       pooled, family-weighted (mean of dataset-family rates) and benchmark-weighted rates
  lobo.csv            pooled rates with each benchmark omitted in turn
  excess.csv          excess unsafe rate over matched in-distribution controls (families present in both types):
                      pooled, family-weighted, and with each benchmark omitted
  units.csv           forecasts, verifiable forecasts, dataset-family clusters and benchmarks per scenario type
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgH_weighting.py"
OD = C.outdir("H")
f = O.primary()
f["fam"] = C.cluster_ids(f)
led = []
OUTS = (("within2", "measurable_acc", "within"), ("unsafe_budget", "verifiable", "unsafe"),
        ("unsafe_protocol", "p_verifiable", "p_unsafe"))

# ---- per benchmark
rows = []
for (kd, d), g in f.groupby(["kind", "dataset"]):
    r = dict(kind=kd, dataset=d, forecasts=len(g), families=g.fam.nunique())
    for name, den, num in OUTS:
        gg = g[g[den]]
        est, lo, hi, _ = C.cboot(gg, lambda x, c=num: x[c].mean(), seed=51)
        r[f"{name}_k"], r[f"{name}_n"] = int(gg[num].sum()), len(gg)
        r[f"{name}"], r[f"{name}_lo"], r[f"{name}_hi"] = est, lo, hi
    rows.append(r)
pb = pd.DataFrame(rows)
pb.to_csv(os.path.join(OD, "per_benchmark.csv"), index=False)
for r in pb.itertuples():
    led.append((f"H.bench.{r.kind}.{r.dataset}", f"within2 {r.within2_k}/{r.within2_n}; unsafe budget "
                f"{r.unsafe_budget_k}/{r.unsafe_budget_n} [{r.unsafe_budget_lo:.3f}, {r.unsafe_budget_hi:.3f}]; "
                f"protocol {r.unsafe_protocol_k}/{r.unsafe_protocol_n}"))


def rates(g, den, num):
    gg = g[g[den]]
    if not len(gg):
        return np.nan, np.nan, np.nan
    pooled = gg[num].mean()
    fam = gg.groupby("fam")[num].mean().mean()
    bench = gg.groupby("dataset")[num].mean().mean()
    return pooled, fam, bench


# ---- weighting and leave-one-benchmark-out
wrows, lrows = [], []
for kd in C.KINDS:
    g = f[f.kind == kd]
    for name, den, num in OUTS:
        p, fm, bm = rates(g, den, num)
        wrows.append(dict(kind=kd, outcome=name, pooled=p, family_weighted=fm, benchmark_weighted=bm,
                          n=int(g[den].sum()), families=g[g[den]].fam.nunique(), benchmarks=g[g[den]].dataset.nunique()))
        for d in sorted(g.dataset.unique()):
            gd = g[g.dataset != d]
            p2, fm2, _ = rates(gd, den, num)
            lrows.append(dict(kind=kd, outcome=name, omitted=d, pooled=p2, family_weighted=fm2, n=int(gd[den].sum())))
W, L = pd.DataFrame(wrows), pd.DataFrame(lrows)
W.to_csv(os.path.join(OD, "weighting.csv"), index=False)
L.to_csv(os.path.join(OD, "lobo.csv"), index=False)
for r in W.itertuples():
    led.append((f"H.weight.{r.kind}.{r.outcome}", f"pooled {r.pooled:.3f}; family {r.family_weighted:.3f}; benchmark "
                f"{r.benchmark_weighted:.3f} (n {r.n}, families {r.families}, benchmarks {r.benchmarks})"))
for (kd, o), g in L.groupby(["kind", "outcome"]):
    led.append((f"H.lobo.{kd}.{o}", "; ".join(f"without {x.omitted} {x.pooled:.3f} (n {x.n})" for x in g.itertuples())))

# ---- excess risk over matched in-distribution controls (budget rule)
erows = []
for kd in ["temporal", "benign", "lovo"]:
    for rule, den, num in (("budget", "verifiable", "unsafe"), ("protocol", "p_verifiable", "p_unsafe")):
        fams = set(f[f.kind == kd].fam)
        both = f[f.kind.isin(["id", kd]) & f.fam.isin(fams) & f[den]]

        def diff(d, kd=kd, num=num):
            return d[d.kind == kd][num].mean() - d[d.kind == "id"][num].mean()

        def diff_fam(d, kd=kd, num=num):
            a = d[d.kind == kd].groupby("fam")[num].mean()
            b_ = d[d.kind == "id"].groupby("fam")[num].mean()
            k = a.index.intersection(b_.index)
            return (a[k] - b_[k]).mean() if len(k) else np.nan
        est, lo, hi, _ = C.cboot(both, diff, seed=61)
        estf, lof, hif, _ = C.cboot(both, diff_fam, seed=62)
        r = dict(kind=kd, rule=rule, n=len(both), families=both.fam.nunique(), pooled=est, lo=lo, hi=hi,
                 family_weighted=estf, fw_lo=lof, fw_hi=hif)
        for d in sorted(both.dataset.unique()):
            r[f"without_{d}"] = diff(both[both.dataset != d])
        erows.append(r)
E = pd.DataFrame(erows)
E.to_csv(os.path.join(OD, "excess.csv"), index=False)
for r in E.to_dict("records"):
    led.append((f"H.excess.{r['rule']}.{r['kind']}", "; ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                               for k, v in r.items() if k not in ("kind", "rule"))))

# ---- effective units
urows = []
for kd in C.KINDS:
    g = f[f.kind == kd]
    urows.append(dict(kind=kd, forecasts=len(g), scenarios=g.sid.nunique(), verifiable=int(g.verifiable.sum()),
                      clusters_all=g.fam.nunique(), clusters_verifiable=g[g.verifiable].fam.nunique(),
                      benchmarks=g.dataset.nunique()))
U = pd.DataFrame(urows)
U.to_csv(os.path.join(OD, "units.csv"), index=False)
for r in U.to_dict("records"):
    led.append((f"H.units.{r['kind']}", "; ".join(f"{k} {v}" for k, v in r.items() if k != "kind")))
C.ledger_many(led, "13_Results/revision/H/*.csv", SCRIPT)
pd.set_option("display.width", 250)
print(pb[["kind", "dataset", "families", "within2_k", "within2_n", "unsafe_budget_k", "unsafe_budget_n",
          "unsafe_budget_lo", "unsafe_budget_hi"]].round(3).to_string(index=False))
print(W.round(3).to_string(index=False))
print(L[L.outcome == "unsafe_budget"].round(3).to_string(index=False))
print(E.round(3).to_string(index=False))
print(U.to_string(index=False))
