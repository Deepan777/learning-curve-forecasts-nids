"""Work package A: operational definition of an unsafe forecast (budget rule) and its sensitivity analyses.

Outputs in 13_Results/revision/A/:
  forecasts_budget.csv      one row per forecast: protocol and budget-rule outcomes, sensitivity classes, scores
  outcomes_by_kind.csv      per scenario type: counts and rates under each rule (with cluster-bootstrap intervals)
  sensitivity.csv           k in {1.5, 2, 3}, eps in {1%, 5%}, pilot n <= {64, 128, 256}: budget and protocol rule
  turnbull_km.csv           NPMLE (interval-censored) and Kaplan-Meier attainment summaries by scenario type
  scores.csv                AUROC (all; shifted), AURC, selective risk at 50 / 75 % coverage, by rule
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgA_budget.py"
OD = C.outdir("A")
led = []

# ---- check: the rebuilt forecasts reproduce v1.0.2
b = O.base()
f0 = C.forecasts().set_index(["sid", "learner"])
d = np.abs(np.log(b.set_index(["sid", "learner"]).fc_M2 / f0.fc_M2.reindex(b.set_index(["sid", "learner"]).index)))
assert np.nanmax(d[np.isfinite(d)]) < 1e-9, "forecast reproduction failed"

f = O.primary()
f.to_csv(os.path.join(OD, "forecasts_budget.csv"), index=False)
assert int(f[f.p_verifiable].p_unsafe.sum()) == 134 and int(f.p_verifiable.sum()) == 339

# ---- outcomes by scenario type
rows = []
for k in C.KINDS:
    g = f[f.kind == k]
    gv = g[g.verifiable]
    gp = g[g.p_verifiable]
    gm = g[g.measurable_acc]
    r = dict(kind=k, forecasts=len(g), infinite=int(g.infinite.sum()), boundary=int(g.boundary.sum()),
             measurable_excl_boundary=len(gm), within2=int(gm.within.sum()),
             verifiable_budget=len(gv), unsafe_budget=int(gv.unsafe.sum()),
             verifiable_protocol=len(gp), unsafe_protocol=int(gp.p_unsafe.sum()),
             unsafe_pessimistic=int(gv.unsafe_pess.sum()), unsafe_optimistic=int(gv.unsafe_opt.sum()),
             ic_safe=int((gv.ic_class == "safe").sum()), ic_unsafe=int((gv.ic_class == "unsafe").sum()),
             ic_undetermined=int((gv.ic_class == "undetermined").sum()),
             rules_disagree=int((gv.unsafe != gv.p_unsafe.reindex(gv.index)).sum()))
    for name, df, col, seed in (("within2", gm, "within", 11), ("unsafe_budget", gv, "unsafe", 12),
                                ("unsafe_protocol", gp, "p_unsafe", 13)):
        est, lo, hi, _ = C.cboot(df, lambda x, c=col: x[c].mean(), seed=seed)
        r[f"{name}_rate"], r[f"{name}_lo"], r[f"{name}_hi"] = est, lo, hi
    rows.append(r)
byk = pd.DataFrame(rows)
byk.to_csv(os.path.join(OD, "outcomes_by_kind.csv"), index=False)
for r in byk.to_dict("records"):
    for kk, vv in r.items():
        if kk != "kind":
            led.append((f"A.{r['kind']}.{kk}", vv))

# forecasts on which the two rules disagree
dis = f[(f.verifiable | f.p_verifiable) & ((f.unsafe != f.p_unsafe) | (f.verifiable != f.p_verifiable))]
dis[["sid", "learner", "kind", "fc", "budget", "n_max", "nstar_tgt", "e_tgt_at_B", "p_verifiable", "p_unsafe",
     "verifiable", "unsafe", "boundary"]].to_csv(os.path.join(OD, "rule_disagreements.csv"), index=False)
led.append(("A.rule_disagreements", len(dis)))

# ---- sensitivity grid
sens = []
for eps, pilot, k in [(0.01, 128, 2.0), (0.01, 128, 1.5), (0.01, 128, 3.0), (0.05, 128, 2.0), (0.01, 64, 2.0),
                      (0.01, 256, 2.0)]:
    g0 = O.classify(O.base(eps, pilot), "fc_M2", eps, k)
    for kd in C.KINDS:
        g = g0[g0.kind == kd]
        gv, gp, gm = g[g.verifiable], g[g.p_verifiable], g[g.measurable_acc]
        sens.append(dict(eps=eps, pilot=pilot, k=k, kind=kd, forecasts=len(g), measurable=len(gm),
                         within_share=gm.within.mean() if len(gm) else np.nan, verifiable_budget=len(gv),
                         unsafe_budget=int(gv.unsafe.sum()), unsafe_budget_share=gv.unsafe.mean() if len(gv) else np.nan,
                         verifiable_protocol=len(gp), unsafe_protocol=int(gp.p_unsafe.sum()),
                         unsafe_protocol_share=gp.p_unsafe.mean() if len(gp) else np.nan, boundary=int(g.boundary.sum())))
sens = pd.DataFrame(sens)
sens.to_csv(os.path.join(OD, "sensitivity.csv"), index=False)
for r in sens.itertuples():
    led.append((f"A.sens.eps{r.eps}_p{r.pilot}_k{r.k}.{r.kind}", f"{r.unsafe_budget}/{r.verifiable_budget}; within "
                f"{r.within_share:.3f} of {r.measurable}; protocol {r.unsafe_protocol}/{r.verifiable_protocol}"))

# ---- Turnbull (interval-censored first attainment) and Kaplan-Meier, by scenario type
tk = []
for kd in C.KINDS:
    g = f[f.kind == kd]
    L, U = g.ic_L.values.copy(), g.ic_U.values.copy()
    inner, s = O.turnbull(L, U)
    cdf = np.cumsum(s)
    med_t = inner[np.searchsorted(cdf, 0.5 - 1e-12)] if cdf[-1] >= 0.5 else (np.nan, np.inf)
    ev = np.isfinite(g.nstar_tgt.values)
    t = np.where(ev, g.nstar_tgt.values, g.n_max.values)
    ts, sv = O.km(t, ev)
    km_med = ts[np.flatnonzero(sv <= 0.5)[0]] if (sv <= 0.5).any() else np.inf
    km_reach_nmax = 1 - (sv[-1] if len(sv) else 1.0)
    tk.append(dict(kind=kd, forecasts=len(g), reached=int(ev.sum()),
                   turnbull_median_interval_lo=med_t[0], turnbull_median_interval_hi=med_t[1],
                   turnbull_mass_beyond_nmax=float(s[np.isinf(inner[:, 1])].sum()),
                   km_median=km_med, km_share_reached_by_last_event=km_reach_nmax))
tk = pd.DataFrame(tk)
tk.to_csv(os.path.join(OD, "turnbull_km.csv"), index=False)
for r in tk.to_dict("records"):
    for kk, vv in r.items():
        if kk != "kind":
            led.append((f"A.attain.{r['kind']}.{kk}", vv))

# ---- label-free scores under each rule (stored, prevalence-matched scores)
sc_rows = []
for rule, vcol, ucol in (("budget", "verifiable", "unsafe"), ("protocol", "p_verifiable", "p_unsafe")):
    v = f[f[vcol]].copy()
    v["u"] = v[ucol].astype(bool)
    for sig in C.A.SIGNALS:
        vv = v[np.isfinite(v[sig])]
        vs = vv[vv.kind != "id"]
        est, lo, hi, _ = C.cboot(vv, lambda d, s_=sig: C.A.auroc(d[s_], d.u), seed=6)
        es, los, his, _ = C.cboot(vs, lambda d, s_=sig: C.A.auroc(d[s_], d.u), seed=9)
        cov, risk = C.A.risk_coverage(vv[sig].values, vv.u.values)
        sc_rows.append(dict(rule=rule, signal=sig, n=len(vv), unsafe=int(vv.u.sum()), auroc=est, auroc_lo=lo,
                            auroc_hi=hi, n_shift=len(vs), unsafe_shift=int(vs.u.sum()), auroc_shift=es,
                            auroc_shift_lo=los, auroc_shift_hi=his, aurc=float(np.mean(risk)),
                            risk_cov50=float(risk[int(np.ceil(0.5 * len(risk))) - 1]),
                            risk_cov75=float(risk[int(np.ceil(0.75 * len(risk))) - 1])))
scores = pd.DataFrame(sc_rows)
scores.to_csv(os.path.join(OD, "scores.csv"), index=False)
for r in scores.itertuples():
    led.append((f"A.scores.{r.rule}.{r.signal}", f"AUROC {r.auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}] (n={r.n}, "
                f"unsafe {r.unsafe}); shifted {r.auroc_shift:.3f} [{r.auroc_shift_lo:.3f}, {r.auroc_shift_hi:.3f}] "
                f"(n={r.n_shift}, unsafe {r.unsafe_shift}); AURC {r.aurc:.3f}; risk@50 {r.risk_cov50:.3f}; "
                f"risk@75 {r.risk_cov75:.3f}"))

C.ledger_many(led, "13_Results/revision/A/*.csv", SCRIPT)
pd.set_option("display.width", 250)
print(byk.T.to_string())
print(sens.round(3).to_string(index=False))
print(tk.to_string(index=False))
print(scores.round(3).to_string(index=False))
print("rule disagreements:", len(dis))
print(dis[["sid", "learner", "fc", "budget", "e_tgt_at_B", "p_unsafe", "unsafe", "p_verifiable", "verifiable"]].to_string(index=False))
