"""Work package C: target error at the largest evaluated sizes, for forecasts whose mean target error never reached 1%.

Per forecast, from the per-repeat target curves (bootstrap over repeats, 2,000 draws):
  d_last      change in log2 mean error over the last doubling (n_max/2 -> n_max)
  slope3      least-squares slope of log2 mean error on log2 n over the last three evaluated sizes
  dpp2        absolute change in percentage points over the last two doublings (n_max/4 -> n_max)
Classification (fixed before the counts were looked at):
  no_decline      the 95% interval of slope3 includes 0 or lies above it
  slow_decline    slope3 interval below 0, but at the point estimate 1% would need more than three further doublings
                  (beyond 8 x n_max)
  fast_decline    slope3 interval below 0 and 1% plausibly within three doublings
  weak evidence flag: n_max <= 1,024
Outputs: 13_Results/revision/C/plateau_per_forecast.csv, plateau_summary.csv
"""
import os

import numpy as np
import pandas as pd

import common as C

SCRIPT = "04_Code/revision/pkgC_plateau.py"
OD = C.outdir("C")
f = C.forecasts()
mc = C.mean_curves()
rng = np.random.default_rng(2026)
FLOOR = 1e-4
rows = []
for r in f[~np.isfinite(f.nstar_tgt)].itertuples():
    n, ev, et, T, V = mc[(r.sid, r.learner)]
    k = len(n)
    x3 = np.log2(n[-3:])

    def stats(M):
        m = np.maximum(M.mean(0), FLOOR)
        y = np.log2(m)
        return y[-1] - y[-2], np.polyfit(x3, y[-3:], 1)[0], 100 * (m[-1] - m[-3])

    d0, s0, p0 = stats(T)
    draws = np.array([stats(T[rng.integers(0, T.shape[0], T.shape[0])]) for _ in range(2000)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    e_max = max(et[-1], FLOOR)
    need = (np.log2(e_max) - np.log2(C.EPS)) / (-s0) if s0 < 0 else np.inf
    if hi[1] >= 0:
        cls = "no_decline"
    elif need > 3:
        cls = "slow_decline"
    else:
        cls = "fast_decline"
    rows.append(dict(sid=r.sid, learner=r.learner, kind=r.kind, dataset=r.dataset, n_max=n[-1], e_tgt_max=et[-1],
                     d_last=d0, d_last_lo=lo[0], d_last_hi=hi[0], slope3=s0, slope3_lo=lo[1], slope3_hi=hi[1],
                     dpp2=p0, dpp2_lo=lo[2], dpp2_hi=hi[2], doublings_needed=need, cls=cls,
                     weak=bool(n[-1] <= 1024)))
pf = pd.DataFrame(rows)
pf.to_csv(os.path.join(OD, "plateau_per_forecast.csv"), index=False)
sm = []
for kd in C.KINDS:
    g = pf[pf.kind == kd]
    r = dict(kind=kd, never_reached=len(g))
    for c in ("no_decline", "slow_decline", "fast_decline"):
        r[c] = int((g.cls == c).sum())
        r[c + "_strong"] = int(((g.cls == c) & ~g.weak).sum())
    r["weak_nmax_le_1024"] = int(g.weak.sum())
    r["median_abs_dpp2"] = float(np.median(np.abs(g.dpp2))) if len(g) else np.nan
    r["q90_abs_dpp2"] = float(np.quantile(np.abs(g.dpp2), 0.9)) if len(g) else np.nan
    r["e_tgt_max_range"] = f"{100 * g.e_tgt_max.min():.1f}-{100 * g.e_tgt_max.max():.1f}" if len(g) else ""
    r["e_tgt_max_median"] = float(100 * g.e_tgt_max.median()) if len(g) else np.nan
    r["nmax_range"] = f"{int(g.n_max.min())}-{int(g.n_max.max())}" if len(g) else ""
    sm.append(r)
sm = pd.DataFrame(sm)
sm.to_csv(os.path.join(OD, "plateau_summary.csv"), index=False)
C.ledger_many([(f"C.{r['kind']}.{k}", v) for r in sm.to_dict("records") for k, v in r.items() if k != "kind"],
              "13_Results/revision/C/plateau_summary.csv", SCRIPT)
pd.set_option("display.width", 250)
print(sm.to_string(index=False))
print(pf.groupby(["kind", "dataset", "cls"]).size().unstack(fill_value=0))
