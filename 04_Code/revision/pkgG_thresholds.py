"""Work package G: transfer of abstention thresholds across benchmarks (leave-one-dataset-out, LODO).

For each score and rule:
  folds.csv        per held-out benchmark: fitted cutoff, eligible (all; shifted), accepted (all; shifted), unsafe among
                   accepted (all; shifted), coverage; empirical-risk cutoff (largest cutoff with selective risk <= 10%
                   on the three calibration benchmarks, as in the manuscript)
  nested.csv       nested cluster bootstrap (2,000 draws): dataset-family clusters resampled within each benchmark, cutoff
                   re-selected on the resampled calibration benchmarks and applied to the resampled held-out benchmark;
                   95% intervals of coverage and selective risk per fold and pooled
  riskctrl.csv     risk-controlling cutoffs: largest cutoff on the calibration benchmarks whose Clopper-Pearson upper
                   bound (delta = 0.05) on selective risk is <= 10%, by fixed-sequence testing over a coarse grid of
                   calibration coverages (5% steps) in increasing order, starting at the smallest cutoff that accepts at
                   least 29 forecasts, stopping at the first failure; also with the number of dataset-family clusters
                   among the accepted forecasts as the effective sample size
Usage: run(f, scores, tag) with f = forecast table holding the columns verifiable / unsafe (or p_*) and the scores.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

import common as C

SCRIPT = "04_Code/revision/pkgG_thresholds.py"
TARGET, DELTA = 0.10, 0.05
MAIN = ["ks_share", "c2st_adj"]


def emp_cutoff(s, u, target=TARGET):
    """Largest cutoff t (a value of s) with mean(u[s <= t]) <= target; -inf if none."""
    o = np.argsort(s, kind="stable")
    ss, uu = s[o], u[o].astype(float)
    cum = np.cumsum(uu) / np.arange(1, len(uu) + 1)
    # only cutoffs at the last position of tied values
    last = np.r_[ss[1:] != ss[:-1], True]
    ok = (cum <= target) & last
    return ss[ok].max() if ok.any() else -np.inf


def cp_upper(k, n, delta=DELTA):
    return 1.0 if n == 0 else (1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k)))


def rc_cutoff(s, u, clusters, eff=False, m0=29):
    """Fixed-sequence risk-controlling cutoff on a 5% coverage grid. Returns cutoff (-inf = abstain on all)."""
    o = np.argsort(s, kind="stable")
    ss = s[o]
    grid = sorted(set(ss[min(len(ss) - 1, int(np.ceil(q * len(ss))) - 1)] for q in np.arange(0.05, 1.0001, 0.05)))
    grid = [t for t in grid if (s <= t).sum() >= m0]
    best = -np.inf
    for t in grid:
        acc = s <= t
        k, n = int(u[acc].sum()), int(acc.sum())
        if eff:
            n_eff = len(np.unique(clusters[acc]))
            k, n = int(round(n_eff * k / n)), n_eff
        if cp_upper(k, n) <= TARGET:
            best = t
        else:
            break
    return best


def folds(v, sig, method="emp"):
    rows = []
    for d in sorted(v.dataset.unique()):
        tr, te = v[v.dataset != d], v[v.dataset == d]
        s, u = tr[sig].values, tr.u.values
        if method == "emp":
            t = emp_cutoff(s, u)
        else:
            t = rc_cutoff(s, u, C.cluster_ids(tr), eff=(method == "rc_eff"))
        acc = te[te[sig] <= t]
        sh, ash = te[te.kind != "id"], acc[acc.kind != "id"]
        rows.append(dict(signal=sig, method=method, heldout=d, cutoff=t, eligible=len(te), eligible_shift=len(sh),
                         accepted=len(acc), accepted_shift=len(ash), accepted_id=int((acc.kind == "id").sum()),
                         unsafe_acc=int(acc.u.sum()), unsafe_acc_shift=int(ash.u.sum()),
                         coverage=len(acc) / len(te), risk=acc.u.mean() if len(acc) else np.nan))
    return pd.DataFrame(rows)


def nested(v, sig, b=2000, seed=0):
    rng = np.random.default_rng(seed)
    ds = sorted(v.dataset.unique())
    groups = {d: {k: g for k, g in v[v.dataset == d].groupby(C.cluster_ids(v[v.dataset == d]))} for d in ds}
    res = {d: [] for d in ds}
    pooled = []
    for _ in range(b):
        bs = {}
        for d in ds:
            ks = list(groups[d])
            pick = rng.choice(len(ks), len(ks), replace=True)
            bs[d] = pd.concat([groups[d][ks[i]] for i in pick])
        acc_all, un_all = 0, 0
        for d in ds:
            tr = pd.concat([bs[x] for x in ds if x != d])
            t = emp_cutoff(tr[sig].values, tr.u.values)
            te = bs[d]
            a = te[sig].values <= t
            res[d].append((a.mean(), te.u.values[a].mean() if a.any() else np.nan))
            acc_all += a.sum(); un_all += te.u.values[a].sum()
        pooled.append((acc_all / sum(len(bs[d]) for d in ds), un_all / acc_all if acc_all else np.nan))
    rows = []
    for d in ds + ["pooled"]:
        arr = np.array(pooled if d == "pooled" else res[d], float)
        cov, risk = arr[:, 0], arr[:, 1]
        rk = risk[np.isfinite(risk)]
        rows.append(dict(signal=sig, heldout=d, cov_lo=np.percentile(cov, 2.5), cov_hi=np.percentile(cov, 97.5),
                         risk_lo=np.percentile(rk, 2.5) if len(rk) else np.nan,
                         risk_hi=np.percentile(rk, 97.5) if len(rk) else np.nan,
                         share_draws_no_acceptance=float(np.mean(~np.isfinite(risk)))))
    return pd.DataFrame(rows)


def run(f, scores, tag, rule_cols=(("budget", "verifiable", "unsafe"), ("protocol", "p_verifiable", "p_unsafe")),
        nested_b=2000):
    od = C.outdir(os.path.join("G", tag))
    allf, alln, allr, led = [], [], [], []
    for rule, vc, uc in rule_cols:
        v0 = f[f[vc]].copy()
        v0["u"] = v0[uc].astype(bool).values
        for sig in scores:
            v = v0[np.isfinite(v0[sig])]
            for method in ("emp", "rc", "rc_eff"):
                t = folds(v, sig, method)
                t.insert(0, "rule", rule)
                allf.append(t)
                acc, un = t.accepted.sum(), t.unsafe_acc.sum()
                led.append((f"G.{tag}.{rule}.{sig}.{method}.pooled",
                            f"accepted {acc}/{t.eligible.sum()} ({acc / t.eligible.sum():.3f}); unsafe {un} "
                            f"({un / acc if acc else float('nan'):.3f}); shifted accepted {t.accepted_shift.sum()}, "
                            f"unsafe {t.unsafe_acc_shift.sum()}"))
                for r in t.itertuples():
                    led.append((f"G.{tag}.{rule}.{sig}.{method}.{r.heldout}",
                                f"cutoff {r.cutoff:.4g}; eligible {r.eligible} (shift {r.eligible_shift}); accepted "
                                f"{r.accepted} (shift {r.accepted_shift}); unsafe {r.unsafe_acc} (shift "
                                f"{r.unsafe_acc_shift})"))
            if sig in MAIN or rule == "budget":
                nb = nested(v, sig, b=nested_b if sig in MAIN else 500, seed=41)
                nb.insert(0, "rule", rule)
                alln.append(nb)
                for r in nb.itertuples():
                    led.append((f"G.{tag}.{rule}.{sig}.nested.{r.heldout}",
                                f"coverage {r.cov_lo:.3f}-{r.cov_hi:.3f}; risk {r.risk_lo:.3f}-{r.risk_hi:.3f}; "
                                f"draws without acceptance {r.share_draws_no_acceptance:.3f}"))
    F = pd.concat(allf, ignore_index=True)
    F.to_csv(os.path.join(od, "folds.csv"), index=False)
    N = pd.concat(alln, ignore_index=True)
    N.to_csv(os.path.join(od, "nested.csv"), index=False)
    C.ledger_many(led, f"13_Results/revision/G/{tag}/*.csv", SCRIPT)
    return F, N


if __name__ == "__main__":
    import outcomes as O
    f = O.primary()
    F, N = run(f, C.A.SIGNALS, "prevmatched")
    pd.set_option("display.width", 250)
    print(F[F.signal.isin(MAIN)].round(3).to_string(index=False))
    print(N[N.signal.isin(MAIN)].round(3).to_string(index=False))
    print(F[(F.method == "emp") & (F.rule == "budget")].groupby("signal")[["accepted", "unsafe_acc", "eligible"]].sum())
