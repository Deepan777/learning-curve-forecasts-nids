"""Post hoc checks of the forecast definitions (added November 2026; descriptive, not part of the protocol).

Reads 09_Statistical_Analysis/shift/forecasts.csv and writes 06_Experiments/audit/forecast_definitions.csv:
  degenerate   primary outcomes after excluding forecasts below the smallest evaluated size, for which equation (7)
               reports "unsafe" although the target was reached at that size (left-censored requirement)
  direct       unsafe rate when the target error is read directly at twice the forecast instead of through n*
  extrap       extrapolation component log2(n_hat / n*_src) without conditioning on the target being reached
  protocol     false-assurance counts under the protocol wording and under the analysis definition
  dataset_boot intervals from the dataset-level bootstrap named as a sensitivity analysis in the protocol
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from lcurve import config  # noqa: E402
from shiftfc import analysis, scenarios  # noqa: E402

OUT = os.path.join(config.PROJECT_ROOT, "06_Experiments", "audit", "forecast_definitions.csv")
SIGS = ["ks_share", "conf_drop", "disagree_delta", "c2st_auc", "c2st_adj", "pilot_width"]
KINDS = ["id", "temporal", "benign", "lovo"]


def unsafe_at_double(c, f):
    m = c.groupby(["sid", "learner", "n"]).be_tgt.mean()
    out = []
    for r in f.itertuples():
        x = 2 * r.fc_M2
        if not r.verifiable or x < 4:
            out.append(np.nan)
            continue
        g = m.loc[(r.sid, r.learner)]
        out.append(float(np.interp(np.log(x), np.log(g.index.values.astype(float)), g.values)) > analysis.EPS)
    return out


def summary(f, group, rows):
    for k, g in f.groupby("kind"):
        gm, gv = g[g.category == "measurable"], g[g.verifiable]
        fail = g[((g.category == "measurable") & ~g.within2) | g.category.isin(["false_assurance", "conservative_miss"])]
        under = fail.category.eq("false_assurance") | (fail.category.eq("measurable") & (fail.log2_ratio < -1))
        rows += [dict(group=group, kind=k, metric="within2_measurable", value=gm.within2.mean(), n=len(gm)),
                 dict(group=group, kind=k, metric="unsafe_verifiable", value=gv.unsafe.mean(), n=len(gv)),
                 dict(group=group, kind=k, metric="failures_underestimate", value=int(under.sum()), n=len(fail))]
    v = f[f.verifiable]
    rows.append(dict(group=group, kind="all", metric="unsafe_verifiable", value=v.unsafe.mean(), n=len(v)))
    for s in SIGS:
        rows.append(dict(group=group, kind="all", metric=f"auroc_{s}", value=analysis.auroc(v[s], v.unsafe), n=len(v)))
        r = analysis.lodo_threshold(v, s)
        rows.append(dict(group=group, kind="all", metric=f"lodo_coverage_{s}", value=r.accepted.sum() / r.n.sum(), n=int(r.n.sum())))
        rows.append(dict(group=group, kind="all", metric=f"lodo_unsafe_{s}", value=r.unsafe_accepted.sum() / max(r.accepted.sum(), 1), n=int(r.accepted.sum())))


def main():
    f = pd.read_csv(os.path.join(analysis.STAT, "forecasts.csv"), keep_default_na=False, na_values=[""])
    f = f[f.primary.astype(str) == "True"].copy()
    for col in ("within2", "verifiable", "unsafe"):
        f[col] = f[col].astype(str) == "True"
    rows = []
    summary(f, "primary", rows)
    deg = f.fc_M2 < 4
    for r in f[deg].itertuples():
        rows.append(dict(group="degenerate_forecast", kind=r.kind, metric=f"{r.sid}|{r.learner}", value=r.fc_M2, n=r.nstar_tgt))
    summary(f[~deg], "excluding_below_smallest_size", rows)

    c, _ = analysis.load()
    f["direct"] = unsafe_at_double(c[c.sid.isin(f.sid)], f)
    for k, g in f[f.verifiable & ~deg].groupby("kind"):
        rows.append(dict(group="direct_error_at_2fc", kind=k, metric="unsafe_verifiable", value=g.direct.astype(float).mean(), n=len(g)))
    nm = c[c.sid.isin(f.sid)].groupby(["sid", "learner", "n"]).be_tgt.mean().groupby(["sid", "learner"]).apply(lambda s: bool((np.diff(s.values) > 0).any()))
    rows.append(dict(group="direct_error_at_2fc", kind="all", metric="target_curves_not_monotone", value=int(nm.sum()), n=len(nm)))

    for k, g in f.groupby("kind"):
        a = g[np.isfinite(g.fc_M2) & np.isfinite(g.nstar_src)]
        x = np.log2(a.fc_M2 / a.nstar_src)
        rows += [dict(group="extrap", kind=k, metric="median_log2_fc_over_src", value=x.median(), n=len(a)),
                 dict(group="extrap", kind=k, metric="q25", value=x.quantile(.25), n=len(a)),
                 dict(group="extrap", kind=k, metric="q75", value=x.quantile(.75), n=len(a)),
                 dict(group="extrap", kind=k, metric="share_within_factor_2", value=(np.abs(x) <= 1).mean(), n=len(a)),
                 dict(group="extrap", kind=k, metric="source_requirement_not_reached", value=int((~np.isfinite(g.nstar_src)).sum()), n=len(g))]
        b = a[~np.isfinite(a.nstar_tgt)]
        if len(b):
            rows.append(dict(group="extrap", kind=k, metric="median_log2_fc_over_src_target_never", value=np.log2(b.fc_M2 / b.nstar_src).median(), n=len(b)))
        gv = g[g.verifiable]
        rows.append(dict(group="never_reached", kind=k, metric="unsafe_with_target_never_reached", value=int((gv.unsafe & ~np.isfinite(gv.nstar_tgt)).sum()), n=int(gv.unsafe.sum())))

    fc_in = np.isfinite(f.fc_M2) & (f.fc_M2 <= f.n_max)
    proto = fc_in & ((~np.isfinite(f.nstar_tgt) & (f.n_max >= 2 * f.fc_M2)) | (np.isfinite(f.nstar_tgt) & (f.nstar_tgt > 2 * f.fc_M2)))
    for k, g in f.groupby("kind"):
        rows += [dict(group="protocol", kind=k, metric="false_assurance_protocol_wording", value=int(proto[g.index].sum()), n=len(g)),
                 dict(group="protocol", kind=k, metric="false_assurance_analysis", value=int((g.category == "false_assurance").sum()), n=len(g))]

    for k, g in f.groupby("kind"):
        gv, gm = g[g.verifiable], g[g.category == "measurable"]
        rows.append(dict(group="clusters", kind=k, metric="dataset_family_clusters_verifiable", value=gv.groupby(["dataset", "family"]).ngroups, n=gv.dataset.nunique()))
        if gv.dataset.nunique() > 1:
            e, lo, hi, _ = analysis.cboot(gv, lambda d: d.unsafe.mean(), seed=5, level="dataset")
            rows.append(dict(group="dataset_boot", kind=k, metric="unsafe_verifiable", value=e, ci_lo=lo, ci_hi=hi, n=len(gv)))
        if gm.dataset.nunique() > 1:
            e, lo, hi, _ = analysis.cboot(gm, lambda d: d.within2.mean(), seed=1, level="dataset")
            rows.append(dict(group="dataset_boot", kind=k, metric="within2_measurable", value=e, ci_lo=lo, ci_hi=hi, n=len(gm)))
    v = f[f.verifiable]
    for s in ("ks_share", "conf_drop"):
        e, lo, hi, _ = analysis.cboot(v, lambda d, s_=s: analysis.auroc(d[s_], d.unsafe), seed=6, level="dataset")
        rows.append(dict(group="dataset_boot", kind="all", metric=f"auroc_{s}", value=e, ci_lo=lo, ci_hi=hi, n=len(v)))

    for k, g in f.groupby("sid").first().groupby("kind"):
        for s in ("ks_share", "c2st_auc", "c2st_adj", "conf_drop", "disagree_delta"):
            rows.append(dict(group="score_median_by_kind", kind=k, metric=s, value=g[s].median(), n=len(g)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 70)
    print(d.to_string())


if __name__ == "__main__":
    main()
