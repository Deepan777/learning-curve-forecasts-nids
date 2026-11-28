"""Aggregation of the tier-2 outputs (13_Results/revision/tier2/<sid>/rep<r>.pkl) into work packages E, F, J, K, L1, D3, I3.

  python tier2_analysis.py [E F J K L1 D3 I3]     (default: all)
Outputs in 13_Results/revision/<package>/ and ledger rows.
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

SCRIPT = "04_Code/revision/tier2_analysis.py"
T2 = os.path.join(C.OUT, "tier2")
EPS = C.EPS
_D = {}


def load(part):
    if part not in _D:
        fs = glob.glob(os.path.join(T2, "*", "rep*.pkl"))
        parts = []
        for f in fs:
            d = pd.read_pickle(f)[part]
            if "sid" not in d.columns:             # some parts are stored without their keys: take them from the path
                d = d.assign(sid=os.path.basename(os.path.dirname(f)),
                             rep=int(os.path.basename(f)[3:-4]))
            parts.append(d)
        _D[part] = pd.concat(parts, ignore_index=True)
    return _D[part]


def meta():
    f = O.primary()
    return f


def budget_unsafe(fc, n, e, k=2.0):
    """Budget-rule outcome for forecast fc against mean curve (n, e): (verifiable, unsafe, B)."""
    if not np.isfinite(fc):
        return False, False, np.inf
    B = max(O.N_MIN, math.ceil(k * fc - 1e-9))
    if B > n[-1]:
        return False, False, B
    return True, bool(O._err_at(n, e, B) > EPS), B


def pilot_fc(n, e, e0, pilot=128):
    sel = n <= pilot
    if sel.sum() < 5:
        return np.nan
    p, _, _ = fit(n[sel], e[sel], e0, "M2")
    return invert("M2", p, EPS)


# ------------------------------------------------------------------------------------------------------------- E
def pkg_E():
    cv = load("curves")
    f = meta()
    led, rows = [], []
    for (sid, L), g in cv.groupby(["sid", "learner"]):
        A, B_ = g[g.rep < 5], g[g.rep >= 5]
        mA1 = A.groupby("n").be_val_h1.mean(); mB2 = B_.groupby("n").be_val_h2.mean()
        mB2p = B_.groupby("n").be_val_h2.mean(); mA1s = A.groupby("n").be_val_h1.mean()
        e0 = 1.0 / (2 * g.n_val_a_h1.iloc[0]) if g.n_val_a_h1.iloc[0] > 0 else 0.0
        n = mA1.index.values.astype(float)
        fA = pilot_fc(n, mA1.values, e0); sB = nstar(n, mB2.values, EPS)
        fB = pilot_fc(n, mB2p.values, e0); sA = nstar(n, mA1s.values, EPS)
        r1 = np.log2(fA / sB) if np.isfinite(fA) and np.isfinite(sB) and fA > 0 else np.nan
        r2 = np.log2(fB / sA) if np.isfinite(fB) and np.isfinite(sA) and fB > 0 else np.nan
        both = [x for x in (r1, r2) if np.isfinite(x)]
        rows.append(dict(sid=sid, learner=L, ratio_cf=np.mean(both) if len(both) == 2 else np.nan,
                         n_finite=len(both), nstar_src_cf=np.exp(np.mean(np.log([sA, sB]))) if np.isfinite(sA) and np.isfinite(sB) else np.nan))
    E = pd.DataFrame(rows).merge(f[["sid", "learner", "kind", "fc", "nstar_src", "nstar_tgt", "boundary"]],
                                 on=["sid", "learner"])
    E["ratio_orig"] = np.where(np.isfinite(E.fc) & np.isfinite(E.nstar_src) & (E.fc > 0),
                               np.log2(E.fc / E.nstar_src), np.nan)
    od = C.outdir("E")
    E.to_csv(os.path.join(od, "crossfit_per_forecast.csv"), index=False)
    s = []
    for kd in C.KINDS:
        g = E[(E.kind == kd) & ~E.boundary]
        a, b = g.ratio_cf.dropna(), g.ratio_orig.dropna()
        sh = g[np.isfinite(g.nstar_src_cf) & np.isfinite(g.nstar_tgt)]
        s.append(dict(kind=kd, n_cf=len(a), median_cf=a.median(), q25_cf=a.quantile(0.25), q75_cf=a.quantile(0.75),
                      within2_cf=float((a.abs() <= 1).mean()), n_orig=len(b), median_orig=b.median(),
                      within2_orig=float((b.abs() <= 1).mean()),
                      shift_median_cf=float(np.median(np.log2(sh.nstar_src_cf / sh.nstar_tgt))) if len(sh) else np.nan,
                      n_shift=len(sh)))
    S_ = pd.DataFrame(s)
    S_.to_csv(os.path.join(od, "crossfit_summary.csv"), index=False)
    led += [(f"E.{r['kind']}.{k}", v) for r in S_.to_dict("records") for k, v in r.items() if k != "kind"]
    C.ledger_many(led, "13_Results/revision/E/crossfit_summary.csv", SCRIPT)
    print(S_.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------------------- F
def pkg_F():
    import pkgG_thresholds as G
    cv, sg = load("curves"), load("signals")
    f = meta()
    od = C.outdir("F")
    led = []
    # target curves on the evaluation part; budget-rule unsafe indicator; agreement with the full target set
    ev = cv.groupby(["sid", "learner", "n"]).be_tgt_eval.mean().reset_index()
    rows = []
    for (sid, L), g in ev.groupby(["sid", "learner"]):
        n, e = g.n.values.astype(float), g.be_tgt_eval.values
        r = f[(f.sid == sid) & (f.learner == L)].iloc[0]
        v, u, B = budget_unsafe(r.fc, n, e)
        rows.append(dict(sid=sid, learner=L, verifiable_eval=v, unsafe_eval=u, nstar_tgt_eval=nstar(n, e, EPS)))
    fe = f.merge(pd.DataFrame(rows), on=["sid", "learner"])
    agree = fe[fe.verifiable & fe.verifiable_eval]
    led.append(("F1.agreement_unsafe_full_vs_eval", f"{int((agree.unsafe == agree.unsafe_eval).sum())}/{len(agree)}"))
    led.append(("F1.unsafe_eval_counts", "; ".join(f"{k} {int(g.unsafe_eval.sum())}/{int(g.verifiable_eval.sum())}"
                                                   for k, g in fe[fe.verifiable_eval].groupby("kind"))))
    # label-blind scores (mean over repeats), plus pilot width from the stored table
    lb = sg[sg["sample"] == "labelblind"].groupby("sid")[["c2st_auc", "c2st_adj", "ks_share", "disagree_delta",
                                                         "conf_drop", "true_attack_share", "pi_hat"]].mean()
    lb.columns = [c + "_lb" for c in lb.columns]
    fe = fe.merge(lb.reset_index(), on="sid", how="left")
    fe.to_csv(os.path.join(od, "forecasts_labelblind.csv"), index=False)
    share = fe.drop_duplicates("sid").groupby("kind").true_attack_share_lb.describe()[["min", "50%", "max"]]
    share.to_csv(os.path.join(od, "ut_attack_share.csv"))
    for k, r in share.iterrows():
        led.append((f"F1.ut_attack_share.{k}", f"median {r['50%']:.3f}; range {r['min']:.3f}-{r['max']:.3f}"))
    scores = ["c2st_auc", "c2st_adj", "ks_share", "disagree_delta", "conf_drop"]
    fl = fe.copy()
    for s_ in scores:
        fl[s_] = fl[s_ + "_lb"]
    fl["verifiable"], fl["unsafe"] = fl.verifiable_eval, fl.unsafe_eval
    srows = []
    v = fl[fl.verifiable].copy(); v["u"] = v.unsafe.astype(bool)
    for s_ in scores + ["pilot_width"]:
        vv = v[np.isfinite(v[s_])]; vs = vv[vv.kind != "id"]
        est, lo, hi, _ = C.cboot(vv, lambda d, x=s_: C.A.auroc(d[x], d.u), seed=6)
        es, los, his, _ = C.cboot(vs, lambda d, x=s_: C.A.auroc(d[x], d.u), seed=9)
        cov, risk = C.A.risk_coverage(vv[s_].values, vv.u.values)
        srows.append(dict(signal=s_, n=len(vv), unsafe=int(vv.u.sum()), auroc=est, lo=lo, hi=hi, n_shift=len(vs),
                          auroc_shift=es, lo_shift=los, hi_shift=his, aurc=float(np.mean(risk)),
                          risk50=float(risk[int(np.ceil(0.5 * len(risk))) - 1]),
                          risk75=float(risk[int(np.ceil(0.75 * len(risk))) - 1])))
    SR = pd.DataFrame(srows)
    SR.to_csv(os.path.join(od, "scores_labelblind.csv"), index=False)
    for r in SR.itertuples():
        led.append((f"F1.score.{r.signal}", f"AUROC {r.auroc:.3f} [{r.lo:.3f}, {r.hi:.3f}] n={r.n} unsafe {r.unsafe}; "
                    f"shifted {r.auroc_shift:.3f} [{r.lo_shift:.3f}, {r.hi_shift:.3f}] n={r.n_shift}; AURC {r.aurc:.3f}; "
                    f"risk@50 {r.risk50:.3f}; risk@75 {r.risk75:.3f}"))
    C.ledger_many(led, "13_Results/revision/F/*.csv", SCRIPT)
    Fo, No = G.run(fl, scores + ["pilot_width"], "labelblind", rule_cols=(("budget", "verifiable", "unsafe"),))
    # F2: fixed attack shares (labels used as an experimental manipulation)
    led = []
    thr = Fo[(Fo.method == "emp")].set_index(["signal", "heldout"]).cutoff
    f2 = []
    for tag in sorted(sg["sample"].unique()):
        if not tag.startswith("share_"):
            continue
        m = sg[sg["sample"] == tag].groupby("sid")[scores + ["true_attack_share"]].mean()
        x = fl[["sid", "learner", "kind", "dataset", "family", "verifiable", "unsafe"]].merge(m.reset_index(), on="sid")
        for s_ in ["c2st_auc", "c2st_adj", "ks_share", "conf_drop", "disagree_delta"]:
            xv = x[x.verifiable & np.isfinite(x[s_])].copy(); xv["u"] = xv.unsafe.astype(bool)
            xs = xv[xv.kind != "id"]
            t = xv.dataset.map(lambda d, s=s_: thr.get((s, d), -np.inf))
            acc = xv[s_] <= t
            idt = x[x.kind == "id"].drop_duplicates("sid")
            t_id = idt.dataset.map(lambda d, s=s_: thr.get((s, d), -np.inf))
            f2.append(dict(sample=tag, signal=s_, true_share_median=float(x.drop_duplicates("sid").true_attack_share.median()),
                           auroc=C.A.auroc(xv[s_], xv.u), auroc_shift=C.A.auroc(xs[s_], xs.u),
                           lodo_coverage=float(acc.mean()), lodo_accepted=int(acc.sum()),
                           lodo_unsafe=int(xv.u[acc].sum()), lodo_risk=float(xv.u[acc].mean()) if acc.any() else np.nan,
                           id_abstain_share=float((idt[s_] > t_id).mean()), id_tasks=len(idt)))
            for kd in C.KINDS:
                xk = xv[xv.kind == kd]; ak = acc[xv.kind == kd]
                f2[-1][f"accepted_{kd}"] = int(ak.sum()); f2[-1][f"unsafe_acc_{kd}"] = int(xk.u[ak].sum())
    F2 = pd.DataFrame(f2)
    F2.to_csv(os.path.join(od, "F2_prevalence_shift.csv"), index=False)
    for r in F2.itertuples():
        led.append((f"F2.{r.sample}.{r.signal}", f"AUROC {r.auroc:.3f}; shifted {r.auroc_shift:.3f}; LODO accepted "
                    f"{r.lodo_accepted} unsafe {r.lodo_unsafe} (risk {r.lodo_risk:.3f}); ID abstain {r.id_abstain_share:.3f} "
                    f"of {r.id_tasks}"))
    # F3: BBSE diagnostics
    sg2 = sg.merge(f[["sid", "kind"]].drop_duplicates(), on="sid")
    sg2["gap"] = sg2.rf_tpr_val - sg2.rf_fpr_val
    sg2["clip0"] = sg2.pi_hat == 0.0; sg2["clip1"] = sg2.pi_hat == 1.0; sg2["undefined"] = sg2.pi_hat.isna()
    F3 = sg2.groupby(["sample", "kind"]).agg(n=("sid", "size"), clip0=("clip0", "mean"), clip1=("clip1", "mean"),
                                             undefined=("undefined", "mean"), gap_median=("gap", "median"),
                                             gap_min=("gap", "min")).reset_index()
    F3.to_csv(os.path.join(od, "F3_bbse_diagnostics.csv"), index=False)
    gap_clip = sg2[sg2.clip0 | sg2.clip1].gap
    led.append(("F3.gap_overall", f"median {sg2.gap.median():.3f}; 5th pct {sg2.gap.quantile(0.05):.3f}; min {sg2.gap.min():.3f}"))
    led.append(("F3.gap_clipped", f"median {gap_clip.median():.3f}; n {len(gap_clip)}"))
    for r in F3.itertuples():
        led.append((f"F3.{r.sample}.{r.kind}", f"clip0 {r.clip0:.3f}; clip1 {r.clip1:.3f}; undefined {r.undefined:.3f}; n {r.n}"))
    C.ledger_many(led, "13_Results/revision/F/*.csv", SCRIPT)
    pd.set_option("display.width", 250)
    print(SR.round(3).to_string(index=False))
    print(Fo[Fo.signal.isin(["ks_share", "c2st_adj"])].round(3).to_string(index=False))
    print(No[No.signal.isin(["ks_share", "c2st_adj"])].round(3).to_string(index=False))
    print(F2.round(3).to_string(index=False))
    print(F3.round(3).to_string(index=False))
    print(share)


# ------------------------------------------------------------------------------------------------------------- J
def pkg_J():
    cv, ig = load("curves"), load("integrity")
    f = meta()
    od = C.outdir("J")
    led = []
    tot = ig.groupby("cls")[["idx_overlap_src_val", "idx_overlap_src_tgt", "idx_overlap_val_tgt", "exact_copy_val",
                             "exact_copy_tgt"]].sum()
    tot.to_csv(os.path.join(od, "integrity_totals.csv"))
    led.append(("J.integrity_totals", "; ".join(f"{c}: " + ", ".join(f"{k} {int(v)}" for k, v in r.items())
                                                for c, r in tot.iterrows())))
    led.append(("J.repeats_checked", int(ig.groupby("sid").rep.nunique().min())))
    per = ig.groupby(["sid", "cls"]).agg(n_val=("n_val", "sum"), n_tgt=("n_tgt", "sum"), nd3_val=("nd3_val", "sum"),
                                         nd3_tgt=("nd3_tgt", "sum"), nd2_val=("nd2_val", "sum"),
                                         nd2_tgt=("nd2_tgt", "sum")).reset_index()
    for c in ("nd3_val", "nd3_tgt", "nd2_val", "nd2_tgt"):
        per[c + "_share"] = per[c] / per["n_" + c.split("_")[1]]
    per.to_csv(os.path.join(od, "near_duplicates_per_scenario.csv"), index=False)
    wide = per.groupby("sid")[["nd3_val_share", "nd3_tgt_share", "nd2_val_share", "nd2_tgt_share"]].max()
    affected = {thr: set(wide[(wide[f"{thr}_val_share"] > 0.01) | (wide[f"{thr}_tgt_share"] > 0.01)].index)
                for thr in ("nd3", "nd2")}
    for thr, s_ in affected.items():
        led.append((f"J.affected_scenarios_{thr}", f"{len(s_)} of {wide.shape[0]}"))
    top = per.sort_values("nd3_tgt_share", ascending=False).head(10)
    led.append(("J.top_nd3_tgt", "; ".join(f"{r.sid} {r.cls} {r.nd3_tgt_share:.3f}" for r in top.itertuples())))
    rows = []
    for thr, sids in affected.items():
        m = cv[cv.sid.isin(sids)].groupby(["sid", "learner", "n"]).agg(ev=(f"be_val_{thr}", "mean"),
                                                                     et=(f"be_tgt_{thr}", "mean")).reset_index()
        for (sid, L), g in m.groupby(["sid", "learner"]):
            r = f[(f.sid == sid) & (f.learner == L)].iloc[0]
            n = g.n.values.astype(float)
            e0 = 1.0 / (2 * cv[(cv.sid == sid)].n_val_a_h1.iloc[0] * 2)
            fc = pilot_fc(n, g.ev.values, e0)
            ob = nstar(n, g.et.values, EPS)
            v, u, B = budget_unsafe(fc, n, g.et.values)
            meas = np.isfinite(fc) and fc <= n[-1] and np.isfinite(ob) and not (fc < 4 and g.et.values[0] <= EPS)
            rows.append(dict(thr=thr, sid=sid, learner=L, kind=r.kind, fc_nd=fc, nstar_nd=ob, verifiable_nd=v,
                             unsafe_nd=u, within_nd=bool(meas and abs(np.log2(fc / ob)) <= 1), meas_nd=bool(meas),
                             verifiable=r.verifiable, unsafe=r.unsafe, within=r.within, meas=r.measurable_acc))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(od, "excluded_near_duplicates_forecasts.csv"), index=False)
    S_ = []
    for (thr, kd), g in R.groupby(["thr", "kind"]):
        S_.append(dict(thr=thr, kind=kd, forecasts=len(g), within_orig=f"{int(g.within.sum())}/{int(g.meas.sum())}",
                       within_nd=f"{int(g.within_nd.sum())}/{int(g.meas_nd.sum())}",
                       unsafe_orig=f"{int((g.verifiable & g.unsafe).sum())}/{int(g.verifiable.sum())}",
                       unsafe_nd=f"{int((g.verifiable_nd & g.unsafe_nd).sum())}/{int(g.verifiable_nd.sum())}"))
    S_ = pd.DataFrame(S_)
    S_.to_csv(os.path.join(od, "excluded_summary.csv"), index=False)
    for r in S_.itertuples():
        led.append((f"J.excl.{r.thr}.{r.kind}", f"within {r.within_orig} -> {r.within_nd}; unsafe {r.unsafe_orig} -> {r.unsafe_nd}; forecasts {r.forecasts}"))
    C.ledger_many(led, "13_Results/revision/J/*.csv", SCRIPT)
    print(tot); print(S_.to_string(index=False)); print(top.to_string(index=False))
    print({k: len(v) for k, v in affected.items()})


# ------------------------------------------------------------------------------------------------------------- K
def pkg_K():
    op = load("oppoint")
    f = meta()
    od = C.outdir("K")
    m = op.groupby(["sid", "learner"]).mean(numeric_only=True).reset_index()
    st = C.forecasts()[["sid", "learner", "auc_tgt_max"]]          # v1.0.2 AUC (float64) defines the groups
    x = f[(f.kind == "lovo") & (f.e_tgt_max > 0.05)][["sid", "learner", "kind", "dataset", "e_tgt_max"]].merge(
        m, on=["sid", "learner"]).merge(st, on=["sid", "learner"])
    x["group"] = np.where(x.auc_tgt_max >= 0.95, "auc_ge_0.95", "auc_lt_0.95")
    x.to_csv(os.path.join(od, "oppoint_variant_high_error.csv"), index=False)
    cols = ["tpr_at_tgt_fpr1", "pauc_mcclish_1", "pauc_mcclish_5", "tpr_src_cal", "fpr_src_cal", "e_tgt_max", "auc"]
    S_ = x.groupby("group")[cols].median()
    S_["n"] = x.groupby("group").size()
    S_["binary_1nn"] = x[x.learner == "kNN1"].groupby("group").size()
    S_.to_csv(os.path.join(od, "oppoint_summary.csv"))
    led = [(f"K.{g}.{c}", round(float(v), 4)) for g, r in S_.iterrows() for c, v in r.items()]
    q = x.groupby("group")[["tpr_at_tgt_fpr1", "tpr_src_cal", "fpr_src_cal"]].quantile([0.25, 0.75]).unstack()
    q.to_csv(os.path.join(od, "oppoint_iqr.csv"))
    C.ledger_many(led, "13_Results/revision/K/oppoint_summary.csv", SCRIPT)
    print(S_.round(3).to_string()); print(q.round(3).to_string())


# ------------------------------------------------------------------------------------------------------------- L1
def pkg_L1():
    rc = load("recal")
    f = meta()
    od = C.outdir("L1")
    m = rc.groupby(["sid", "learner", "n", "m"]).agg(be_def=("be_default_eval", "mean"), be_rc=("be_recal_mean", "mean"),
                                                     reach=("share_reach", "mean"), n_eval_a=("n_eval_a", "min")).reset_index()
    rows = []
    for r in f[f.kind.isin(["temporal", "lovo"])].itertuples():
        g = m[(m.sid == r.sid) & (m.learner == r.learner)]
        if not len(g):
            continue
        grid = np.sort(g.n.unique())
        for at, nn in (("budget", grid[grid >= r.budget].min() if np.isfinite(r.budget) and (grid >= r.budget).any() else np.nan),
                       ("nmax", grid.max())):
            if not np.isfinite(nn):
                continue
            for mm, gm in g[g.n == nn].groupby("m"):
                rows.append(dict(sid=r.sid, learner=r.learner, kind=r.kind, at=at, n=nn, m=mm, unsafe=r.unsafe,
                                 verifiable=r.verifiable, be_def=gm.be_def.iloc[0], be_rc=gm.be_rc.iloc[0],
                                 reach_mean=gm.be_rc.iloc[0] <= EPS, def_reach=gm.be_def.iloc[0] <= EPS,
                                 n_eval_a=gm.n_eval_a.iloc[0]))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(od, "recal_per_forecast.csv"), index=False)
    S_ = R.groupby(["kind", "at", "m"]).agg(forecasts=("sid", "size"), median_be_def=("be_def", "median"),
                                           median_be_rc=("be_rc", "median"), share_reach_def=("def_reach", "mean"),
                                           share_reach_rc=("reach_mean", "mean")).reset_index()
    U = R[R.verifiable & R.unsafe].groupby(["kind", "at", "m"]).agg(unsafe_forecasts=("sid", "size"),
                                                                   made_safe=("reach_mean", "sum")).reset_index()
    S_ = S_.merge(U, on=["kind", "at", "m"], how="left")
    S_.to_csv(os.path.join(od, "recal_summary.csv"), index=False)
    led = [(f"L1.{r.kind}.{r.at}.m{r.m}", f"median BE {r.median_be_def:.4f} -> {r.median_be_rc:.4f}; reach "
            f"{r.share_reach_def:.3f} -> {r.share_reach_rc:.3f} of {r.forecasts}; unsafe made safe {r.made_safe}/{r.unsafe_forecasts}")
           for r in S_.itertuples()]
    C.ledger_many(led, "13_Results/revision/L1/recal_summary.csv", SCRIPT)
    print(S_.round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------------------------- D3
def pkg_D3():
    cv = load("curves")
    f = meta()
    od = C.outdir("D")
    rows = []
    mean_t = cv.groupby(["sid", "learner", "n"]).be_tgt.mean()
    for (sid, L), g in cv.groupby(["sid", "learner"]):
        r = f[(f.sid == sid) & (f.learner == L)].iloc[0]
        tg = mean_t.loc[(sid, L)]
        n_all, et = tg.index.values.astype(float), tg.values
        ob = nstar(n_all, et, EPS)
        for Lb in (512, 1024, 2048):
            for rep, gr in g.groupby("rep"):
                n = gr.n.values.astype(float)
                na = int(gr[f"n_val_a_L{Lb}"].iloc[0])
                fc = pilot_fc(n, gr[f"be_val_L{Lb}"].values, 1.0 / (2 * na))
                v, u, B = budget_unsafe(fc, n_all, et)
                meas = np.isfinite(fc) and fc <= n_all[-1] and np.isfinite(ob) and not (fc < 4 and et[0] <= EPS)
                rows.append(dict(sid=sid, learner=L, kind=r.kind, L=Lb, rep=rep, fc=fc, verifiable=v, unsafe=u,
                                 meas=bool(meas), within=bool(meas and abs(np.log2(fc / ob)) <= 1),
                                 resolution=1.0 / (2 * na), n_val_a=na))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(od, "D3_fixed_budget_single_pilots.csv"), index=False)
    S_ = []
    for (kd, Lb), g in R.groupby(["kind", "L"]):
        by_rep = g.groupby("rep").apply(lambda d: pd.Series(dict(w=d[d.meas].within.mean(), u=d[d.verifiable].unsafe.mean())))
        fin = g[np.isfinite(g.fc) & (g.fc > 0)].copy(); fin["l2"] = np.log2(fin.fc)
        spr = fin.groupby(["sid", "learner"]).l2.agg(lambda x: x.quantile(0.9) - x.quantile(0.1) if len(x) >= 5 else np.nan)
        S_.append(dict(kind=kd, L=Lb, within_mean=by_rep.w.mean(), within_p10=by_rep.w.quantile(0.1),
                       within_p90=by_rep.w.quantile(0.9), unsafe_mean=by_rep.u.mean(), unsafe_p10=by_rep.u.quantile(0.1),
                       unsafe_p90=by_rep.u.quantile(0.9), spread_median=spr.median(),
                       resolution_median=g.resolution.median(), n_val_a_median=g.n_val_a.median()))
    S_ = pd.DataFrame(S_)
    S_.to_csv(os.path.join(od, "D3_summary.csv"), index=False)
    C.ledger_many([(f"D3.{r['kind']}.L{r['L']}.{k}", v) for r in S_.to_dict("records") for k, v in r.items()
                   if k not in ("kind", "L")], "13_Results/revision/D/D3_summary.csv", SCRIPT)
    print(S_.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------------------- I3
def pkg_I3():
    cv = load("curves")
    f = meta()
    od = C.outdir("I")
    if "be_tgt_common" not in cv:
        print("no common-composition curves"); return
    m = cv.dropna(subset=["be_tgt_common"]).groupby(["sid", "learner", "n"]).be_tgt_common.mean().reset_index()
    rows = []
    for (sid, L), g in m.groupby(["sid", "learner"]):
        r = f[(f.sid == sid) & (f.learner == L)].iloc[0]
        n, e = g.n.values.astype(float), g.be_tgt_common.values
        v, u, B = budget_unsafe(r.fc, n, e)
        rows.append(dict(sid=sid, learner=L, verifiable=r.verifiable, unsafe=r.unsafe, verifiable_common=v,
                         unsafe_common=u, e_max=r.e_tgt_max, e_max_common=e[-1]))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(od, "I3_common_composition.csv"), index=False)
    S_ = R.groupby("sid").agg(verifiable=("verifiable", "sum"), unsafe=("unsafe", "sum"),
                              verifiable_common=("verifiable_common", "sum"), unsafe_common=("unsafe_common", "sum"),
                              e_max_median=("e_max", "median"), e_max_common_median=("e_max_common", "median")).reset_index()
    S_.to_csv(os.path.join(od, "I3_summary.csv"), index=False)
    C.ledger_many([(f"I3.{r.sid}", f"unsafe {int(r.unsafe)}/{int(r.verifiable)} -> common {int(r.unsafe_common)}/"
                    f"{int(r.verifiable_common)}; median e_max {r.e_max_median:.4f} -> {r.e_max_common_median:.4f}")
                   for r in S_.itertuples()], "13_Results/revision/I/I3_summary.csv", SCRIPT)
    print(S_.to_string(index=False))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["E", "F", "J", "K", "L1", "D3", "I3"]
    for p in todo:
        print(f"===== {p}")
        globals()[f"pkg_{p}"]()
