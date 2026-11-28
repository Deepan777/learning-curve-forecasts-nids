"""Figures of the R1 revision. Style, colours and helpers are those of 04_Code/shiftfc/figures.py (v1.0.2), imported
unchanged; output goes to 11_Figures/revision/ (the v1.0.2 figure files are not touched) and the PDFs are copied into the
manuscript working copy revision/ms_work/figures/ under the v1 file names.

  python figures_r1.py [fig3 fig5 fig6 figS5 ...]
"""
from __future__ import annotations

import os
import shutil
import sys

import common as C  # noqa: F401  (import path)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shiftfc import figures as F  # noqa: E402

OUTD = os.path.join(C.ROOT, "11_Figures", "revision")
MSFIG = os.path.join(C.ROOT, "revision", "ms_work", "figures")
SIFIG = os.path.join(C.ROOT, "revision", "si_work", "figures")
R = C.OUT
os.makedirs(OUTD, exist_ok=True)


def save(fig, name, dest=MSFIG):
    F._sentence_case(fig)
    out = os.path.join(OUTD, name)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    if dest:
        shutil.copy2(out + ".pdf", os.path.join(dest, name + ".pdf"))
    print("saved", out)


SRC_ORDER = ["in-distribution", "benign change", "temporal, no new sub-types", "temporal, new sub-types",
             "held-out variant"]
SRC_LABEL = {"in-distribution": "In-distribution", "benign change": "Benign change",
             "temporal, no new sub-types": "Temporal, no new sub-types",
             "temporal, new sub-types": "Temporal, new sub-types",
             "temporal, common composition": "Temporal, common sub-types", "held-out variant": "Held-out variant"}
SRC_KIND = {"in-distribution": "id", "benign change": "benign", "temporal, no new sub-types": "temporal",
            "temporal, new sub-types": "temporal", "temporal, common composition": "temporal",
            "held-out variant": "lovo"}


def _source_panel(ax):
    s = pd.read_csv(os.path.join(R, "I", "summary_by_source.csv")).set_index("source")
    a = pd.read_csv(os.path.join(R, "A", "outcomes_by_kind.csv")).set_index("kind")
    for src, kd in (("in-distribution", "id"), ("benign change", "benign"), ("held-out variant", "lovo")):
        s.loc[src, ["lo", "hi"]] = a.loc[kd, ["unsafe_budget_lo", "unsafe_budget_hi"]].values
    order = [o for o in SRC_ORDER if o in s.index]
    cc = os.path.join(R, "I", "common_composition_by_source.csv")
    if os.path.exists(cc):
        c = pd.read_csv(cc).set_index("source")
        s = pd.concat([s, c[~c.index.isin(s.index)]])
        order.insert(order.index("temporal, new sub-types") + 1, "temporal, common composition")
    y = np.arange(len(order))[::-1]
    for yi, src in zip(y, order):
        r = s.loc[src]
        kd = SRC_KIND[src]
        ax.barh(yi, r.bound_upper - r.bound_lower, left=r.bound_lower, height=0.5, color="#e3e3e3", lw=0, zorder=1)
        ax.plot([r.lo, r.hi], [yi, yi], color=F.INK2, lw=1.1, zorder=2)
        ax.plot(r.rate, yi, F.KIND_MK[kd], ms=5, mfc=F.KIND_COL[kd], mec="white", mew=0.5, zorder=3)
        ax.text(1.02, yi, f"{int(r.unsafe)}/{int(r.verifiable)}", va="center", ha="left", fontsize=6.3, color=F.INK2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y); ax.set_yticklabels([SRC_LABEL[o] for o in order])
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("unsafe forecasts (%)")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    h = [plt.Line2D([], [], ls="", marker="o", ms=5, mfc=F.INK2, mec="white"),
         plt.Rectangle((0, 0), 1, 1, color="#e3e3e3")]
    ax.legend(h, ["among verifiable (95% interval)", "bounds over all finite"], loc="upper center",
              bbox_to_anchor=(0.35, -0.3), ncol=1, handlelength=1.4, columnspacing=1.0)
    F._grid(ax, "x")


def fig3():
    """Fig. 3 with panel c: unsafe rate by source of shift (I4)."""
    f = F._primary()
    fig = plt.figure(figsize=(F.W, 5.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.86], hspace=0.62, wspace=0.3)
    for i, k in enumerate(F.KIND_ORDER):
        ax = fig.add_subplot(gs[0, i])
        g = f[f.kind == k]
        F._scatter(ax, g, k, xlabel=False, ylabel=(i == 0), count=False)
        ax.set_title(f"{F.KIND_NAME[k]}\n{len(g)} forecasts", color=F.INK, pad=4, linespacing=1.25)
        if i:
            ax.set_yticklabels([])
        if i == 0:
            F._panel(ax, "a", x=-0.36)
    fig.text(0.5, 0.475, "forecast " + r"$\hat n$" + " from the pilot (flows per class)", ha="center", fontsize=7.5)
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[1.0, 0.7], wspace=0.95)
    ax = fig.add_subplot(sub[0, 0])
    cats = [("within " + r"$\times$" + "2", lambda g: g.within2, F.SLOTS[0], None),
            ("outside " + r"$\times$" + "2", lambda g: g.category.eq("measurable") & ~g.within2, "#a9c8ef", None),
            ("both beyond data", lambda g: g.category.eq("both_beyond"), "#c9c9c9", ".."),
            ("conservative miss", lambda g: g.category.eq("conservative_miss"), F.SLOTS[3], "//"),
            ("false assurance", lambda g: g.category.eq("false_assurance"), F.SLOTS[7], "xx")]
    y = np.arange(len(F.KIND_ORDER))[::-1]
    for j, k in enumerate(F.KIND_ORDER):
        g = f[f.kind == k]
        left = 0.0
        for lab, sel, col, hatch in cats:
            w = float(sel(g).mean())
            ax.barh(y[j], w, left=left, color=col, height=0.64, edgecolor="white", lw=0.8, hatch=hatch,
                    label=lab if j == 0 else None)
            if w >= 0.08:
                ax.text(left + w / 2, y[j], f"{100 * w:.0f}", ha="center", va="center", fontsize=6.3, zorder=6,
                        color="white" if (col == F.SLOTS[0] and hatch is None) else F.INK,
                        bbox=None if hatch is None else dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
            left += w
    ax.set_yticks(y); ax.set_yticklabels([F.KIND_NAME[k] for k in F.KIND_ORDER])
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("forecasts in each outcome category (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.4, -0.3), handlelength=1.6, columnspacing=1.0)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    F._panel(ax, "b", x=-0.36)
    ax = fig.add_subplot(sub[0, 1])
    _source_panel(ax)
    F._panel(ax, "c", x=-0.72)
    save(fig, "rev_fig3_shift_forecasts")


def fig5():
    """Label-free scores under label-blind sampling and the budget rule (packages F, G)."""
    fl = pd.read_csv(os.path.join(R, "F", "forecasts_labelblind.csv"))
    for c in ("verifiable_eval", "unsafe_eval"):
        fl[c] = fl[c].astype(str) == "True"
    v = fl[fl.verifiable_eval].copy()
    for s_ in ("c2st_auc", "c2st_adj", "ks_share", "disagree_delta", "conf_drop"):
        v[s_] = v[s_ + "_lb"]
    v["u"] = v.unsafe_eval
    sr = pd.read_csv(os.path.join(R, "F", "scores_labelblind.csv")).set_index("signal")
    folds = pd.read_csv(os.path.join(R, "G", "labelblind", "folds.csv"))
    folds = folds[(folds.rule == "budget") & (folds.method == "emp")]
    fig, axs = plt.subplots(1, 3, figsize=(F.W, 2.65), gridspec_kw=dict(width_ratios=[1.2, 1, 1.05]))
    ax = axs[0]
    sigs = ["conf_drop", "ks_share", "disagree_delta", "c2st_auc", "c2st_adj", "pilot_width"]
    for i, s_ in enumerate(sigs):
        y = len(sigs) - 1 - i
        r = sr.loc[s_]
        for dy, est, lo, hi, filled in ((0.13, r.auroc, r.lo, r.hi, True), (-0.13, r.auroc_shift, r.lo_shift, r.hi_shift, False)):
            ax.plot([lo, hi], [y + dy] * 2, color=F.INK2, lw=1.1)
            ax.plot(est, y + dy, "o" if filled else "s", ms=4.5, mfc=(F.SLOTS[0] if filled else "white"),
                    mec=F.SLOTS[0], mew=1.1)
    ax.axvline(0.5, color=F.MUTED, lw=1.0, ls=(0, (2, 2)))
    ax.set_yticks(range(len(sigs))); ax.set_yticklabels([F.SIG_NAME[s] for s in sigs][::-1])
    ax.set_xlim(0.1, 1.0); ax.set_xlabel("AUROC, unsafe vs safe forecasts")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc=F.SLOTS[0], mec=F.SLOTS[0]),
         plt.Line2D([], [], ls="", marker="s", ms=4.5, mfc="white", mec=F.SLOTS[0], mew=1.1)]
    ax.legend(h, ["all scenarios", "shifted scenarios only"], loc="lower center", bbox_to_anchor=(0.45, 1.0),
              ncol=2, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
    F._grid(ax, "x"); F._panel(ax, "a", x=-0.86)
    ax = axs[1]
    lines = (("conf_drop", F.SLOTS[2], "-"), ("ks_share", F.SLOTS[3], (0, (4, 1.6))),
             ("c2st_auc", F.SLOTS[6], (0, (1.2, 1.3))), ("c2st_adj", F.SLOTS[0], (0, (5, 1.5, 1.2, 1.5))),
             ("pilot_width", F.MUTED, (0, (2.5, 1.2))))
    for s_, col, ls in lines:
        vv = v[np.isfinite(v[s_])]
        cov, risk = F.analysis.risk_coverage(vv[s_].values, vv.u.values)
        ax.plot(cov, risk, color=col, ls=ls, lw=1.4, label={"ks_share": "KS share", "conf_drop": "confidence drop",
                                                             "c2st_auc": "C2ST", "c2st_adj": "C2ST, adjusted",
                                                             "pilot_width": "pilot width"}[s_])
    ax.axhline(v.u.mean(), color=F.INK2, lw=1.0, ls=(0, (2, 2)), label="no abstention")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    for a_ in (ax.set_xticks, ax.set_yticks):
        a_([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "25", "50", "75", "100"]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("coverage (% of forecasts accepted)"); ax.set_ylabel("unsafe among accepted (%)")
    ax.legend(loc="upper right", handlelength=2.4, borderaxespad=0.2)
    F._grid(ax); F._panel(ax, "b", x=-0.24)
    ax = axs[2]
    order = ["nslkdd", "unsw", "cicids", "ciciot"]
    x = np.arange(len(order))
    base = [v[v.dataset == d].u.mean() for d in order]
    ax.bar(x - 0.3, base, 0.2, color="#c9c9c9", edgecolor="white", label="all verifiable")
    for j, (s_, col, hatch, lab) in enumerate((("conf_drop", F.SLOTS[2], None, "confidence drop"),
                                               ("ks_share", F.SLOTS[3], "//", "KS share"),
                                               ("c2st_adj", F.SLOTS[0], "xx", "C2ST, adjusted"))):
        vals, ns = [], []
        for d in order:
            r = folds[(folds.signal == s_) & (folds.heldout == d)].iloc[0]
            vals.append(r.unsafe_acc / r.accepted if r.accepted else 0.0); ns.append(int(r.accepted))
        xs = x - 0.1 + 0.2 * j
        ax.bar(xs, vals, 0.2, color=col, edgecolor="white", hatch=hatch, label=lab)
        for xi, val, n in zip(xs, vals, ns):
            ax.text(xi, val + 0.02, str(n), ha="center", va="bottom", fontsize=5.4, color=F.INK2, rotation=90)
    ax.axhline(0.10, color=F.INK2, lw=1.0, ls=(0, (2, 2)))
    names = {"nslkdd": "NSL-\nKDD", "unsw": "UNSW-\nNB15", "cicids": "CICIDS\n2017", "ciciot": "CIC-IoT\n2023"}
    ax.set_xticks(x); ax.set_xticklabels([names[d] for d in order], fontsize=6)
    ax.set_ylabel("unsafe on held-out benchmark (%)")
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.legend(loc="upper right", borderaxespad=0.2, fontsize=6)
    F._grid(ax, "y"); F._panel(ax, "c", x=-0.26)
    fig.tight_layout(w_pad=1.0)
    save(fig, "rev_fig5_reliability")


def fig6():
    """Fig. 6: panels a-c as in v1.0.2 (shiftfc.figures.fig6_operations, same data), panel d from package L2."""
    import glob as _glob
    s = pd.concat([pd.read_csv(p, keep_default_na=False) for p in
                   _glob.glob(os.path.join(F.scenarios.SHIFT_DIR, "signals", "id__*.csv"))], ignore_index=True)
    art = list(F.scenarios.S.get("artefact_features", {}))
    s = s[~(s.dataset.isin(art) & ~s.sid.str.endswith("__noart"))]
    m = s.groupby("sid").mean(numeric_only=True)
    f = F._primary()
    fig, axs = plt.subplots(2, 2, figsize=(F.W, 4.9), gridspec_kw=dict(hspace=0.55, wspace=0.32))
    ax = axs[0, 0]
    conds = [("", "Unchanged"), ("_prev0.05", "5%"), ("_prev0.6", "60%")]
    for j, (suf, _) in enumerate(conds):
        for k, (col, dx, name, mk) in enumerate((("c2st_auc", -0.18, "C2ST", "o"), ("c2st_adj", 0.18, "C2ST, adjusted", "^"))):
            vals = m[col + suf].dropna().values
            xj = j + dx + (np.random.default_rng(j * 7 + k).random(len(vals)) - 0.5) * 0.14
            ax.scatter(xj, vals, s=10, marker=mk, facecolor=F.SLOTS[6] if k == 0 else F.SLOTS[0], edgecolor="white",
                       linewidth=0.3, alpha=0.85, label=name if j == 0 else None, zorder=3)
            ax.plot([j + dx - 0.11, j + dx + 0.11], [np.median(vals)] * 2, color=F.INK, lw=1.5, zorder=4)
    ax.axhline(0.5, color=F.INK2, lw=1.0, ls=(0, (2, 2)))
    ax.set_xticks(range(3)); ax.set_xticklabels([c_[1] for c_ in conds])
    ax.set_xlabel("target attack share (source unchanged)")
    ax.set_ylabel("two-sample AUC, source vs target"); ax.set_ylim(0.45, 0.7)
    ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    F._grid(ax, "y"); F._panel(ax, "a", x=-0.27)
    ax = axs[0, 1]
    for i, k in enumerate(F.KIND_ORDER):
        g = f[f.kind == k].fpr_cal_op.values
        xi = i + (np.random.default_rng(i).random(len(g)) - 0.5) * 0.46
        ax.scatter(xi, np.clip(g, 1e-4, 1), s=7, marker=F.KIND_MK[k], facecolor=F.KIND_COL[k], edgecolor="none",
                   alpha=0.5, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [np.median(np.clip(g, 1e-4, 1))] * 2, color=F.INK, lw=1.5, zorder=4)
    ax.axhline(0.01, color=F.INK2, lw=1.0, ls=(0, (2, 2)))
    ax.set_yscale("log"); ax.set_ylim(1e-4, 0.3)
    short = {"id": "In-\ndistribution", "temporal": "Temporal", "benign": "Benign\nchange", "lovo": "Held-out\nvariant"}
    ax.set_xticks(range(4)); ax.set_xticklabels([short[k] for k in F.KIND_ORDER]); ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel("target false-positive rate")
    F._grid(ax, "y"); F._panel(ax, "b", x=-0.27)
    ax = axs[1, 0]
    pis = np.array([0.001, 0.01, 0.1])
    for j, k in enumerate(F.KIND_ORDER):
        g = f[f.kind == k]
        ppv = [(g.tpr_cal_op * p / (g.tpr_cal_op * p + g.fpr_cal_op * (1 - p))) for p in pis]
        med = np.array([float(q.median()) for q in ppv])
        lo = np.array([float(q.quantile(0.25)) for q in ppv]); hi = np.array([float(q.quantile(0.75)) for q in ppv])
        xs = pis * (1.13 ** (j - 1.5))
        ax.errorbar(xs, med, yerr=[med - lo, hi - med], color=F.KIND_COL[k], marker=F.KIND_MK[k], ms=3.6, lw=1.3,
                    ls=F.KIND_LS[k], capsize=1.8, elinewidth=1.0, label=F.KIND_NAME[k])
    ax.set_xscale("log"); ax.set_xlim(0.0001, 0.17); ax.set_ylim(0, 1)
    ax.set_xticks(pis); ax.set_xticklabels(["0.1", "1", "10"]); ax.minorticks_off()
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("attack prevalence (%)"); ax.set_ylabel("precision of alerts (%)")
    ax.legend(loc="upper left", handlelength=1.9, borderaxespad=0.2, fontsize=6.3)
    F._grid(ax); F._panel(ax, "c", x=-0.27)
    ax = axs[1, 1]
    pf = pd.read_csv(os.path.join(R, "L2", "L2_per_forecast.csv"))
    pf = pf[~pf.small_eval & pf.verifiable & pf.unsafe]
    ms = [0, 4, 8, 16, 32, 64, 128]
    for k in ("temporal", "lovo"):
        g = pf[pf.kind == k]
        y = [float((g.be0_B <= C.EPS).mean())] + [float((g[f"be_B_m{mm}"] <= C.EPS).mean()) for mm in ms[1:]]
        xs = [1, 4, 8, 16, 32, 64, 128]
        ax.plot(xs, y, color=F.KIND_COL[k], marker=F.KIND_MK[k], ms=3.6, lw=1.4, ls=F.KIND_LS[k],
                label=f"{F.KIND_NAME[k].lower()} ({len(g)} unsafe)")
        ax.plot([0.55], [float((g.be_2B <= C.EPS).mean())], ls="", marker=F.KIND_MK[k], ms=5, mfc="white",
                mec=F.KIND_COL[k], mew=1.2)
    ax.set_xscale("log", base=2); ax.set_xlim(0.4, 180)
    ax.set_xticks([0.55, 1, 4, 16, 64, 128]); ax.set_xticklabels([r"$2B$", "0", "4", "16", "64", "128"])
    ax.minorticks_off()
    ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("labelled target flows per class added, " + r"$m$")
    ax.set_ylabel("unsafe forecasts reaching 1% (%)")
    ax.legend(loc="upper left", handlelength=2.4, borderaxespad=0.2, fontsize=6.3)
    F._grid(ax); F._panel(ax, "d", x=-0.27)
    save(fig, "rev_fig6_operations")


def figS5(ds="cicids", fam="BruteForce", learner="RF"):
    """Supplementary Fig. S5: single-pilot curves and forecasts for the family of Fig. 4 (package D2), in the manner of
    Mukherjee et al. (2003): per-repeat source validation curves at n <= 128, their mean and 10th-90th percentile
    envelope, the mean-curve forecast and the ten single-pilot forecasts."""
    c = C.curves()
    d2 = pd.read_csv(os.path.join(R, "D", "D2_single_pilot_forecasts.csv"))
    f = O_primary()
    sids = sorted(s for s in c.sid.unique() if f"__{ds}__{fam}" in s and s.split("__")[0] in F.KIND_ORDER)
    sids = sorted(sids, key=lambda s: (F.KIND_ORDER.index(s.split("__")[0]), s))
    fig, axs = plt.subplots(1, len(sids), figsize=(F.W, 2.3), sharey=True)
    for i, (ax, sid) in enumerate(zip(np.atleast_1d(axs), sids)):
        kind = sid.split("__")[0]
        g = c[(c.sid == sid) & (c.learner == learner) & (c.n <= 128)]
        pv = g.pivot_table(index="n", columns="rep", values="be_val")
        n = pv.index.values.astype(float)
        for rep in pv.columns:
            ax.plot(n, pv[rep].clip(1e-4), color=F.MUTED, lw=0.6, alpha=0.6, zorder=2)
        ax.fill_between(n, pv.quantile(0.1, axis=1).clip(1e-4), pv.quantile(0.9, axis=1).clip(1e-4),
                        color=F.KIND_COL[kind], alpha=0.18, lw=0, zorder=1)
        ax.plot(n, pv.mean(axis=1).clip(1e-4), color=F.KIND_COL[kind], lw=1.6, marker=F.KIND_MK[kind], ms=3, zorder=3)
        ax.axhline(0.01, color=F.INK2, lw=1.0, ls=(0, (2, 2)))
        fr = d2[(d2.sid == sid) & (d2.learner == learner)].fc.values
        fr = fr[np.isfinite(fr)]
        for x in fr:
            ax.plot([x, x], [1.3e-4, 2.2e-4], color=F.INK2, lw=1.0)
        m = f[(f.sid == sid) & (f.learner == learner)]
        if len(m) and np.isfinite(m.fc.iloc[0]):
            ax.axvline(m.fc.iloc[0], color=F.INK, lw=1.0)
        ax.set_yscale("log"); ax.set_ylim(1e-4, 1); ax.set_xlim(4, 4096)
        F._logx(ax, [4, 64, 1024]); F._grid(ax)
        title = F.KIND_NAME[kind] if kind != "lovo" else "Variant: " + sid.split("__")[3].split("-")[0]
        ax.set_title(title, color=F.INK, pad=4)
        ax.set_xlabel(r"$n$" + " (flows per class)")
        if i == 0:
            ax.set_ylabel("source validation error")
        F._panel(ax, "abcdefgh"[i], x=-0.12 if i else -0.36)
    fig.tight_layout(w_pad=0.6)
    save(fig, "rev_figS5_single_pilots", dest=SIFIG)


def O_primary():
    import outcomes as O
    return O.primary()


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig3"]:
        globals()[name]()
