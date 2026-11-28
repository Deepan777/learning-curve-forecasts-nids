"""Work package I3 for UNSW-NB15 and the combined common-composition summary (post hoc).

For each UNSW-NB15 temporal scenario whose attack composition is resolved (pkgI2_unsw.py), target attack flows are
restricted to sub-categories present among the resolved source attack flows (training pool and validation set) and
reweighted to the source proportions over those sub-categories, exactly as tier2_worker.py does for CICIDS2017; target
attack flows whose sub-category is unresolved receive weight 0. Target error curves are recomputed from the stored
per-flow probabilities (06_Experiments/revision/perflow), the forecast is unchanged, and the budget rule is applied.
The combined summary pools these with the CICIDS2017 result (I/I3_common_composition.csv from tier2_analysis.py) for
the scenarios whose target period contained new sub-types.
Outputs: 13_Results/revision/I/I3_unsw_common_composition.csv, I/common_composition_by_source.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgI3_unsw.py"
EPS = C.EPS


def be(pb, pa, wa):
    return 0.5 * (float((pb > 0.5).mean()) + float(np.average(pa <= 0.5, weights=wa)))


def unsw():
    f = O.primary()
    comp = pd.read_csv(os.path.join(C.OUT, "I", "unsw_temporal_composition.csv"), keep_default_na=False)
    rows = []
    for r in comp.itertuples():
        if r.src_resolved == 0:
            continue                                    # composition unknown (Backdoor)
        sub = np.load(os.path.join(C.OUT, "I", f"unsw_subcategory_{r.family}.npy"), allow_pickle=False)
        ok = (sub != "") & (sub != "?")
        recs = []
        for rep in range(C.S["repeats"]):
            z = np.load(os.path.join(C.PERFLOW, r.sid, f"rep{rep}.npz"))
            s_src = pd.Series(sub[np.r_[z["idx_a_src"], z["idx_a_val"]]])
            s_src = s_src[s_src.isin(sub[ok])]
            ps = s_src.value_counts(normalize=True)
            t = sub[z["idx_a_tgt"]]
            common = [s for s in pd.unique(t) if s in ps.index]
            pt = pd.Series(t[np.isin(t, common)]).value_counts(normalize=True)
            w = np.array([ps[s] / ps[common].sum() / pt[s] if s in common else 0.0 for s in t])
            seg = np.cumsum(np.r_[0, z["seg"]])
            for k in z.files:
                if not k.startswith("p__"):
                    continue
                _, L, n = k.split("__")
                p = z[k].astype(np.float64)
                ptb, pta = p[seg[2]:seg[3]], p[seg[3]:seg[4]]
                recs.append(dict(rep=rep, learner=L, n=int(n), be_common=be(ptb, pta, w) if w.sum() > 0 else np.nan,
                                 share_kept=float((w > 0).mean())))
        d = pd.DataFrame(recs)
        for L, g in d.groupby("learner"):
            m = g.groupby("n").be_common.mean()
            n, e = m.index.values.astype(float), m.values
            q = f[(f.sid == r.sid) & (f.learner == L)].iloc[0]
            fin = np.isfinite(q.fc)
            B = float(max(4, np.ceil(2 * q.fc - 1e-9))) if fin else np.inf
            ver = fin and B <= n[-1]
            uns = bool(ver and O._err_at(n, e, B) > EPS)
            rows.append(dict(sid=r.sid, learner=L, verifiable=q.verifiable, unsafe=q.unsafe, verifiable_common=ver,
                             unsafe_common=uns, e_max=q.e_tgt_max, e_max_common=e[-1],
                             share_target_kept=float(g.share_kept.mean()), new_subtypes=r.new_subtypes))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.OUT, "I", "I3_unsw_common_composition.csv"), index=False)
    S_ = R.groupby("sid").agg(verifiable=("verifiable", "sum"), unsafe=("unsafe", "sum"),
                              verifiable_common=("verifiable_common", "sum"), unsafe_common=("unsafe_common", "sum"),
                              e_max_median=("e_max", "median"), e_max_common_median=("e_max_common", "median"),
                              share_kept=("share_target_kept", "mean")).reset_index()
    C.ledger_many([(f"I3.{r.sid}", f"unsafe {int(r.unsafe)}/{int(r.verifiable)} -> common {int(r.unsafe_common)}/"
                    f"{int(r.verifiable_common)}; median e_max {r.e_max_median:.4f} -> {r.e_max_common_median:.4f}; "
                    f"target attack flows kept {r.share_kept:.3f}") for r in S_.itertuples()],
                  "13_Results/revision/I/I3_unsw_common_composition.csv", SCRIPT)
    print(S_.round(4).to_string(index=False))
    return R


def combined(R):
    """Row 'temporal, common composition' of the summary by source: new-sub-type scenarios at common composition."""
    cic = pd.read_csv(os.path.join(C.OUT, "I", "I3_common_composition.csv"))
    newsub = set(pd.read_csv(os.path.join(C.ROOT, "06_Experiments", "audit", "temporal_composition.csv"),
                             keep_default_na=False).query("subtypes_only_in_target != ''").sid)
    newsub |= set(R[R.new_subtypes.astype(str).str.len() > 0].sid)
    allr = pd.concat([cic, R[cic.columns.intersection(R.columns)]], ignore_index=True)
    allr = allr[allr.sid.isin(newsub)]
    f = O.primary()
    g = f.merge(allr[["sid", "learner", "verifiable_common", "unsafe_common"]], on=["sid", "learner"])
    v = g[g.verifiable_common.astype(bool)].copy()
    v["u"] = v.unsafe_common.astype(bool)
    est, lo, hi, _ = C.cboot(v, lambda d: d.u.mean(), seed=11)
    fin = g[np.isfinite(g.fc)]
    unres = int((np.isfinite(g.fc) & ~g.verifiable_common.astype(bool)).sum())
    row = dict(source="temporal, common composition", scenarios=g.sid.nunique(), forecasts=len(g), finite=len(fin),
               verifiable=len(v), unsafe=int(v.u.sum()), rate=est, lo=lo, hi=hi,
               bound_lower=v.u.sum() / len(fin), bound_upper=(v.u.sum() + unres) / len(fin),
               protocol="")
    out = pd.DataFrame([row])
    out.to_csv(os.path.join(C.OUT, "I", "common_composition_by_source.csv"), index=False)
    orig = g[g.verifiable]
    C.ledger_many([("I3.common.by_source", f"{row['unsafe']}/{row['verifiable']} ({100 * est:.1f}%, {100 * lo:.1f}-"
                    f"{100 * hi:.1f}); bounds {100 * row['bound_lower']:.1f}-{100 * row['bound_upper']:.1f}; "
                    f"scenarios {row['scenarios']}; same forecasts with full composition {int(orig.unsafe.sum())}/{len(orig)}")],
                  "13_Results/revision/I/common_composition_by_source.csv", SCRIPT)
    print(out.round(4).to_string(index=False))
    print("same forecasts, full composition:", int(orig.unsafe.sum()), "/", len(orig))


if __name__ == "__main__":
    combined(unsw())
