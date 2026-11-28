"""Additions to work packages J and K (read the tier-2 outputs; no new training).

J  disjointness and exact copies over all ten repeats, by dataset and scenario type (extends Section 3.6, which reported
   two repeats); pooled outcomes by source of shift with near-duplicate evaluation flows removed (threshold 1e-3), for
   the sensitivity column of the summary by source of shift.
K  balanced error at the target-calibrated 1%-FPR operating point and at the source-calibrated threshold, per forecast
   (mean over repeats of TPR and FPR at n_max), for the 55 high-AUC and the 101 other variant forecasts with target error
   above 5% at n_max.
Outputs: 13_Results/revision/J/integrity_by_dataset_kind.csv, J/by_source.csv, K/oppoint_be.csv
"""
import glob
import os

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/pkgJK_extra.py"


def integrity():
    rows = []
    for f in glob.glob(os.path.join(C.OUT, "tier2", "*", "rep*.pkl")):
        d = pd.read_pickle(f)["integrity"].copy()
        d["sid"] = os.path.basename(os.path.dirname(f)); d["rep"] = int(os.path.basename(f)[3:-4])
        rows.append(d)
    ig = pd.concat(rows, ignore_index=True)
    ig["dataset"] = ig.sid.str.split("__").str[1]; ig["kind"] = ig.sid.str.split("__").str[0]
    ig["copy_tgt_share"] = ig.exact_copy_tgt / ig.n_tgt
    ig["copy_val_share"] = ig.exact_copy_val / ig.n_val
    g = ig.groupby(["dataset", "kind", "cls"]).agg(
        repeats=("rep", "nunique"), scenarios=("sid", "nunique"),
        overlap=("idx_overlap_src_val", "sum"), overlap_tgt=("idx_overlap_src_tgt", "sum"),
        overlap_vt=("idx_overlap_val_tgt", "sum"), copies_tgt=("exact_copy_tgt", "sum"),
        copy_tgt_mean=("copy_tgt_share", "mean"), copy_tgt_max=("copy_tgt_share", "max"),
        copy_val_mean=("copy_val_share", "mean"), copy_val_max=("copy_val_share", "max")).reset_index()
    g.to_csv(os.path.join(C.outdir("J"), "integrity_by_dataset_kind.csv"), index=False)
    led = [("J.integrity.repeats", f"{ig.groupby('sid').rep.nunique().min()} repeats of {ig.sid.nunique()} scenarios"),
           ("J.integrity.index_overlap_total", int(ig[["idx_overlap_src_val", "idx_overlap_src_tgt",
                                                       "idx_overlap_val_tgt"]].values.sum()))]
    for r in g.itertuples():
        led.append((f"J.integrity.{r.dataset}.{r.kind}.{r.cls}",
                    f"exact copies in target {100 * r.copy_tgt_mean:.2f}% mean, {100 * r.copy_tgt_max:.2f}% max; "
                    f"validation {100 * r.copy_val_mean:.2f}% mean, {100 * r.copy_val_max:.2f}% max; index overlaps "
                    f"{r.overlap + r.overlap_tgt + r.overlap_vt}"))
    C.ledger_many(led, "13_Results/revision/J/integrity_by_dataset_kind.csv", SCRIPT)
    print(g[g.dataset == "ciciot"].round(4).to_string(index=False))


def _composition_sets():
    """Same assignment as pkgI_composition.py (primary summary by source of shift)."""
    tc = pd.read_csv(os.path.join(C.ROOT, "06_Experiments", "audit", "temporal_composition.csv"), keep_default_na=False)
    newsub = set(tc[tc.subtypes_only_in_target.astype(str).str.len() > 0].sid)
    known = set(tc[tc.dataset == "cicids"].sid)
    uc = pd.read_csv(os.path.join(C.OUT, "I", "unsw_temporal_composition.csv"), keep_default_na=False)
    for r in uc.itertuples():
        if r.src_resolved > 0 and str(r.new_subtypes).strip():
            newsub.add(r.sid); known.add(r.sid)
        elif r.src_resolved >= 0.9 and r.tgt_resolved >= 0.9:
            known.add(r.sid)
    return newsub, known


_NEW, _KNOWN = None, None


def source_of(sid, kind):
    global _NEW, _KNOWN
    if _NEW is None:
        _NEW, _KNOWN = _composition_sets()
    if kind != "temporal":
        return {"id": "in-distribution", "benign": "benign change", "lovo": "held-out variant"}[kind]
    if sid in _NEW:
        return "temporal, new sub-types"
    if sid in _KNOWN:
        return "temporal, no new sub-types"
    return "temporal, composition unknown"


def by_source_nd():
    f = O.primary()
    x = pd.read_csv(os.path.join(C.OUT, "J", "excluded_near_duplicates_forecasts.csv"))
    x = x[x.thr == "nd3"].set_index(["sid", "learner"])
    comp = pd.read_csv(os.path.join(C.OUT, "I", "temporal_by_composition.csv")).set_index("sid")
    uc = pd.read_csv(os.path.join(C.OUT, "I", "unsw_temporal_composition.csv")).set_index("sid")
    f = f.set_index(["sid", "learner"])
    for c in ("verifiable", "unsafe"):
        nd = x[f"{c}_nd"].reindex(f.index)
        f[c + "_nd"] = np.where(nd.notna(), nd.astype(object), f[c]).astype(bool)
    f = f.reset_index()
    f["source"] = f.apply(lambda r: source_of(r.sid, r.kind), axis=1)
    rows, led = [], []
    for src, g in f.groupby("source"):
        v = g[g.verifiable_nd]
        cell = f"{int(v.unsafe_nd.sum())}/{len(v)}"
        rows.append(dict(source=src, cell=cell, affected=int(g.set_index(["sid", "learner"]).index.isin(x.index).sum())))
        led.append((f"J.by_source.{src}", f"unsafe {cell} with near-duplicates (1e-3) removed in affected scenarios"))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(C.OUT, "J", "by_source.csv"), index=False)
    C.ledger_many(led, "13_Results/revision/J/by_source.csv", SCRIPT)
    print(R.to_string(index=False))


def oppoint():
    k = pd.read_csv(os.path.join(C.OUT, "K", "oppoint_variant_high_error.csv"))
    m = k.groupby(["sid", "learner", "group"])[["tpr_at_tgt_fpr1", "fpr_at_tgt_fpr1", "tpr_src_cal", "fpr_src_cal",
                                                "pauc_mcclish_1", "e_tgt_max"]].mean().reset_index()
    m["be_tgt_op"] = (m.fpr_at_tgt_fpr1 + 1 - m.tpr_at_tgt_fpr1) / 2
    m["be_src_op"] = (m.fpr_src_cal + 1 - m.tpr_src_cal) / 2
    m.to_csv(os.path.join(C.OUT, "K", "oppoint_be.csv"), index=False)
    led = []
    for gname, g in m.groupby("group"):
        led.append((f"K.be_op.{gname}", f"forecasts {len(g)}; median BE at target 1%-FPR threshold "
                    f"{100 * g.be_tgt_op.median():.1f}% (IQR {100 * g.be_tgt_op.quantile(.25):.1f}-"
                    f"{100 * g.be_tgt_op.quantile(.75):.1f}); at source-calibrated threshold {100 * g.be_src_op.median():.1f}%; "
                    f"BE <= 5% at target threshold {int((g.be_tgt_op <= 0.05).sum())}; <= 1% {int((g.be_tgt_op <= 0.01).sum())}; "
                    f"median default-threshold BE {100 * g.e_tgt_max.median():.1f}%"))
        led.append((f"K.be_src_op.{gname}", f"source-calibrated: BE<=5% {int((g.be_src_op <= 0.05).sum())}; BE<=1% "
                    f"{int((g.be_src_op <= 0.01).sum())} of {len(g)}; median {100 * g.be_src_op.median():.1f}%"))
    C.ledger_many(led, "13_Results/revision/K/oppoint_be.csv", SCRIPT)
    for l in led:
        print(l)


if __name__ == "__main__":
    integrity(); by_source_nd(); oppoint()
