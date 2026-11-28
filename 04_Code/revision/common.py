"""Shared helpers for the R1 revision analyses: paths, loading of the stored v1.0.2 results, the numbers ledger and the
cluster bootstrap. Nothing here writes to the v1.0.2 result folders."""
from __future__ import annotations

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shiftfc import analysis as A  # noqa: E402
from shiftfc import scenarios  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "13_Results", "revision")
PERFLOW = os.environ.get("LCF_PERFLOW_DIR", os.path.join(ROOT, "06_Experiments", "revision", "perflow"))
LEDGER = os.path.join(ROOT, "revision", "numbers_ledger.csv")
S = scenarios.S
EPS = S["eps"]
SIZES = np.array(S["sizes"], float)
KINDS = ["id", "temporal", "benign", "lovo"]
KIND_NAME = {"id": "in-distribution", "temporal": "temporal", "benign": "benign change", "lovo": "held-out variant"}
DS_NAME = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15", "cicids": "CICIDS2017", "ciciot": "CIC-IoT2023"}


def outdir(pkg):
    d = os.path.join(OUT, pkg)
    os.makedirs(d, exist_ok=True)
    return d


def forecasts():
    """The 495 primary forecasts of v1.0.2 (09_Statistical_Analysis/shift/forecasts.csv)."""
    f = pd.read_csv(os.path.join(ROOT, "09_Statistical_Analysis", "shift", "forecasts.csv"), keep_default_na=False,
                    na_values=[""])
    f["heldout"] = f["heldout"].fillna("").astype(str)
    f = f[f.primary.astype(str) == "True"].reset_index(drop=True)
    for c in ("fc_M1", "fc_M2", "nstar_src", "nstar_tgt"):
        f[c] = f[c].astype(float)
    return f


_CURVES = None


def curves():
    """Per-repeat curve records of the primary scenarios (06_Experiments/shift/curves)."""
    global _CURVES
    if _CURVES is None:
        c, _ = A.load()
        f = forecasts()
        _CURVES = c[c.sid.isin(set(f.sid))].reset_index(drop=True)
    return _CURVES


def signals():
    _, s = A.load()
    return s[s.sid.isin(set(forecasts().sid))].reset_index(drop=True)


def mean_curves():
    """dict (sid, learner) -> (n, mean val error, mean target error, per-repeat target matrix [rep x n])."""
    c = curves()
    out = {}
    for (sid, L), g in c.groupby(["sid", "learner"]):
        pv = g.pivot_table(index="n", columns="rep", values="be_tgt")
        pvv = g.pivot_table(index="n", columns="rep", values="be_val")
        out[(sid, L)] = (pv.index.values.astype(float), pvv.mean(1).values, pv.mean(1).values, pv.values.T,
                         pvv.values.T)
    return out


def cluster_ids(df):
    return (df.dataset + "|" + df.family).values


def cboot(df, stat, b=2000, seed=0, key=None):
    """Cluster bootstrap over dataset x family clusters (as in the manuscript). Returns est, lo, hi, draws."""
    if len(df) == 0:
        return np.nan, np.nan, np.nan, np.array([])
    key = cluster_ids(df) if key is None else key
    groups = {k: df[key == k] for k in np.unique(key)}
    ks = np.array(list(groups))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        pick = rng.choice(ks, len(ks), replace=True)
        v = stat(pd.concat([groups[k] for k in pick]))
        if np.isfinite(v):
            vals.append(v)
    est = float(stat(df))
    if not vals:
        return est, np.nan, np.nan, np.array([])
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), np.array(vals)


def ledger(key, value, source, script, appears="", note=""):
    """Append one number to revision/numbers_ledger.csv (key is unique; a later call replaces an earlier one)."""
    rows = []
    if os.path.exists(LEDGER):
        with open(LEDGER, newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["key"] != key]
    rows.append(dict(key=key, value=value, appears_in=appears, source_file=source, script=script, note=note))
    with open(LEDGER, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "value", "appears_in", "source_file", "script", "note"])
        w.writeheader()
        w.writerows(rows)


def ledger_many(items, source, script):
    """items: iterable of (key, value[, note]). Faster bulk version of ledger()."""
    rows = []
    if os.path.exists(LEDGER):
        with open(LEDGER, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    new = {}
    for it in items:
        k, v = it[0], it[1]
        new[k] = dict(key=k, value=v, appears_in="", source_file=source, script=script,
                      note=it[2] if len(it) > 2 else "")
    keep = [r for r in rows if r["key"] not in new]
    for r in keep:
        if r["key"] in new:
            new[r["key"]]["appears_in"] = r["appears_in"]
    with open(LEDGER, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "value", "appears_in", "source_file", "script", "note"])
        w.writeheader()
        w.writerows(keep + list(new.values()))
