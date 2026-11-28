"""Work package I1 (CICIDS2017): does the file order used for the temporal split follow the timestamps?

The 78-feature MachineLearningCVE files carry no timestamps; the GeneratedLabelledFlows (TrafficLabelling) files do.
Rows are aligned day by day by position after removing empty rows, and the alignment is verified on four columns
(Destination Port, Flow Duration, Total Fwd Packets, Label). Timestamps are parsed as day/month/year; the capture ran
from about 08:00 to 17:00, so hours 1-7 written without a period marker are read as afternoon hours (13-19).
For each CICIDS2017 temporal scenario (first 60% of the family's day in file order -> last 40%), reports, separately for
attack and benign flows:
  share_tgt_before_src_end   target flows whose timestamp precedes the latest source timestamp
  share_switch               flows that would change side if the same 60/40 split were made by timestamp
  share_tied_boundary        flows whose timestamp equals the boundary time (indeterminate at the file's resolution)
  resolution                 'seconds' if any timestamp carries seconds in that file, else 'minutes'
Output: 13_Results/revision/I/cicids_time_order.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import common as C
from lcurve import config, curves, data, tasks

SCRIPT = "04_Code/revision/pkgI1_cicids.py"
OD = C.outdir("I")
TL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(config.CICIDS_DIR, "TrafficLabelling")
COLS = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Label"]


def find(day_file):
    for root, _, fs in os.walk(TL):
        for f in fs:
            if f.strip().lower() == day_file.lower():
                return os.path.join(root, f)
    raise FileNotFoundError(day_file)


def parse_ts(s):
    s = s.astype(str).str.strip()
    has_sec = s.str.count(":") >= 2
    t = pd.to_datetime(s, dayfirst=True, errors="coerce", format="mixed")
    h = t.dt.hour
    t = t.where(~((h >= 1) & (h <= 7)), t + pd.Timedelta(hours=12))
    return t, bool(has_sec.any())


ts_global, align = [], []
offset = 0
for day, fname in data.CICIDS_FILES:
    want = set(COLS)
    ml = pd.read_csv(os.path.join(config.CICIDS_DIR, fname), encoding="latin1", low_memory=False, dtype=str,
                     usecols=lambda c: c.strip() in want)
    ml.columns = [c.strip() for c in ml.columns]
    tl = pd.read_csv(find(fname), encoding="latin1", low_memory=False, dtype=str,
                     usecols=lambda c: c.strip() in want | {"Timestamp"})
    tl.columns = [c.strip() for c in tl.columns]
    tl = tl.dropna(how="all").reset_index(drop=True)
    ml = ml.loc[:, ~pd.Index(ml.columns).duplicated()]
    tl = tl.loc[:, ~pd.Index(tl.columns).duplicated()]
    n = len(ml)
    ok = len(tl) == n
    eq = np.nan
    if ok:
        eq = float(np.mean(np.all([ml[c].astype(str).str.strip().values == tl[c].astype(str).str.strip().values
                                   for c in COLS], axis=0)))
    t, sec = parse_ts(tl["Timestamp"]) if ok else (pd.Series([pd.NaT] * n), False)
    align.append(dict(day=day, ml_rows=n, tl_rows=len(tl), same_rows=ok, rows_equal_on_4_columns=eq,
                      resolution="seconds" if sec else "minutes", t_min=str(t.min()), t_max=str(t.max())))
    ts_global.append(pd.Series(t.values, index=np.arange(n) + offset))
    offset += n
TS = pd.concat(ts_global)
AL = pd.DataFrame(align)
AL.to_csv(os.path.join(OD, "cicids_alignment.csv"), index=False)
print(AL.to_string(index=False))

P = C.scenarios.P_ORIG
rows = []
for fam in ["Botnet", "BruteForce", "DDoS", "DoS", "PortScan", "WebAttack"]:
    Xa, oa, pa = curves._get(tasks.task_name("cicids", fam))
    Xb, ob, pb = curves._get("cicids__Benign")
    a_tr, a_te, b_tr, b_te = curves._pools(P, "cicids", fam, "main", "chrono", 0)
    for cls, o, tr, te in (("attack", oa, a_tr, a_te), ("benign", ob, b_tr, b_te)):
        t_tr, t_te = TS.reindex(o[tr]).values, TS.reindex(o[te]).values
        allt = np.r_[t_tr, t_te]
        side_file = np.r_[np.zeros(len(t_tr)), np.ones(len(t_te))]
        boundary = np.sort(allt)[len(t_tr) - 1] if len(t_tr) else np.datetime64("NaT")
        side_time = (allt > boundary).astype(float)
        tied = allt == boundary
        rows.append(dict(family=fam, cls=cls, n_src=len(t_tr), n_tgt=len(t_te),
                         missing_ts=float(np.mean(pd.isna(allt))),
                         share_tgt_before_src_end=float(np.mean(t_te < np.nanmax(t_tr))) if len(t_tr) else np.nan,
                         share_switch=float(np.mean((side_file != side_time) & ~tied)),
                         share_tied_boundary=float(np.mean(tied)),
                         src_first=str(pd.Timestamp(np.nanmin(t_tr))), tgt_last=str(pd.Timestamp(np.nanmax(t_te)))))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OD, "cicids_time_order.csv"), index=False)
led = [(f"I1.cicids.align.{r.day}", f"rows {r.ml_rows}/{r.tl_rows}; equal on 4 columns {r.rows_equal_on_4_columns}; "
        f"{r.resolution}") for r in AL.itertuples()]
led += [(f"I1.cicids.order.{r.family}.{r.cls}", f"target before source end {r.share_tgt_before_src_end:.4f}; switch "
         f"{r.share_switch:.4f}; tied {r.share_tied_boundary:.4f}") for r in R.itertuples()]
C.ledger_many(led, "13_Results/revision/I/cicids_*.csv", SCRIPT)
pd.set_option("display.width", 250)
print(R.round(4).to_string(index=False))
