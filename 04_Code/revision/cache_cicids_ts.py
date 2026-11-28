"""Cache: timestamp (seconds since epoch; afternoon hours 1-7 read as 13-19) for every row of the eight CICIDS2017
MachineLearningCVE files, indexed by the global file row ('order') used in the task files. Rows align by position
with the TrafficLabelling files (checked in pkgI1_cicids.py). Output: 13_Results/revision/I/cicids_timestamps.npy"""
import os
import numpy as np
import pandas as pd
import common as C
from lcurve import config, data
TL = os.path.join(config.CICIDS_DIR, "TrafficLabelling")
out = []
for day, fname in data.CICIDS_FILES:
    t = pd.read_csv(os.path.join(TL, fname), encoding="latin1", usecols=lambda c: c.strip() == "Timestamp", dtype=str)
    t = t.dropna(how="all").iloc[:, 0].str.strip()
    ts = pd.to_datetime(t, dayfirst=True, errors="coerce", format="mixed")
    h = ts.dt.hour
    ts = ts.where(~((h >= 1) & (h <= 7)), ts + pd.Timedelta(hours=12))
    out.append(ts.values.astype("datetime64[s]").astype("int64"))
a = np.concatenate(out)
np.save(os.path.join(C.outdir("I"), "cicids_timestamps.npy"), a)
print(len(a), a.min(), a.max())
