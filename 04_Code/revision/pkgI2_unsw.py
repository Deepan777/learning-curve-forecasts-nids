"""Work packages I1 (UNSW-NB15 part) and I2: time order and attack sub-categories of the UNSW-NB15 temporal scenarios.

The UNSW-NB15 flow files (UNSW-NB15_1..4.csv) record the attack category but not the sub-category. The release's
ground-truth table (NUSW-NB15_GT.csv: start and last time, attack category, attack subcategory, protocol, source and
destination address and port, attack name) is matched to the attack flows of the task files:
  key: protocol, source address, source port, destination address, destination port (exact), and the flow start time
  within [Start time - 1 s, Last time + 1 s] of the ground-truth record; the ground-truth category must equal the
  flow's attack category. A flow is 'matched' if at least one record qualifies, 'ambiguous' if the qualifying records
  disagree on the sub-category.
Task rows are mapped to raw rows through the 'order' rank (stime, then file position) used when the tasks were built.
Outputs in 13_Results/revision/I/: unsw_match_rates.csv, unsw_temporal_composition.csv, unsw_time_order.csv
"""
import os

import numpy as np
import pandas as pd

import common as C
from lcurve import config, curves, tasks

SCRIPT = "04_Code/revision/pkgI2_unsw.py"
OD = C.outdir("I")
GT = os.path.join(config.UNSW_DIR, "NUSW-NB15_GT.csv")

names = pd.read_csv(os.path.join(config.UNSW_DIR, "NUSW-NB15_features.csv"), encoding="latin-1")["Name"].str.strip().str.lower().tolist()
parts = []
for i in range(1, 5):
    p = pd.read_csv(os.path.join(config.UNSW_DIR, f"UNSW-NB15_{i}.csv"), header=None, names=names, low_memory=False,
                    usecols=["srcip", "sport", "dstip", "dsport", "proto", "stime", "ltime", "attack_cat", "label"])
    parts.append(p)
raw = pd.concat(parts, ignore_index=True)
raw["stime"] = pd.to_numeric(raw["stime"], errors="coerce").astype(np.int64)
o = np.lexsort((np.arange(len(raw)), raw["stime"].to_numpy()))
rank = np.empty(len(raw), np.int64); rank[o] = np.arange(len(raw))
raw["order"] = rank
raw = raw.set_index("order").sort_index()
raw["attack_cat"] = raw["attack_cat"].fillna("").astype(str).str.strip()
for c in ("sport", "dsport"):
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

gt = pd.read_csv(GT, encoding="latin-1", low_memory=False)
gt.columns = [c.strip() for c in gt.columns]
gt = gt.rename(columns={"Start time": "start", "Last time": "last", "Attack category": "cat",
                        "Attack subcategory": "sub", "Protocol": "proto", "Source IP": "srcip", "Source Port": "sport",
                        "Destination IP": "dstip", "Destination Port": "dsport", "Attack Name": "name"})
for c in ("sport", "dsport", "start", "last"):
    gt[c] = pd.to_numeric(gt[c], errors="coerce")
gt["proto"] = gt.proto.astype(str).str.strip().str.lower()
gt["cat"] = gt["cat"].astype(str).str.strip()
gt["sub"] = gt["sub"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
# the release spells some subcategories in singular and plural form (e.g. 'Port Scanner' / 'Port Scanners'):
# within each attack category, a name that equals another name plus a final 's' is mapped to the singular form
for _cat, _g in gt.groupby("cat"):
    _names = {n for n in _g["sub"] if isinstance(n, str)}
    _map = {n: n[:-1] for n in _names if n.endswith("s") and n[:-1] in _names}
    if _map:
        gt.loc[_g.index, "sub"] = _g["sub"].replace(_map)
MIN_NEW_SHARE = 0.01        # a sub-type counts as new only if it forms >= 1% of the resolved target attack flows
key = ["proto", "srcip", "sport", "dstip", "dsport"]
gtg = {k: g[["start", "last", "cat", "sub", "name"]].values for k, g in gt.groupby(key)}

CATMAP = {"Backdoors": "Backdoor"}


def norm_cat(x):
    x = x.strip()
    return CATMAP.get(x, x)


def match(order_idx):
    """Return sub-category per task row (or '' unmatched, '?' ambiguous)."""
    out = []
    r = raw.loc[order_idx]
    for row in r.itertuples():
        k = (str(row.proto).lower(), row.srcip, row.sport, row.dstip, row.dsport)
        cand = gtg.get(k)
        if cand is None:
            out.append(""); continue
        ok = (cand[:, 0] - 1 <= row.stime) & (row.stime <= cand[:, 1] + 1) & \
             np.array([norm_cat(c) == norm_cat(row.attack_cat) for c in cand[:, 2]])
        subs = set(cand[ok, 3])
        out.append("" if not subs else (subs.pop() if len(subs) == 1 else "?"))
    return np.array(out, dtype=object)


fams = ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode"]
mr, comp, tord = [], [], []
for fam in fams:
    Xa, oa, pa = curves._get(tasks.task_name("unsw", fam))
    sub = match(oa)
    np.save(os.path.join(OD, f"unsw_subcategory_{fam}.npy"), sub.astype(str))   # per task attack row (I3)
    mr.append(dict(family=fam, attack_rows=len(oa), matched=float(np.mean(sub != "")),
                   ambiguous=float(np.mean(sub == "?")), unambiguous=float(np.mean((sub != "") & (sub != "?")))))
    sc = dict(sid=f"temporal__unsw__{fam}", kind="temporal", dataset="unsw", family=fam, heldout="")
    for rep in range(C.S["repeats"]):
        a_src, a_val, a_tgt, b_src, b_val, b_tgt = C.scenarios.pools(sc, rep)
        Xb, ob, pb = curves._get("unsw__Benign")
        st_src = raw.loc[np.r_[oa[np.r_[a_src, a_val]], ob[np.r_[b_src, b_val]]], "stime"].values
        st_tgt = raw.loc[np.r_[oa[a_tgt], ob[b_tgt]], "stime"].values
        tord.append(dict(family=fam, rep=rep, max_src=int(st_src.max()), min_tgt=int(st_tgt.min()),
                         tgt_before_src_end=float(np.mean(st_tgt < st_src.max()))))
        if rep == 0:
            s_src = pd.Series(sub[np.r_[a_src, a_val]]); s_tgt = pd.Series(sub[a_tgt])
            ok_s, ok_t = s_src[(s_src != "") & (s_src != "?")], s_tgt[(s_tgt != "") & (s_tgt != "?")]
            ps, pt = ok_s.value_counts(normalize=True), ok_t.value_counts(normalize=True)
            allk = ps.index.union(pt.index)
            tv = 0.5 * float(np.abs(ps.reindex(allk, fill_value=0) - pt.reindex(allk, fill_value=0)).sum())
            new = [s for s in pt.index if s not in ps.index and pt[s] >= MIN_NEW_SHARE]
            comp.append(dict(sid=sc["sid"], family=fam, src_flows=len(s_src), tgt_flows=len(s_tgt),
                             src_resolved=float(len(ok_s) / len(s_src)), tgt_resolved=float(len(ok_t) / len(s_tgt)),
                             n_sub_src=len(ps), n_sub_tgt=len(pt), tv_distance=tv,
                             new_subtypes="; ".join(new), new_share_tgt=float(pt.reindex(new).sum()) if new else 0.0,
                             top_src="; ".join(f"{k} {v:.0%}" for k, v in ps.head(3).items()),
                             top_tgt="; ".join(f"{k} {v:.0%}" for k, v in pt.head(3).items())))
MR, CP, TO = pd.DataFrame(mr), pd.DataFrame(comp), pd.DataFrame(tord)
MR.to_csv(os.path.join(OD, "unsw_match_rates.csv"), index=False)
CP.to_csv(os.path.join(OD, "unsw_temporal_composition.csv"), index=False)
TO.to_csv(os.path.join(OD, "unsw_time_order.csv"), index=False)
led = [(f"I2.unsw.match.{r.family}", f"matched {r.matched:.3f}; ambiguous {r.ambiguous:.3f}; rows {r.attack_rows}")
       for r in MR.itertuples()]
tot = MR.attack_rows.sum()
led.append(("I2.unsw.match.overall", f"unambiguous {(MR.unambiguous * MR.attack_rows).sum() / tot:.3f}; ambiguous "
            f"{(MR.ambiguous * MR.attack_rows).sum() / tot:.3f}; attack rows {tot}"))
led += [(f"I2.unsw.comp.{r.family}", f"TV {r.tv_distance:.3f}; new {r.new_subtypes or 'none'} ({r.new_share_tgt:.3f}); "
         f"resolved src {r.src_resolved:.3f} tgt {r.tgt_resolved:.3f}") for r in CP.itertuples()]
led.append(("I1.unsw.time_order", f"max share of target flows earlier than the last source flow: {TO.tgt_before_src_end.max():.4f}"))
C.ledger_many(led, "13_Results/revision/I/unsw_*.csv", SCRIPT)
pd.set_option("display.width", 250)
print(MR.round(3).to_string(index=False)); print(CP.round(3).to_string(index=False))
print(TO.groupby("family").tgt_before_src_end.max())
