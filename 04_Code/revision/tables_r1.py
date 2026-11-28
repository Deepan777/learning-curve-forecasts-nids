"""Supplementary tables of the R1 revision, written from the result files in 13_Results/revision (and the stored v1.0.2
results) into the SI working copy revision/si_work/.

  python tables_r1.py [name ...]        (default: all available)

Tables that keep a v1 number (S9, S10, S13, S15, S16) are compared cell by cell with the v1 file in 15_Supplementary
and every changed cell is wrapped in \\rev{} (blue in the marked build). New tables are wrapped as a whole. Every row
written is recorded in revision/numbers_ledger.csv (key si.<table>.<row>).
"""
from __future__ import annotations

import math
import os
import re
import sys

import numpy as np
import pandas as pd

import common as C
import outcomes as O

SCRIPT = "04_Code/revision/tables_r1.py"
SI = os.path.join(C.ROOT, "revision", "si_work")
V1 = os.path.join(C.ROOT, "15_Supplementary")
R = C.OUT
KN = {"id": "In-distribution", "temporal": "Temporal", "benign": "Benign change", "lovo": "Held-out variant"}
DN = {"nslkdd": "NSL-KDD", "unsw": "UNSW-NB15", "cicids": "CICIDS2017", "ciciot": "CIC-IoT2023"}
LN = {"LogReg": "LogReg", "kNN1": "1-NN", "kNN5": "5-NN", "RF": "RF", "HGB": "HGB"}
LED = []


# ------------------------------------------------------------------ formatting
def p1(x, d=1):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}"


def ci(lo, hi, d=1):
    return "" if not (np.isfinite(lo) and np.isfinite(hi)) else f" ({100 * lo:.{d}f}--{100 * hi:.{d}f})"


def frac(k, n):
    return f"{int(k)}/{int(n)}"


def rows_of(tex):
    """Body rows of a tabular as lists of cells (rules and multicolumn header lines kept as single strings)."""
    out = []
    for line in tex.splitlines():
        s = line.strip()
        if not s.endswith("\\\\"):
            continue
        out.append([c.strip() for c in s[:-2].split(" & ")])
    return out


def mark_against(v1_name, header, body):
    """Wrap every cell of header+body that differs from the cell at the same position in the v1 table."""
    old = rows_of(open(os.path.join(V1, v1_name), encoding="utf-8").read()) if v1_name else []
    new = []
    for i, row in enumerate([header] + body):
        o = old[i] if i < len(old) else []
        new.append([c if (j < len(o) and o[j] == c) or c == "" else f"\\rev{{{c}}}" for j, c in enumerate(row)])
    return new


def tabular(spec, rows, header_rows=1, extra_header=None, mid=None):
    L = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    if extra_header:
        L += extra_header
    for i, r in enumerate(rows):
        L.append(" & ".join(r) + " \\\\")
        if i == header_rows - 1:
            L.append("\\midrule")
        if mid and i in mid:
            L.append(mid[i])
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L) + "\n"


def write(name, tex, whole_new=False, ledger_rows=None):
    if whole_new:
        tex = "\\rev{%\n" + tex + "}\n"
    with open(os.path.join(SI, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(tex)
    for i, r in enumerate(ledger_rows or []):
        LED.append((f"si.{name[:-4]}.{i}", "; ".join(re.sub(r"\\rev\{(.*)\}", r"\1", c) for c in r)))
    print("wrote", name)


# ------------------------------------------------------------------ A: S9 (outcomes), S10 (breakdown), S13, S16
def s9():
    a = pd.read_csv(os.path.join(R, "A", "outcomes_by_kind.csv")).set_index("kind")
    af = pd.read_csv(os.path.join(R, "S", "allfeat_summary.csv")).set_index("kind")
    cmp_ = pd.read_csv(os.path.join(R, "B", "comparators.csv")).set_index("kind")
    f = O.primary()
    hdr = ["Kind", "Forecasts", "Never reached", "False assurance", "Met at smallest size", "Within $\\times2$ (\\%)",
           "Unsafe (\\%)", "Unsafe, protocol rule (\\%)", "Unsafe, all features (\\%)", "Unsafe, M1 / $\\kappa$ (\\%)"]
    body = []
    for k in C.KINDS:
        r, g = a.loc[k], f[f.kind == k]
        never = int((~np.isfinite(g.nstar_tgt)).sum())
        fa = int((g.category == "false_assurance").sum())
        m1 = cmp_.loc[k, "M1_unsafe"] / cmp_.loc[k, "M1_verifiable"]
        kp = cmp_.loc[k, "kappa_unsafe"] / cmp_.loc[k, "kappa_verifiable"]
        body.append([KN[k], str(int(r.forecasts)), str(never), str(fa), str(int(r.boundary)),
                     p1(r.within2_rate) + ci(r.within2_lo, r.within2_hi),
                     p1(r.unsafe_budget_rate) + ci(r.unsafe_budget_lo, r.unsafe_budget_hi),
                     p1(r.unsafe_protocol_rate), p1(af.loc[k, "rate"]), f"{p1(m1)} / {p1(kp)}"])
    rows = mark_against("supp_followup_outcomes.tex", hdr, body)
    write("supp_followup_outcomes.tex", tabular("lrrrrrrrrr", rows), ledger_rows=rows)


def s10():
    f = O.primary()
    hdr0 = (" & \\multicolumn{5}{c}{Classifier} & \\multicolumn{4}{c}{Dataset} \\\\ "
            "\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}")
    hdr = ["Kind", "LogReg", "1-NN", "5-NN", "RF", "HGB", "NSL-KDD", "UNSW-NB15", "CICIDS2017", "CIC-IoT2023"]
    body = []
    for k in C.KINDS:
        v = f[(f.kind == k) & f.verifiable]
        row = [KN[k]]
        for L in ("LogReg", "kNN1", "kNN5", "RF", "HGB"):
            g = v[v.learner == L]
            row.append(f"{100 * g.unsafe.mean():.0f} ({len(g)})" if len(g) else "--")
        for d in ("nslkdd", "unsw", "cicids", "ciciot"):
            g = v[v.dataset == d]
            row.append(f"{100 * g.unsafe.mean():.0f} ({len(g)})" if len(g) else "--")
        body.append(row)
    old = rows_of(open(os.path.join(V1, "supp_unsafe_breakdown.tex"), encoding="utf-8").read())
    rows = []
    for i, row in enumerate([hdr] + body):
        o = old[i] if i < len(old) else []
        rows.append([c if (j < len(o) and o[j] == c) else f"\\rev{{{c}}}" for j, c in enumerate(row)])
    tex = tabular("lrrrrrrrrr", rows, extra_header=[hdr0])
    write("supp_unsafe_breakdown.tex", tex, ledger_rows=rows)


def s13():
    s = pd.read_csv(os.path.join(R, "A", "sensitivity.csv"))
    hdr0 = (" & \\multicolumn{3}{c}{In-distribution} & \\multicolumn{3}{c}{Temporal} & \\multicolumn{3}{c}{Benign change}"
            " & \\multicolumn{3}{c}{Held-out variant} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}")
    hdr = ["Setting"] + ["within", "unsafe", "protocol"] * 4
    sets = [((0.01, 128, 2.0), "primary: 1\\%, $n\\le128$, $\\times2$"), ((0.05, 128, 2.0), "target 5\\%"),
            ((0.01, 64, 2.0), "pilot $n\\le64$"), ((0.01, 256, 2.0), "pilot $n\\le256$"),
            ((0.01, 128, 1.5), "tolerance $\\times1.5$"), ((0.01, 128, 3.0), "tolerance $\\times3$")]
    body = []
    for (e, p, k), name in sets:
        g = s[(s.eps == e) & (s.pilot == p) & (s.k == k)].set_index("kind")
        row = [name]
        for kd in C.KINDS:
            r = g.loc[kd]
            row += [p1(r.within_share), p1(r.unsafe_budget_share), p1(r.unsafe_protocol_share)]
        body.append(row)
    rows = [hdr] + body
    write("supp_robustness.tex", tabular("l" + "rrr" * 4, rows, extra_header=[hdr0]), whole_new=True, ledger_rows=rows)


def s16():
    """Operational definition: rules, grid reads, interval-censored classes, boundary and infinite forecasts."""
    a = pd.read_csv(os.path.join(R, "A", "outcomes_by_kind.csv")).set_index("kind")
    tb = pd.read_csv(os.path.join(R, "A", "turnbull_km.csv")).set_index("kind")
    hdr = ["Scenario type", "Forecasts", "Infinite", "Met at smallest size", "Verifiable", "Unsafe, budget rule",
           "Unsafe, protocol rule", "Pessimistic", "Optimistic", "Interval-censored safe / unsafe / undetermined",
           "Turnbull median interval", "Kaplan--Meier median"]
    body = []
    for k in C.KINDS:
        r, t = a.loc[k], tb.loc[k]
        hi = "$\\infty$" if not np.isfinite(t.turnbull_median_interval_hi) else f"{t.turnbull_median_interval_hi:,.0f}"
        km = "not reached" if not np.isfinite(t.km_median) else f"{t.km_median:.0f}"
        body.append([KN[k], str(int(r.forecasts)), str(int(r.infinite)), str(int(r.boundary)),
                     str(int(r.verifiable_budget)), str(int(r.unsafe_budget)), str(int(r.unsafe_protocol)),
                     str(int(r.unsafe_pessimistic)), str(int(r.unsafe_optimistic)),
                     f"{int(r.ic_safe)} / {int(r.ic_unsafe)} / {int(r.ic_undetermined)}",
                     f"({t.turnbull_median_interval_lo:,.0f}, {hi}]", km])
    rows = [hdr] + body
    write("supp_forecast_definitions.tex", tabular("lrrrrrrrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ B: bounds, verifiability, comparators
def bounds():
    b = pd.read_csv(os.path.join(R, "B", "bounds.csv"))
    inf = pd.read_csv(os.path.join(R, "B", "infinite.csv")).set_index("kind")
    hdr = ["Scenario type", "Benchmark", "Forecasts", "Infinite (target reached)", "Finite", "Known safe",
           "Known unsafe", "Unresolved", "Unsafe among verifiable (\\%)", "Bounds over finite (\\%)",
           "Bounds, protocol rule (\\%)"]
    body = []
    for k in C.KINDS:
        for lvl, d in [("kind", None)] + [("kind+dataset", d) for d in ("nslkdd", "unsw", "cicids", "ciciot")]:
            sel = (b.kind == k) & (b.level == lvl) & ((b.dataset == d) if d else b.dataset.isna())
            g, gp = b[sel & (b.rule == "budget")], b[sel & (b.rule == "protocol")]
            if not len(g):
                continue
            r, rp = g.iloc[0], gp.iloc[0]
            infs = f"{int(r.infinite)} ({int(inf.loc[k, 'target_reached'])})" if d is None else str(int(r.infinite))
            body.append([KN[k] if d is None else "", "all" if d is None else DN[d], str(int(r.forecasts)), infs,
                         str(int(r.finite)), str(int(r.known_safe)), str(int(r.known_unsafe)), str(int(r.unresolved)),
                         p1(r.verifiable_rate), f"{p1(r.lower)}--{p1(r.upper)}", f"{p1(rp.lower)}--{p1(rp.upper)}"])
    rows = [hdr] + body
    write("r1_bounds.tex", tabular("llrrrrrrrrr", rows), whole_new=True, ledger_rows=rows)


def verif():
    v = pd.read_csv(os.path.join(R, "B", "verif_vs_unverif.csv"))
    vn = {"log2_fc": "$\\log_2\\hat n$", "log2_nmax": "$\\log_2 n_{\\max}$",
          "e_val_128": "source validation error at $n=128$ (\\%)", "e_tgt_max": "target error at $n_{\\max}$ (\\%)",
          "c2st_auc": "C2ST", "c2st_adj": "C2ST, adjusted", "ks_share": "KS share", "pilot_width": "pilot width"}
    hdr = ["Variable", "Verifiable (339)", "Unverifiable (71)", "Difference (95\\% interval)"]
    body = []
    for var, name in vn.items():
        r = v[(v.kind == "all") & (v.variable == var)].iloc[0]
        sc = 100 if var.startswith("e_") else 1
        d = 2 if sc == 1 else 1
        body.append([name, f"{sc * r.mean_verifiable:.{d}f}", f"{sc * r.mean_unverifiable:.{d}f}",
                     f"{sc * r['diff']:.{d}f} ({sc * r.lo:.{d}f} to {sc * r.hi:.{d}f})"])
    rows = [hdr] + body
    write("r1_verifiability.tex", tabular("lrrr", rows), whole_new=True, ledger_rows=rows)


def comparators():
    c = pd.read_csv(os.path.join(R, "B", "comparators.csv")).set_index("kind")
    hdr = ["Scenario type", "Common verifiable", "Unsafe, M2", "Unsafe, M1", "Unsafe, $\\kappa$",
           "M1 $-$ M2 (points)", "$\\kappa$ $-$ M2 (points)", "Bounds M2 / M1 / $\\kappa$ (\\%)"]
    body = []
    for k in ["id", "temporal", "benign", "lovo", "all"]:
        r = c.loc[k]
        bd = " / ".join("--".join(f"{100 * float(x):.1f}" for x in r[f"{m}_bounds"].split("-"))
                        for m in ("M2", "M1", "kappa"))
        body.append([KN.get(k, "All"), str(int(r.common_verifiable)), str(int(r.unsafe_M2)), str(int(r.unsafe_M1)),
                     str(int(r.unsafe_kappa)),
                     f"{100 * r.M1_minus_M2:.1f} ({100 * r.M1_minus_M2_lo:.1f} to {100 * r.M1_minus_M2_hi:.1f})",
                     f"{100 * r.kappa_minus_M2:.1f} ({100 * r.kappa_minus_M2_lo:.1f} to {100 * r.kappa_minus_M2_hi:.1f})",
                     bd])
    rows = [hdr] + body
    write("r1_comparators.tex", tabular("lrrrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ C: plateau
def plateau():
    p = pd.read_csv(os.path.join(R, "C", "plateau_summary.csv")).set_index("kind")
    hdr = ["Scenario type", "Never reached 1\\%", "No detectable decline", "Slow decline", "Fast decline",
           "$n_{\\max}\\le1{,}024$", "Change over last two doublings, median (90th pct.)", "Target error at $n_{\\max}$, median (range)"]
    body = []
    for k in C.KINDS:
        r = p.loc[k]
        body.append([KN[k], str(int(r.never_reached)), f"{int(r.no_decline)} ({int(r.no_decline_strong)})",
                     f"{int(r.slow_decline)} ({int(r.slow_decline_strong)})",
                     f"{int(r.fast_decline)} ({int(r.fast_decline_strong)})", str(int(r.weak_nmax_le_1024)),
                     f"{r.median_abs_dpp2:.2f} ({r.q90_abs_dpp2:.2f})",
                     f"{r.e_tgt_max_median:.1f} ({r.e_tgt_max_range})"])
    rows = [hdr] + body
    write("r1_plateau.tex", tabular("lrrrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ D: pilot information and single pilots
def pilot():
    d1 = pd.read_csv(os.path.join(R, "D", "D1_summary.csv")).set_index("kind")
    d2 = pd.read_csv(os.path.join(R, "D", "D2_summary.csv")).set_index("kind")
    sp = pd.read_csv(os.path.join(R, "D", "D2_spread_summary.csv")).set_index("kind")
    hdr = ["Scenario type", "Training labels per repeat", "Validation attack labels per repeat, median (range)",
           "Validation benign labels per repeat, median (range)", "Labels per repeat, median (range)",
           "Distinct labels, 10 repeats, median (range)",
           "Within $\\times2$, mean curve (\\%)", "Within $\\times2$, single pilot (\\%)", "Unsafe, mean curve (\\%)",
           "Unsafe, single pilot (\\%)", "Spread of $\\log_2\\hat n_r$, median (90th pct.)"]
    body = []
    for k in C.KINDS:
        a, b, s = d1.loc[k], d2.loc[k], sp.loc[k]
        body.append([KN[k], f"{a.train_labels_per_rep_median:,.0f}",
                     f"{a.val_attack_per_rep_median:,.0f} ({a.val_attack_per_rep_min:,.0f}--{a.val_attack_per_rep_max:,.0f})",
                     f"{a.val_benign_per_rep_median:,.0f} ({a.val_benign_per_rep_min:,.0f}--{a.val_benign_per_rep_max:,.0f})",
                     f"{a.labels_per_rep_median:,.0f} ({a.labels_per_rep_min:,.0f}--{a.labels_per_rep_max:,.0f})",
                     f"{a.distinct_total_median:,.0f} ({a.distinct_total_min:,.0f}--{a.distinct_total_max:,.0f})",
                     p1(b.within_mean_curve), f"{p1(b.within_mean)} ({p1(b.within_p10)}--{p1(b.within_p90)})",
                     p1(b.unsafe_mean_curve), f"{p1(b.unsafe_mean)} ({p1(b.unsafe_p10)}--{p1(b.unsafe_p90)})",
                     f"{s.median_log2_range:.2f} ({s.p90_log2_range:.2f})"])
    rows = [hdr] + body
    write("r1_pilot.tex", tabular("lrrrrrrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ H: benchmarks, weighting, leave-one-out, excess
def benchmarks():
    pb = pd.read_csv(os.path.join(R, "H", "per_benchmark.csv"))
    w = pd.read_csv(os.path.join(R, "H", "weighting.csv"))
    lo = pd.read_csv(os.path.join(R, "H", "lobo.csv"))
    ex = pd.read_csv(os.path.join(R, "H", "excess.csv"))
    un = pd.read_csv(os.path.join(R, "H", "units.csv")).set_index("kind")
    hdr = ["Scenario type", "Benchmark", "Families", "Within $\\times2$ (\\%)", "Unsafe, budget rule (\\%)",
           "Unsafe, protocol rule (\\%)", "Without this benchmark: unsafe (\\%)"]
    body = []
    for k in C.KINDS:
        for r in pb[pb.kind == k].itertuples():
            l = lo[(lo.kind == k) & (lo.outcome == "unsafe_budget") & (lo.omitted == r.dataset)]
            body.append(["", DN[r.dataset], str(r.families),
                         f"{p1(r.within2)} [{r.within2_k}/{r.within2_n}]" + ci(r.within2_lo, r.within2_hi),
                         f"{p1(r.unsafe_budget)} [{r.unsafe_budget_k}/{r.unsafe_budget_n}]" + ci(r.unsafe_budget_lo, r.unsafe_budget_hi),
                         f"{p1(r.unsafe_protocol)} [{r.unsafe_protocol_k}/{r.unsafe_protocol_n}]",
                         p1(l.pooled.iloc[0]) if len(l) else "--"])
        wu = w[(w.kind == k) & (w.outcome == "unsafe_budget")].iloc[0]
        ww = w[(w.kind == k) & (w.outcome == "within2")].iloc[0]
        e = ex[(ex.kind == k) & (ex.rule == "budget")]
        exs = (f"; excess over in-distribution {p1(e.pooled.iloc[0])}" + ci(e.lo.iloc[0], e.hi.iloc[0])) if len(e) else ""
        body.append([KN[k], "pooled; family-, benchmark-weighted", f"{int(un.loc[k, 'clusters_verifiable'])} clusters",
                     f"{p1(ww.pooled)}; {p1(ww.family_weighted)}; {p1(ww.benchmark_weighted)}",
                     f"{p1(wu.pooled)}; {p1(wu.family_weighted)}; {p1(wu.benchmark_weighted)}", "", exs.lstrip("; ")])
    rows = [hdr] + body
    write("r1_benchmarks.tex", tabular("llrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ I: summary by source of shift; UNSW composition
def unsw_composition():
    u = pd.read_csv(os.path.join(R, "I", "unsw_temporal_composition.csv"))
    m = pd.read_csv(os.path.join(R, "I", "unsw_match_rates.csv")).set_index("family")
    t = pd.read_csv(os.path.join(R, "I", "temporal_by_composition.csv")).set_index("sid")
    hdr = ["Family", "Matched unambiguously (\\%)", "Source period (S1): main sub-types", "Target period (S2): main sub-types",
           "Sub-types only in target (share of target)", "TV", "Unsafe"]
    body = []
    for r in u.itertuples():
        tt = t.loc[r.sid]
        new = "--" if r.src_resolved == 0 else ("none" if not isinstance(r.new_subtypes, str) else
                                                 f"{r.new_subtypes} ({100 * r.new_share_tgt:.1f}\\%)")
        body.append([r.family, f"{100 * m.loc[r.family, 'unambiguous']:.1f}",
                     (r.top_src if isinstance(r.top_src, str) else "unresolved").replace("%", "\\%"),
                     (r.top_tgt if isinstance(r.top_tgt, str) else "--").replace("%", "\\%"), new,
                     "--" if r.src_resolved == 0 else f"{r.tv_distance:.2f}", frac(tt.unsafe, tt.verifiable)])
    rows = [hdr] + body
    write("r1_unsw_composition.tex",
          tabular("l>{\\raggedright}p{1.4cm}>{\\raggedright}p{4.2cm}>{\\raggedright}p{4.2cm}>{\\raggedright}p{2.6cm}rr",
                  rows), whole_new=True, ledger_rows=rows)


def s15():
    """Table S15 under the budget rule (unsafe column); UNSW-NB15 row points to the new table."""
    t = pd.read_csv(os.path.join(R, "I", "temporal_by_composition.csv")).set_index("sid")
    src = open(os.path.join(V1, "supp_temporal_composition.tex"), encoding="utf-8").read()
    fam = {"Botnet": "Botnet", "Brute force": "BruteForce", "DDoS": "DDoS", "DoS": "DoS", "Port scan": "PortScan",
           "Web attack": "WebAttack"}
    out = []
    for line in src.splitlines():
        cells = line.strip()[:-2].split(" & ") if line.strip().endswith("\\\\") else None
        if cells and cells[0] in fam:
            r = t.loc[f"temporal__cicids__{fam[cells[0]]}"]
            new = frac(r.unsafe, r.verifiable)
            cells[-1] = new if new == cells[-1] else f"\\rev{{{new}}}"
            line = " & ".join(cells) + " \\\\"
        elif cells and cells[0].startswith("UNSW"):
            line = ("\\rev{UNSW-NB15 (8 families)} & \\multicolumn{4}{l}{\\rev{see Supplementary Table~\\ref{tab:unswcomp}}} & "
                    f"\\rev{{{frac(t.loc[[s for s in t.index if 'unsw' in s], 'unsafe'].sum(), t.loc[[s for s in t.index if 'unsw' in s], 'verifiable'].sum())}}} \\\\")
        out.append(line)
    tex = "\n".join(out) + "\n"
    write("supp_temporal_composition.tex", tex, ledger_rows=[[l] for l in out if "\\\\" in l])


def by_source():
    """I4: one summary by source of shift with sensitivity columns (filled as the packages become available)."""
    s = pd.read_csv(os.path.join(R, "I", "summary_by_source.csv"))
    a = pd.read_csv(os.path.join(R, "A", "outcomes_by_kind.csv")).set_index("kind")
    for src, kd in (("in-distribution", "id"), ("benign change", "benign"), ("held-out variant", "lovo")):
        i = s.index[s.source == src][0]          # one interval per quantity: the package-A bootstrap
        s.loc[i, ["lo", "hi"]] = a.loc[kd, ["unsafe_budget_lo", "unsafe_budget_hi"]].values
    ccp = os.path.join(R, "I", "common_composition_by_source.csv")
    if os.path.exists(ccp):
        cc = pd.read_csv(ccp)
        cc["protocol"] = "--"
        j = s.index[s.source == "temporal, new sub-types"][0]
        s = pd.concat([s.loc[:j], cc, s.loc[j + 1:]], ignore_index=True)
    sens = {}
    for tag, path in (("J", os.path.join(R, "J", "by_source.csv")), ("allfeat", os.path.join(R, "S", "by_source.csv")),
                      ("N", os.path.join(R, "N", "by_source.csv")), ("I3", os.path.join(R, "I", "common_composition_by_source.csv"))):
        if os.path.exists(path):
            sens[tag] = pd.read_csv(path).set_index("source")
    hdr = ["Source of shift", "Scenarios", "Forecasts", "Verifiable", "Unsafe (\\%)", "Bounds over finite (\\%)",
           "Protocol rule", "Near-duplicates removed", "Artefact features kept", "Without destination port"]
    body = []
    for r in s.itertuples():
        row = [r.source[0].upper() + r.source[1:], str(r.scenarios), str(r.forecasts), str(r.verifiable),
               (f"{p1(r.rate)} [{r.unsafe}/{r.verifiable}]" + ci(r.lo, r.hi)) if r.verifiable else "--",
               f"{p1(r.bound_lower)}--{p1(r.bound_upper)}", r.protocol]
        for tag in ("J", "allfeat", "N"):
            row.append(sens[tag].loc[r.source, "cell"] if tag in sens and r.source in sens[tag].index else "--")
        body.append(row)
    rows = [hdr] + body
    write("r1_by_source.tex", tabular("lrrrrrrrrr", rows), whole_new=True, ledger_rows=rows)


SIG = {"conf_drop": "Confidence drop", "ks_share": "KS share", "disagree_delta": "Disagreement change",
       "c2st_auc": "C2ST", "c2st_adj": "C2ST, label-shift adjusted", "pilot_width": "Pilot width (no target data)"}


def _pooled(folds, sig, method="emp"):
    g = folds[(folds.signal == sig) & (folds.method == method)]
    acc, uns, el = g.accepted.sum(), g.unsafe_acc.sum(), g.eligible.sum()
    return acc, uns, el


# ------------------------------------------------------------------ F, G: scores, prevalence, threshold transfer
def s11():
    lb = pd.read_csv(os.path.join(R, "F", "scores_labelblind.csv")).set_index("signal")
    pm = pd.read_csv(os.path.join(R, "A", "scores.csv"))
    pm = pm[pm.rule == "budget"].set_index("signal")
    fl = pd.read_csv(os.path.join(R, "G", "labelblind", "folds.csv"))
    fp = pd.read_csv(os.path.join(R, "G", "prevmatched", "folds.csv"))
    fl, fp = fl[fl.rule == "budget"], fp[fp.rule == "budget"]
    hdr = ["Score", "AUROC, all", "AUROC, shifted only", "AURC", "Unsafe at 50\\% cov.", "Unsafe at 75\\% cov.", "LODO coverage",
           "LODO unsafe", "AUROC, prevalence-matched", "LODO unsafe, prevalence-matched"]
    body = []
    for s_, name in SIG.items():
        r, q = lb.loc[s_], pm.loc[s_]
        a, u, e = _pooled(fl, s_)
        a2, u2, e2 = _pooled(fp, s_)
        body.append([name, f"{r.auroc:.2f} ({r.lo:.2f}--{r.hi:.2f})",
                     f"{r.auroc_shift:.2f} ({r.lo_shift:.2f}--{r.hi_shift:.2f})", f"{r.aurc:.3f}",
                     p1(r.risk50), p1(r.risk75), f"{p1(a / e)} [{a}]", p1(u / a) if a else "--",
                     f"{q.auroc:.2f} ({q.auroc_lo:.2f}--{q.auroc_hi:.2f})", p1(u2 / a2) if a2 else "--"])
    base = lb.loc["ks_share"]
    body.append(["No abstention", "0.50", "0.50", f"{base.unsafe / base.n:.3f}", p1(base.unsafe / base.n), p1(base.unsafe / base.n), "100.0",
                 p1(base.unsafe / base.n), "0.50", p1(base.unsafe / base.n)])
    rows = [hdr] + body
    write("supp_signals.tex", tabular("lrrrrrrrrr", rows, mid={len(rows) - 2: "\\midrule"}), whole_new=True,
          ledger_rows=rows)


def s12():
    f2 = pd.read_csv(os.path.join(R, "F", "F2_prevalence_shift.csv"))
    hdr = ["Score", "attack share 1\\%", "5\\%", "source share", "60\\%"]
    body = []
    for s_ in ("c2st_auc", "c2st_adj", "ks_share", "conf_drop", "disagree_delta"):
        g = f2[f2.signal == s_].set_index("sample")
        body.append([SIG[s_]] + [f"{100 * g.loc[k, 'id_abstain_share']:.0f}" for k in
                                 ("share_0.01", "share_0.05", "share_src", "share_0.6")])
    rows = [hdr] + body
    write("supp_prevalence_alarms.tex", tabular("lrrrr", rows), whole_new=True, ledger_rows=rows)


def prevshift():
    f2 = pd.read_csv(os.path.join(R, "F", "F2_prevalence_shift.csv"))
    f3 = pd.read_csv(os.path.join(R, "F", "F3_bbse_diagnostics.csv"))
    lab = {"share_0.01": "1\\%", "share_0.05": "5\\%", "share_src": "source share", "share_0.6": "60\\%"}
    hdr = ["Attack share", "Score", "AUROC, all", "AUROC, shifted", "LODO accepted", "Unsafe among accepted",
           "Variant accepted (unsafe)", "In-distribution tasks abstained (\\%)"]
    body = []
    for k in ("share_0.01", "share_0.05", "share_src", "share_0.6"):
        for i, s_ in enumerate(("conf_drop", "ks_share", "c2st_auc", "c2st_adj", "disagree_delta")):
            r = f2[(f2["sample"] == k) & (f2.signal == s_)].iloc[0]
            body.append([lab[k] if i == 0 else "", SIG[s_], f"{r.auroc:.2f}", f"{r.auroc_shift:.2f}",
                         str(int(r.lodo_accepted)), f"{int(r.lodo_unsafe)} ({p1(r.lodo_risk)}\\%)" if r.lodo_accepted else "--",
                         f"{int(r.accepted_lovo)} ({int(r.unsafe_acc_lovo)})", f"{100 * r.id_abstain_share:.0f}"])
    rows = [hdr] + body
    write("r1_prevshift.tex", tabular("llrrrrrr", rows, mid={5: "\\midrule", 10: "\\midrule", 15: "\\midrule"}),
          whole_new=True, ledger_rows=rows)
    hdr2 = ["Sample", "In-distribution", "Temporal", "Benign change", "Held-out variant"]
    body2 = []
    for k in ("labelblind", "share_0.01", "share_0.05", "share_src", "share_0.6"):
        g = f3[f3["sample"] == k].set_index("kind")
        body2.append([{"labelblind": "label-blind"}.get(k, lab.get(k, k))] +
                     [p1(g.loc[kd, "clip0"]) for kd in C.KINDS])
    rows2 = [hdr2] + body2
    write("r1_bbse.tex", tabular("lrrrr", rows2), whole_new=True, ledger_rows=rows2)


def folds():
    fl = pd.read_csv(os.path.join(R, "G", "labelblind", "folds.csv"))
    ne = pd.read_csv(os.path.join(R, "G", "labelblind", "nested.csv"))
    fl, ne = fl[fl.rule == "budget"], ne[ne.rule == "budget"]
    hdr = ["Score", "Held-out benchmark", "Cutoff", "Eligible (shifted)", "Accepted (shifted)",
           "Unsafe among accepted (shifted)", "Selective risk (\\%)", "Nested 95\\% interval (\\%)",
           "Risk-controlling: accepted (unsafe)"]
    body = []
    for s_ in ("conf_drop", "ks_share", "c2st_adj"):
        for i, d in enumerate(("cicids", "ciciot", "nslkdd", "unsw")):
            r = fl[(fl.signal == s_) & (fl.method == "emp") & (fl.heldout == d)].iloc[0]
            q = fl[(fl.signal == s_) & (fl.method == "rc") & (fl.heldout == d)].iloc[0]
            n = ne[(ne.signal == s_) & (ne.heldout == d)].iloc[0]
            body.append([SIG[s_] if i == 0 else "", DN[d], f"{r.cutoff:.3f}", f"{r.eligible} ({r.eligible_shift})",
                         f"{r.accepted} ({r.accepted_shift})", f"{r.unsafe_acc} ({r.unsafe_acc_shift})",
                         p1(r.risk) if r.accepted else "--", f"{p1(n.risk_lo)}--{p1(n.risk_hi)}",
                         f"{q.accepted} ({q.unsafe_acc})"])
        a, u, e = _pooled(fl, s_)
        qa, qu, _ = _pooled(fl, s_, "rc")
        n = ne[(ne.signal == s_) & (ne.heldout == "pooled")].iloc[0]
        body.append(["", "pooled", "", str(e), str(a), str(u), p1(u / a) if a else "--",
                     f"{p1(n.risk_lo)}--{p1(n.risk_hi)}", f"{qa} ({qu})"])
    rows = [hdr] + body
    write("r1_folds.tex", tabular("llrrrrrrr", rows, mid={5: "\\midrule", 10: "\\midrule"}), whole_new=True,
          ledger_rows=rows)


# ------------------------------------------------------------------ E: cross-fitted source requirement
def crossfit():
    e = pd.read_csv(os.path.join(R, "E", "crossfit_summary.csv")).set_index("kind")
    hdr = ["Scenario type", "Forecasts, cross-fitted", "Median (IQR)", "Within $\\times2$ (\\%)",
           "Forecasts, same repeats", "Median", "Within $\\times2$ (\\%)", "Median $\\log_2(n^*_{\\mathrm{src}}/n^*_{\\mathrm{tgt}})$, cross-fitted (forecasts)"]
    body = []
    for k in C.KINDS:
        r = e.loc[k]
        body.append([KN[k], str(int(r.n_cf)), f"{r.median_cf:.2f} ({r.q25_cf:.2f} to {r.q75_cf:.2f})", p1(r.within2_cf),
                     str(int(r.n_orig)), f"{r.median_orig:.2f}", p1(r.within2_orig),
                     f"{r.shift_median_cf:.2f} ({int(r.n_shift)})"])
    rows = [hdr] + body
    write("r1_crossfit.tex", tabular("lrrrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ J: near-duplicates
def neardup():
    s = pd.read_csv(os.path.join(R, "J", "excluded_summary.csv"))
    hdr = ["Threshold", "Scenario type", "Forecasts in affected scenarios", "Within $\\times2$, all flows",
           "Within $\\times2$, near-duplicates removed", "Unsafe, all flows", "Unsafe, near-duplicates removed"]
    body = []
    for thr, tn in (("nd3", "$10^{-3}$"), ("nd2", "$10^{-2}$")):
        for i, k in enumerate(C.KINDS):
            r = s[(s.thr == thr) & (s.kind == k)]
            if not len(r):
                continue
            r = r.iloc[0]
            body.append([tn if i == 0 else "", KN[k], str(r.forecasts), r.within_orig, r.within_nd, r.unsafe_orig,
                         r.unsafe_nd])
    rows = [hdr] + body
    write("r1_neardup.tex", tabular("llrrrrr", rows, mid={4: "\\midrule"}), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ K: ranking versus operating point
def oppoint():
    k = pd.read_csv(os.path.join(R, "K", "oppoint_be.csv"))
    hdr = ["Group", "Forecasts", "Target AUC", "BE, default threshold (\\%)", "TPR at target FPR 1\\% (\\%)",
           "Standardised pAUC, FPR $\\le$1\\% / $\\le$5\\%", "TPR / FPR, source-calibrated (\\%)",
           "BE at 1\\%-FPR threshold (\\%)", "BE $\\le$5\\% / $\\le$1\\%"]
    kk = pd.read_csv(os.path.join(R, "K", "oppoint_variant_high_error.csv"))
    body = []
    for gname, label in (("auc_ge_0.95", "AUC $\\ge$0.95"), ("auc_lt_0.95", "AUC $<$0.95")):
        g = k[k.group == gname]
        a = kk[kk.group == gname].groupby(["sid", "learner"])[["auc_tgt_max", "pauc_mcclish_5"]].mean()
        q = lambda x: f"{100 * x.median():.1f} ({100 * x.quantile(.25):.1f}--{100 * x.quantile(.75):.1f})"
        body.append([label, str(len(g)), f"{a.auc_tgt_max.median():.3f}", q(g.e_tgt_max), q(g.tpr_at_tgt_fpr1),
                     f"{g.pauc_mcclish_1.median():.3f} / {a.pauc_mcclish_5.median():.3f}",
                     f"{100 * g.tpr_src_cal.median():.1f} / {100 * g.fpr_src_cal.median():.2f}", q(g.be_tgt_op),
                     f"{int((g.be_tgt_op <= 0.05).sum())} / {int((g.be_tgt_op <= 0.01).sum())}"])
    rows = [hdr] + body
    write("r1_oppoint.tex", tabular("lrrrrrrrr", rows), whole_new=True, ledger_rows=rows)


# ------------------------------------------------------------------ L1: threshold recalibration
def recal():
    s = pd.read_csv(os.path.join(R, "L1", "recal_summary.csv"))
    hdr = ["Scenario type", "Training size", "$m$ per class", "Forecasts", "Median BE, default (\\%)",
           "Median BE, recalibrated (\\%)", "Reaching 1\\%: default / recalibrated (\\%)", "Unsafe made safe"]
    body = []
    for k in ("temporal", "lovo"):
        for at, an in (("budget", "budget $B$"), ("nmax", "$n_{\\max}$")):
            for i, m in enumerate((5, 10, 25, 50, 100)):
                r = s[(s.kind == k) & (s["at"] == at) & (s.m == m)].iloc[0]
                body.append([KN[k] if (at == "budget" and i == 0) else "", an if i == 0 else "", str(m),
                             str(int(r.forecasts)), p1(r.median_be_def, 2), p1(r.median_be_rc, 2),
                             f"{p1(r.share_reach_def)} / {p1(r.share_reach_rc)}",
                             f"{int(r.made_safe)}/{int(r.unsafe_forecasts)}"])
    rows = [hdr] + body
    write("r1_recal.tex", tabular("llrrrrrr", rows, mid={10: "\\midrule"}), whole_new=True, ledger_rows=rows)


def common():
    """I3: temporal scenarios at common sub-type composition (CICIDS2017 and UNSW-NB15)."""
    a = pd.read_csv(os.path.join(R, "I", "I3_summary.csv"))
    b = pd.read_csv(os.path.join(R, "I", "I3_unsw_common_composition.csv"))
    b = b.groupby("sid").agg(verifiable=("verifiable", "sum"), unsafe=("unsafe", "sum"),
                             verifiable_common=("verifiable_common", "sum"), unsafe_common=("unsafe_common", "sum"),
                             e_max_median=("e_max", "median"), e_max_common_median=("e_max_common", "median"),
                             kept=("share_target_kept", "mean")).reset_index()
    tc = pd.read_csv(os.path.join(R, "I", "temporal_by_composition.csv")).set_index("sid")
    uc = pd.read_csv(os.path.join(R, "I", "unsw_temporal_composition.csv"), keep_default_na=False).set_index("sid")
    hdr = ["Scenario", "New sub-types in target", "Unsafe, observed composition", "Unsafe, common composition",
           "Target error at $n_{\\max}$, observed / common (\\%)"]
    body = []
    for d in (a, b):
        for r in d.itertuples():
            ds, fam = r.sid.split("__")[1:3]
            if ds == "cicids":
                nw = tc.loc[r.sid, "subtypes_only_in_target"]
                nw = "none" if not isinstance(nw, str) or not nw else nw.replace("Web Attack ", "").replace("Sql Injection", "SQL Injection")
            else:
                nw = uc.loc[r.sid, "new_subtypes"] or "none"
            body.append([f"{DN[ds]} {fam}", nw, frac(r.unsafe, r.verifiable), frac(r.unsafe_common, r.verifiable_common),
                         f"{100 * r.e_max_median:.2f} / {100 * r.e_max_common_median:.2f}"])
    cc = pd.read_csv(os.path.join(R, "I", "common_composition_by_source.csv")).iloc[0]
    full = pd.read_csv(os.path.join(R, "I", "summary_by_source.csv")).set_index("source").loc["temporal, new sub-types"]
    body.append(["Scenarios with new sub-types", "", f"{int(full.unsafe)}/{int(full.verifiable)}", f"{int(cc.unsafe)}/{int(cc.verifiable)}"
                 + ci(cc.lo, cc.hi), ""])
    rows = [hdr] + body
    write("r1_common.tex", tabular("llrrr", rows, mid={len(rows) - 2: "\\midrule"}), whole_new=True, ledger_rows=rows)


def d3():
    d = pd.read_csv(os.path.join(R, "D", "D3_summary.csv"))
    d2 = pd.read_csv(os.path.join(R, "D", "D2_summary.csv")).set_index("kind")
    sp = pd.read_csv(os.path.join(R, "D", "D2_spread_summary.csv")).set_index("kind")
    hdr = ["Scenario type", "Total labels $L$", "Attack validation flows (median)", "Error resolution (\\%)",
           "Within $\\times2$ (\\%)", "Unsafe (\\%)", "Spread of $\\log_2\\hat n_r$ (median)"]
    body = []
    for k in C.KINDS:
        for i, r in enumerate(d[d.kind == k].sort_values("L").itertuples()):
            body.append([KN[k] if i == 0 else "", f"{int(r.L):,}", f"{r.n_val_a_median:.0f}", f"{100 * r.resolution_median:.2f}",
                         f"{p1(r.within_mean)} ({p1(r.within_p10)}--{p1(r.within_p90)})",
                         f"{p1(r.unsafe_mean)} ({p1(r.unsafe_p10)}--{p1(r.unsafe_p90)})", f"{r.spread_median:.2f}"])
        q = d2.loc[k]
        body.append(["", "full validation set", "", "", f"{p1(q.within_mean)} ({p1(q.within_p10)}--{p1(q.within_p90)})",
                     f"{p1(q.unsafe_mean)} ({p1(q.unsafe_p10)}--{p1(q.unsafe_p90)})", f"{sp.loc[k, 'median_log2_range']:.2f}"])
    rows = [hdr] + body
    write("r1_fixedbudget.tex", tabular("lrrrrrr", rows, mid={4: "\\midrule", 8: "\\midrule", 12: "\\midrule"}),
          whole_new=True, ledger_rows=rows)


def l2():
    s = pd.read_csv(os.path.join(R, "L2", "L2_summary.csv"))
    hdr = ["Scenario type", "Evaluation part", "Source flows $n_s$", "Forecasts", "Reached 1\\% by $m=128$",
           "Median $m^*$ (Kaplan--Meier)", "Unsafe forecasts", "Made safe at $m=4$ / 16 / 64 / 128",
           "Made safe by $2B$ source flows, $m=0$", "Median BE at $m=0$ / 128 (\\%)"]
    body = []
    for r in s.itertuples():
        km = "--" if not np.isfinite(r.km_median_m) else ("0" if r.km_median_m < 1 else f"{r.km_median_m:.0f}")
        body.append([KN[r.kind], "$<$200 attack flows" if r.small_eval else "$\\ge$200 attack flows",
                     "$B$" if r.ns == "B" else "$\\min(1{,}024, n_{\\max})$", str(int(r.forecasts)), str(int(r.reached_by_128)),
                     km, str(int(r.unsafe_forecasts)),
                     " / ".join("--" if not np.isfinite(getattr(r, f"unsafe_made_safe_m{m}")) else str(int(getattr(r, f"unsafe_made_safe_m{m}"))) for m in (4, 16, 64, 128)),
                     "--" if not np.isfinite(r.unsafe_reach_2B) else str(int(r.unsafe_reach_2B)),
                     f"{p1(r.median_be_m0, 2)} / {p1(r.median_be_m128, 2)}"])
    rows = [hdr] + body
    write("r1_target_labels.tex", tabular("llrrrrrrrr", rows), whole_new=True, ledger_rows=rows)


def noport():
    s = pd.read_csv(os.path.join(R, "N", "N_summary.csv"))
    hdr = ["Scenario type", "Forecasts", "Within $\\times2$, without port", "Within $\\times2$, primary",
           "Unsafe, without port", "Unsafe, primary", "Met at smallest size, without port / primary"]
    body = [[KN[r.kind], str(r.forecasts), r.within_rerun, r.within_primary, r.unsafe_rerun, r.unsafe_primary,
             f"{r.boundary_rerun} / {r.boundary_primary}"] for r in s.itertuples()]
    rows = [hdr] + body
    write("r1_noport.tex", tabular("lrrrrrr", rows), whole_new=True, ledger_rows=rows)


ALL = ["l2", "noport", "common", "d3", "s9", "s10", "s13", "s16", "bounds", "verif", "comparators", "plateau", "pilot", "benchmarks",
       "unsw_composition", "s15", "by_source", "s11", "s12", "prevshift", "folds", "crossfit", "neardup", "oppoint",
       "recal"]

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        globals()[name]()
    C.ledger_many(LED, "revision/si_work/*.tex (from 13_Results/revision)", SCRIPT)
