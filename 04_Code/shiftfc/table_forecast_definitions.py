"""Supplementary Table S16 from 06_Experiments/audit/forecast_definitions.csv (post hoc checks of the forecast definitions)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from lcurve import config  # noqa: E402

KINDS = [("id", "In-distribution"), ("temporal", "Temporal"), ("benign", "Benign change"), ("lovo", "Held-out variant")]
SCORES = [("ks_share", "KS share"), ("conf_drop", "Confidence drop"), ("disagree_delta", "Disagreement change"),
          ("c2st_auc", "C2ST"), ("c2st_adj", "C2ST, label-shift adjusted"), ("pilot_width", "Pilot width")]


def main():
    d = pd.read_csv(os.path.join(config.PROJECT_ROOT, "06_Experiments", "audit", "forecast_definitions.csv"))

    def get(group, kind, metric):
        return d[(d.group == group) & (d.kind == kind) & (d.metric == metric)].iloc[0]

    P, X = "primary", "excluding_below_smallest_size"
    out = [r"\begin{tabular}{lrrrr}", r"\toprule",
           r"\multicolumn{5}{l}{\textit{Forecast outcomes}} \\",
           r"Scenario type & Within $\times2$, primary (\%) & Excluded (\%) & Unsafe, primary (\%) & Excluded (\%) \\", r"\midrule"]
    for k, lab in KINDS:
        a, b, c, e = get(P, k, "within2_measurable"), get(X, k, "within2_measurable"), get(P, k, "unsafe_verifiable"), get(X, k, "unsafe_verifiable")
        out.append(f"{lab} & {a.value * 100:.1f} ({a.n:.0f}) & {b.value * 100:.1f} ({b.n:.0f}) & {c.value * 100:.1f} ({c.n:.0f}) & {e.value * 100:.1f} ({e.n:.0f}) \\\\")
    out += [r"\midrule", r"\multicolumn{5}{l}{\textit{Label-free scores (leave-one-dataset-out: coverage; unsafe among accepted)}} \\",
            r"Score & AUROC, primary / excluded & Primary coverage (\%) & Unsafe (\%) & Excluded coverage; unsafe (\%) \\", r"\midrule"]
    for s, lab in SCORES:
        a, b = get(P, "all", f"auroc_{s}"), get(X, "all", f"auroc_{s}")
        c, u, c2, u2 = get(P, "all", f"lodo_coverage_{s}"), get(P, "all", f"lodo_unsafe_{s}"), get(X, "all", f"lodo_coverage_{s}"), get(X, "all", f"lodo_unsafe_{s}")
        out.append(f"{lab} & {a.value:.2f} / {b.value:.2f} & {c.value * 100:.1f} ({u.n:.0f}) & {u.value * 100:.1f} & {c2.value * 100:.1f} ({u2.n:.0f}); {u2.value * 100:.1f} \\\\")
    out += [r"\midrule", r"\multicolumn{5}{l}{\textit{Extrapolation component $\log_2(\hat n/n^{*}_{\mathrm{src}})$, where both are finite}} \\",
            r"Scenario type & Median & Interquartile range & Within $\times2$ (\%) & Forecasts \\", r"\midrule"]
    for k, lab in KINDS:
        m, q1, q3, w = (get("extrap", k, x) for x in ("median_log2_fc_over_src", "q25", "q75", "share_within_factor_2"))
        out.append(f"{lab} & {m.value:.2f} & {q1.value:.2f} to {q3.value:.2f} & {w.value * 100:.1f} & {m.n:.0f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    folder = os.path.join(config.PROJECT_ROOT, "15_Supplementary")
    os.makedirs(folder, exist_ok=True)
    open(os.path.join(folder, "supp_forecast_definitions.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
