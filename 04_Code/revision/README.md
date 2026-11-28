# Revision analyses (release v1.1.1)

Analyses added for the first revision of the manuscript. They read the v1.0.2 result files and the per-flow outputs of
one instrumented rerun; nothing in `04_Code/lcurve`, `04_Code/shiftfc` or the v1.0.2 result folders is modified.
Outputs go to `13_Results/revision/<package>/`; every reported number is recorded with its source file and script in
`revision/numbers_ledger.csv`.

Environment: Python 3.11.5, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.8.0, pandas 3.0.3 (as `04_Code/requirements.txt`).
Seeds: the rerun uses the v1.0.2 seeds; new random draws use `numpy.random.default_rng([2026, tag, crc32(scenario), repeat])`.
Bootstrap intervals: 2,000 resamples of dataset-family clusters unless stated.

## Order of execution

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `perflow_rerun.py` (`launch_perflow_workers.ps1`) | Reruns the 99 primary scenarios x 10 repeats and stores per-flow probabilities; balanced errors equal v1.0.2 exactly (`verify_perflow.py`) | `06_Experiments/revision/perflow/` (about 1 GB; not in the repository) |
| 2 | `tier2_worker.py` (`launch_tier2_workers.ps1`) | From the per-flow outputs: label-blind scoring samples and fixed attack shares, cross-fit halves, fixed label budgets, near-duplicate subsets, operating points, threshold recalibration, common sub-type weights | `13_Results/revision/tier2/` |
| 3 | `tier3_l2_worker.py` | Retraining with labelled target flows (package L2) | `13_Results/revision/tier3_L2/` |
| 4 | `tier3_noport_worker.py` | CICIDS2017 scenarios without Destination Port (package N) | `13_Results/revision/tier3_N/` |
| 5 | `cache_cicids_ts.py`, `tier3_timesplit_worker.py` | CICIDS2017 temporal scenarios split by timestamp (needs GeneratedLabelledFlows) | `13_Results/revision/tier3_T/` |
| 6 | `p0_reproduce.py` | Reproduces the numbers of the submitted manuscript | `p0/` |
| 7 | `pkgA_budget.py`, `pkgA_F1.py`, `pkgA_extra.py` | Budget rule, boundary outcome, sensitivity, Turnbull, F1 differences, derived counts | `A/` |
| 8 | `pkgB_bounds.py` | Bounds over finite forecasts, verifiability, comparators | `B/` |
| 9 | `pkgC_plateau.py` | Slopes over the largest sizes | `C/` |
| 10 | `pkgD_pilot.py` | Pilot label counts, single pilots | `D/` |
| 11 | `pkgG_thresholds.py` | Per-fold transfer, nested bootstrap, risk-controlling cutoffs | `G/` |
| 12 | `pkgH_weighting.py` | Per benchmark, equal weights, leave-one-benchmark-out, excess risk, units | `H/` |
| 13 | `pkgI2_unsw.py`, `pkgI1_cicids.py`, `pkgI_composition.py`, `pkgI3_unsw.py` | Time order, UNSW-NB15 sub-types (needs NUSW-NB15_GT.csv), summary by source, common composition | `I/` |
| 14 | `tier2_analysis.py [E F J K L1 D3 I3]` | Cross-fit, label-blind scores and prevalence, near-duplicates, operating point, recalibration, fixed budgets, CICIDS common composition | `E/ F/ G/labelblind/ J/ K/ L1/ D/ I/` |
| 15 | `pkgJK_extra.py`, `pkgS_allfeat.py`, `pkgLN_analysis.py [L2 N T]`, `pkgM_conflict.py` | Integrity in all repeats, operating-point errors, artefact features kept, target labels, port, timestamp split, Equation 1 | `J/ K/ S/ L2/ N/ T/ M/` |
| 16 | `tables_r1.py`, `figures_r1.py` | Supplementary tables and the revised figures | SI working copy, `11_Figures/revision/` |

`common.py` holds paths, the ledger and the cluster bootstrap; `outcomes.py` the protocol and budget-rule classification.
External data needed only for steps 5 and 13: the CICIDS2017 GeneratedLabelledFlows files and `NUSW-NB15_GT.csv`
from the public releases (paths in `lcurve/config.py`).
