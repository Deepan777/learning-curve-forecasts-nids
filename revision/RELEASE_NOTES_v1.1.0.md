# learning-curve-forecasts-nids v1.1.0 (draft release notes; not published)

Code and results for the first revision of the manuscript "Learning-curve forecasts underestimate how much labelled
source traffic intrusion detectors need for unseen attack variants".

## Added
- `04_Code/revision/`: analyses of the revision (see its README): operational budget rule for unsafe forecasts and
  boundary outcome; bounds under censoring; slopes at the largest sizes; pilot label counts, single pilots and fixed
  label budgets; cross-fitted source requirement; label-blind disjoint scoring, prevalence and shift together, shift
  estimation diagnostics; per-fold threshold transfer with nested bootstrap and risk-controlling cutoffs; benchmark-level,
  equal-weight and leave-one-benchmark-out results; CICIDS2017 timestamp check and rerun; UNSW-NB15 sub-types and common
  composition; near-duplicates in all repeats; operating point; threshold recalibration and training with labelled
  target flows; Equation 1 on raw records; CICIDS2017 without the destination port.
- `13_Results/revision/`: result tables of these analyses and the raw curve records of the three retraining runs.
- `revision/numbers_ledger.csv`: source file and script of every number in the revised manuscript, SI and response.
- `11_Figures/revision/`: revised Figures 3, 5 and 6 and Supplementary Fig. S5.

## Unchanged
- `04_Code/lcurve`, `04_Code/shiftfc` and all v1.0.2 result files.

## Not included
- Per-flow probabilities of the instrumented rerun (about 1 GB) and intermediate per-repeat files (rebuilt by
  `perflow_rerun.py` and `tier2_worker.py`); the CICIDS2017 timestamp cache (rebuilt from the public GeneratedLabelledFlows
  files by `cache_cicids_ts.py`).
