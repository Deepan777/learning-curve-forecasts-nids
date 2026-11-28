# learning-curve-forecasts-nids v1.1.1

Correction release for the first revision of the manuscript "Learning-curve forecasts underestimate how much labelled
source traffic intrusion detectors need for unseen attack variants", made after an independent audit of the revised
manuscript and Supplementary Information.

## Fixed
- `04_Code/revision/pkgI2_unsw.py`: the UNSW-NB15 ground-truth table (`NUSW-NB15_GT.csv`) spells some attack
  subcategories in singular and plural form within the same category (for example "Port Scanner" and "Port Scanners").
  Such names are now merged, and a sub-type counts as new in the target period only if it forms at least 1% of the
  resolved target attack flows. As a result the UNSW-NB15 Analysis scenario no longer counts as one with new
  sub-types. Temporal scenarios with new sub-types: 14 of 23 verifiable forecasts unsafe (v1.1.0: 17 of 28); without
  new sub-types: 7 of 31 (v1.1.0: 4 of 26); at common composition: 6 of 23 (v1.1.0: 9 of 28).
- `04_Code/revision/pkgLN_analysis.py`: "made safe" counts are left empty where no unsafe forecast had the given number
  of labelled target flows available (shown as "--" in Supplementary Table S34; v1.1.0 showed 0).
- `04_Code/revision/tables_r1.py`: selective risk at 75% coverage added to Supplementary Table S11; cluster counts
  labelled in the summary rows of Table S21; "SQL Injection" spelled consistently; the observed-composition count in
  Table S24 is read from the result file instead of being written in the code.

## Updated results
- `13_Results/revision/I/` (UNSW-NB15 composition, summary by source of shift, common composition), `J/by_source.csv`,
  `S/by_source.csv`, `L2/L2_summary.csv`, Figure 3 in `11_Figures/revision/`, and `revision/numbers_ledger.csv`.

## Unchanged
- `04_Code/lcurve`, `04_Code/shiftfc`, all v1.0.2 result files and all other v1.1.0 results.
