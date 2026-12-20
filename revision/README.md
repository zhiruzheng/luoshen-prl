# Simulation allocation and Bayesian unfolding

[Letter](paper/main_prl.pdf) · [Supplement](paper/supplement.pdf) · [IBU comparisons](ibu/comparisons.csv) · [Resource comparison](expected/s19_comparison.csv)

This directory contains the revised Letter, supplement and the numerical material for the revised panels. Build the two documents from the paper directory with pdfLaTeX, BibTeX, then two more pdfLaTeX passes. See audit/allocation.md for the earlier panel calculations. The original public verification branch is fixed at f8c73a83cd9c3023f3406ca1fb04f296c157588c. The new IBU results are in this archive.

## Reproduce from the supplied aggregate draws

Use Python 3.9 or later. The analysis used NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4. For a read-only check run `python revision/verify_revision.py` from the repository root. For individual steps, run these commands from the revision directory.

```
python audit/allocation_results.py .. rebuilt
python audit/ibu_transfer.py ibu
python audit/ibu_panels.py ibu ../verification/evidence/07 rebuilt
```

The second command regenerates the three IBU CSV files in the ibu directory. The third draws Fig. S7 and checks the matched-time counts in 24 settings and four implementations. Use a working copy if preserving the distributed summaries. The included aggregate_draws.npz contains no event records. Its axes are

- response — six settings, four designs, 2,000 draws, seven truth bins and eight response bins, with loss last.
- estimates — six settings, four designs, 2,000 draws, fixed or resampled R1 data, then bin-center or within-bin mean estimate.
- reference — the two R1 truth means.
- pop — seven empirical nominal truth frequencies.

The setting order is PF at 40, 140, 200 then calorimeter at 40, 140, 200. The design order is single, full, overlay and overlay12. Only overlay12 runs at reduced cost. Response variances include failures. Efficiencies are corrected during IBU. Matrix SDs and errors in GeV have different meanings. A positive reduction in comparisons.csv is an improvement. MC errors describe only numerical precision of the bootstrap estimates.

## Event-level replay for authorized users

The stored plan in audit/ibu_design.md precedes the IBU analysis in the local research history. The two event-level Geant4 inputs are restricted and excluded from this repository. To replay with authorized caches, replace CACHE with the directory containing the two files named in the plan. Their SHA-256 values and the timing ledger hash are checked by the program.

```
python audit/ibu_transfer.py fresh --cache CACHE --costs ../verification/evidence/07/cost_full_precision.csv
python audit/ibu_check.py CACHE fresh
python audit/ibu_panels.py fresh ../verification/evidence/07 rebuilt
```

The check uses independent histogram and posterior calculations for the first eight replicates under every design and an analytical check for all 24 matrix variances. The files origin.json, budget.csv and analytic_check.csv record the inputs and checks. The experiment uses previously generated caches. The 2,000 bootstrap replicates are not additional Geant4 runs.

## Scope

The S19 percentages concern interval widths. The empirical IBU bootstrap concerns migration matrices and point estimates in nominal closure. Figure S7 compares two-overlay and single-readout designs at common estimated cost. Table S24 additionally gives full repeats and a 12,000-event overlay control. The cost accounting includes generation and a common pilot and assumes preselected hard events and an existing pileup library.
