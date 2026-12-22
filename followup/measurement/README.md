# Optimizing Detector Simulation for Unfolding Collider Data

[Letter](paper/main_prl.pdf) · [Supplemental Material](paper/supplement.pdf) · [Input identifiers](records/inputs.json) · [Signed-score derivation](score.md) · [Checksums](SHA256SUMS)

This directory matches the two manuscripts. The baseline is [efc4213](https://github.com/zhiruzheng/luoshen-prl/tree/efc421344bfca2a5bbc3ebda112c68009706f178/followup/confirmation). The original [32-block results](../confirmation/records/w/rows.csv) are unchanged. The following comparisons reuse those blocks, the same background reference and the existing Geant4 simulations. They do not add independent trials.

## Public check

Run from the repository root or the root of the extracted review archive. The public path works without private files. Tested with Python 3.9.13, NumPy 2.0.2, SciPy 1.13.1, pandas 2.3.3 and Matplotlib 3.9.4. Keep assertions enabled. Use a clean checkout that preserves file bytes.

~~~sh
python -B followup/measurement/verify.py
~~~

The check reads the original draws, tests all 24 migration traces, SDs and RMSEs, counts failure modes, reconstructs the signed bounds, checks the fit controls and recalculates the allocation choices and scans. It writes to a temporary directory. Individual commands from this directory are

~~~sh
cd followup/measurement
python -B analysis/w_report.py --out replay/results
python -B analysis/allocation.py --out replay/allocation
python -B analysis/check_studies.py
python -B analysis/scan_tables.py delphes replay/tables
python -B analysis/scan_tables.py pu replay/tables
python -B analysis/figures.py replay/figures
~~~

The source files and all nine figures are under [paper](paper). To build each article with REVTeX and the included bibliography, in that directory run pdfLaTeX, BibTeX, then pdfLaTeX twice on the basename main_prl or supplement. Use a scratch copy to preserve the deposited digests.

## 1. WZ test and simulation accounting

[All intervals and sample digests](records/w/intervals.csv) · [Shard ledger](../confirmation/records/w/shards.csv) · [Failed rows](records/w/failures.csv) · [Call counts by block](records/w/accounting.csv) · [Summary](records/results/summary.csv) · [Changes](records/results/contrasts.csv) · [Decisions](records/results/decisions.csv)

The 210 GeV comparison uses the 66–116 GeV Z window and the fixed S7 discriminant. Blocks 100–131 each contain 12,000 observations per target. The injected training and evaluation strata contain 2,550/450 and 7,650/1,350 background/signal observations. The null uses background only. Error allocations are 0.04 to the unfolded mean and 0.01 to the common, independent 63,998-event background reference. B = 0.376 describes the null. We compare upward and downward exclusions separately. All observed exclusions here are upward.

| Selection and ordering | Single | Paired | Split FLCI |
|---|---:|---:|---:|
| Primary, both views pass | 17 | 31 | 16 |
| First view alone for single-simulation methods, original permutation procedure | 16 | 31 | 15 |
| Fixed candidate order, both pass | 16 | 28 | 18 |
| Fixed candidate order, first only for single-simulation methods | 16 | 28 | 18 |

Each count is out of 32 injected targets. All background counts are zero. Paired always requires both views and is reused within each pair of rows. Requiring only the first view adds nine candidates. Permuting after filtering changes the training assignments when the pool length changes. Permuting all 36,000 candidate indices first (seed 55000 + 211 times block number) and masking the calibration prefix and ineligible events afterwards isolates the effect at fixed priority. Only nine evaluation memberships change across blocks. All checks keep observation, reference and calibration identities fixed.

* The nominal production generated 1,152,000 hard events, with 2,304,000 detector calls including unused and failed rows. Of 26 failed events, 13 fail both views, four the first alone and nine the second alone. All pass the truth selection. The full 640-shard ledger including pseudo-data has 3,079,680 detector calls, excluding the external reference and any unrecorded retries.
* The first 2,000 accepted events of each block calibrate the scale from the first view. This disjoint sample is additional to 32,000 selected analysis calls per design (8,000 training and 24,000 evaluation). Screening the calibration prefixes requires 64,001 first views or 128,002 calls for both views, already part of production.
* With fixed candidate priorities, stopping when the selected quota fills would require 1,024,013 first-only calls or 1,024,018 paired calls across 32 blocks after calibration. Screening two views to retain only the first would require 2,048,044. These are implied costs under that ordering. The check uses existing events at matched selected counts. The separate mean-mass result in Fig. 1(a) counts attempts.

In [summary.csv](records/results/summary.csv), midpoint_sd is the sample SD of midpoints, error_sd is the sample SD of midpoint minus that block's truth, and loo_rmse uses the average truth in the other 31 blocks. [Equal-rank comparisons](records/results/ranks.csv) sort the two methods separately. They describe variation of the shared upward threshold, whereas [paired contrasts](records/results/comparisons.csv) compare the same blocks. Raw W intervals, signed scores and radius endpoints use probability units. W summary errors, widths, margin shifts and rank gaps use percentage points. Read the string null as a target label.

## 2. Separating fit and endpoint choices

[Side records](records/w/sides.csv) · [Derivation and caps](score.md) · [Fixed-bet radius scan](records/results/frozen_radius.csv) · [Fit trials](records/fit/gram_trials.csv) · [Fit summary](records/results/gram.csv)

The primary grids have 18 log-spaced multipliers each. Single uses 0.02–5 and Paired uses 0.015–4.5. The union supplies all 36 values to each interval constructor on the exact same prediction arrays. Parameters are selected on the training samples. The 17 and 31 totals are preserved, with paired block 113 gaining an exclusion and 116 losing one. The signed record includes each threshold, multiplier, analytic support, cap, centers, effective dose, smallest factor and log corrections for both signs.

The fit study uses the paired rule throughout, 2,600 pairs for fitting, 1,400 for validation and 12,000 for evaluation. For each block and target let C and W be the ridge parameters selected by cross and within fits. The labels k2, within_fixed, cross_alt and within mean cross at C, within at C, cross at W and within at W. Only the Gram construction and the specified ridge change. The right-hand side, two feature views, positive-semidefinite projection, validation criterion and interval procedure are common. The injected counts are 31, 18, 4 and 6. The within fit uses the paired training design and differs from the dedicated Single baseline.

## 3. Pileup allocation

[Crossed counts](records/allocation/patterns.csv) · [Moments](records/allocation/moments.csv) · [Costs](records/allocation/costs.csv) · [All allocations](records/allocation/grid.csv) · [Decisions](records/allocation/optima.csv) · [Pilot draws](records/allocation/pilot_draws.csv) · [Frequencies](records/allocation/pilot_choices.csv) · [Measured comparisons](records/allocation/measured.csv)

The first 2,000 nominal hard events form the pilot. The remaining 24,497 supply a fixed evaluation population. At each pileup, a row of grouped counts represents a truth bin and all four shower/overlay combinations together. Mass boundaries are 10, 20, 30, 40, 60 and 80 GeV. Category 7 denotes a failed reconstruction. The code estimates the migration vector, mismatch fractions for two full simulations and for two overlays of one shower, then applies Appendix B. For each truth bin it sums the conditional binomial inverse count numerically. The reported T columns are scaled by 10,000. The minimum on the evaluation sample is only a diagnostic.

The time budget after the pilot is 12,000 times the cost of generation, two showers and two overlays. We test all 50 positive integer pairs with j times b at most 16. Local timing changes hold the shower and generation times fixed and recompute this budget at each overlay price. The [timing ledger](../../verification/evidence/07/cost_both_versions.csv) uses the preselected basis including generation and an existing pileup library. A fresh pilot adds 8.065 core-hours at pileup 200. For each pileup, 2,000 multinomial draws of complete pilot events preserve all four outcomes (NumPy seed sequence [812772, pileup]). The evaluation population stays fixed. These draws measure selection stability conditional on the pools and prices.

At pileup 200, 5 and 6 overlays differ by 0.037 percentage points of projected migration-variance reduction. The [original aggregate draws](../../revision/ibu/aggregate_draws.npz) support the actual two-overlay comparison. The resampled binned-mean RMSE falls from 0.5682 to 0.5578 GeV. No additional overlays were simulated. The retained reconstructed records do not contain reusable shower snapshots. The projection supplies no final RMSE for b greater than two.

## Cross-generator predictions

[Residual moments by setting](../../verification/evidence/08/interaction_cells.csv) · [Interval retention](../../verification/evidence/07/pilot_retention.csv)

For Table S1, use the 30 positive-pileup settings for each generator. The mean absolute difference between the held-out reduction and the pilot prediction falls from 9.62 to 2.36 percentage points for PYTHIA and from 8.50 to 1.49 for HERWIG when the shower–pileup interaction is included. The absolute error falls in 28 and 29 settings, respectively. The width-retention comparison in Sec. S6.1 uses the square roots of residual moments and measured interval widths.

## Other studies and restricted replay

[Scan records](records/studies) include the main fractions, exploratory intermediate fractions, 144 discriminants, radius choices and permutations, depth scan, [matched single and paired fits](records/studies/controls/matched_trials.csv), high-pileup injections, plot inputs and [production identifiers](records/studies/inputs). The exploratory scans reuse events. The high-pileup injection comparison uses different background and signal generation thresholds as stated in S8.5. The primary 32-block W test uses a common threshold. The [baseline archive](../confirmation/README.md) documents the mass and tracking studies.

The public check starts from the supplied derived records. To replay the event-level comparisons, use the full tagged repository with threadpoolctl installed and access to the restricted inputs in [inputs.json](records/inputs.json). The following commands assume the working directory is followup/measurement, LS_RAW points to the 640 confirm32 shards, and LS_CACHE points to the directory of Geant4 caches. Use new output directories.

~~~sh
python -B analysis/w_checks.py --shards "$LS_RAW" --out replay/events --workers 3
python -B analysis/gram_control.py replay/fit
python -B analysis/allocation.py --events "$LS_CACHE/g4_py8_nom_32k.npz" --out replay/from_events
~~~

The W comparison adapts the pinned source in memory. It checks the original coefficient and event digests, both signed bounds and the calibration and reference assignments. No detector software is required for the public check. Original event production and event-level fit reproduction require the identified restricted data.
