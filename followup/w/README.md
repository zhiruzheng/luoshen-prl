# W sensitivity at common generation thresholds

[Letter](../../revision/paper/main_prl.pdf) · [Supplement](../../revision/paper/supplement.pdf) · [Issue #1](https://github.com/zhiruzheng/luoshen-prl/issues/1) · [Frozen local design](design.md)

This follow-up adds single and split FLCI to the paired W results from [f8c73a8](https://github.com/zhiruzheng/luoshen-prl/tree/f8c73a83cd9c3023f3406ca1fb04f296c157588c/verification). The earlier records remain unchanged. Table S7 means the Soft Drop score and Table S10 the ungroomed score. Section S7 of the revised supplement concerns IBU. Section S8 and Table S25 contain this follow-up.

The principal comparison uses new background and injection targets. The replay on the earlier pseudo-data is reported separately. Each cell gives **mean target width / mean signed lower margin / exclusions out of 20**. Widths and margins here use percentage points. Every exclusion was upward. The null rate is 0/20 in each comparison. Its two-sided 95% exact binomial interval reaches 16.8%.

### New targets

| Cut and score | Single | Paired | Split FLCI |
|---|---:|---:|---:|
| 180 GeV S7 injection | 7.489 / -0.541 / 0 | 7.531 / -0.295 / 1 | 7.280 / -0.560 / 0 |
| 180 GeV S7 background | 7.239 / -3.766 / 0 | 7.515 / -4.032 / 0 | 7.147 / -3.852 / 0 |
| 180 GeV S10 injection | 8.825 / -1.441 / 0 | 7.878 / -0.626 / 0 | 8.308 / -1.205 / 0 |
| 180 GeV S10 background | 8.617 / -4.543 / 0 | 7.660 / -4.097 / 0 | 8.227 / -4.373 / 0 |
| 210 GeV S7 injection | 7.853 / -0.168 / 7 | 7.680 / +0.298 / 14 | 7.594 / -0.151 / 7 |
| 210 GeV S7 background | 7.591 / -4.011 / 0 | 7.653 / -4.172 / 0 | 7.492 / -4.079 / 0 |
| 210 GeV S10 injection | 9.620 / -1.240 / 0 | 8.650 / -0.355 / 3 | 9.059 / -0.978 / 0 |
| 210 GeV S10 background | 9.411 / -4.986 / 0 | 8.431 / -4.523 / 0 | 9.002 / -4.804 / 0 |

In the 210 GeV S7 study the descriptive 95% exact binomial intervals are 15.4–59.2% for single, 45.7–88.1% for paired and 15.4–59.2% for split FLCI. Against each comparator, seven trials exclude only with pairing and none only with the comparator. The two-sided exact McNemar p-value is 0.015625 in each case (0.125 after Holm adjustment across eight contrasts). Relative to split FLCI, pairing lifts the midpoint by 0.491 percentage points and adds 0.086 points of width. The lower margin therefore rises by 0.448 points. These secondary comparisons reuse the reference and the same 20 blocks. The data support different conclusions for different observables and cuts.

### Matched replay

| Cut and score | Single | Paired | Split FLCI |
|---|---:|---:|---:|
| 180 GeV S7 injection | 7.490 / -0.541 / 0 | 7.573 / -0.302 / 4 | 7.279 / -0.559 / 0 |
| 180 GeV S7 background | 7.267 / -3.793 / 0 | 7.516 / -4.053 / 0 | 7.156 / -3.878 / 0 |
| 180 GeV S10 injection | 8.824 / -1.490 / 0 | 7.877 / -0.682 / 0 | 8.308 / -1.254 / 0 |
| 180 GeV S10 background | 8.617 / -4.545 / 0 | 7.660 / -4.089 / 0 | 8.227 / -4.374 / 0 |
| 210 GeV S7 injection | 7.853 / -0.150 / 6 | 7.678 / +0.321 / 19 | 7.590 / -0.132 / 6 |
| 210 GeV S7 background | 7.587 / -4.012 / 0 | 7.675 / -4.191 / 0 | 7.489 / -4.081 / 0 |
| 210 GeV S10 injection | 9.619 / -1.259 / 0 | 8.649 / -0.391 / 1 | 9.058 / -0.998 / 0 |
| 210 GeV S10 background | 9.413 / -4.966 / 0 | 8.433 / -4.511 / 0 | 9.003 / -4.783 / 0 |

The 210 GeV S7 paired interval is 0.088 percentage points wider than split FLCI on average. Its midpoint rises by 0.497 points, more than offsetting that difference. The net increase in lower margin is 0.453 points. At 180 GeV the average paired S7 margin remains negative. S10 illustrates why an improvement in width alone need not change a decision.

![W lower margins by design](margins.png)

Each point represents a 15% injection. The threshold applies to both the background and the ZW process. The green region starts at zero lower margin. An interval excludes the reference upward if its lower endpoint exceeds the reference upper endpoint. The script also counts downward exclusions.

## Public verification

From the repository root, with Python 3.9 or later and NumPy, run

```bash
python -B followup/w/verify.py
```

This reads the records, regenerates the tables in a temporary directory, checks the matched K=2 endpoints and reference bounds, reconstructs the new target IDs, recomputes the paired retention statistics and runs six regression tests. No event caches are needed. For the plot also install Matplotlib and run

```bash
python -B followup/w/plot.py margins.png
```

| Study | Trial records | Summaries | Other checks |
|---|---|---|---|
| Replay on the original common-cut pseudo-data | [Endpoints](results/matched_rows.csv), [score terms](results/matched_sides.csv) | [Widths, margins, counts](results/matched_summary.csv) | [Paired changes](results/matched_contrasts.csv) |
| Fresh targets after fixing both scores | [Endpoints](results/power_rows.csv), [score terms](results/power_sides.csv) | [Widths, margins, counts](results/power_summary.csv) | [Paired changes](results/power_contrasts.csv) |
| Additional 180 GeV seeds submitted in the issue | [Endpoints](results/extra.csv) | [Summary](results/extra_summary.csv) | [Unmodified driver checks](results/driver_checks.csv) |
| Input alignment | [Shards and accepted indices](results/shards.csv) | [Reference bounds](results/references.csv) | [Historical S10 widths](results/s10_pre_quota_checks.csv), [input identifiers](results/inputs.json) |
| Trial 0 and four other S4 trials | [Joint boxes, both spectra and point fits](results/s4_boxes_and_fits.csv) | [Original per-bin records](../../verification/evidence/04/complete_per_bin.csv) | [Original fits](../../verification/evidence/04/complete_fit_bins.csv) |
| Unchanged tracking model | [100 partitions and 500 refits](results/baseline_resamples.csv) | [Stability](results/baseline_summary.csv) | [Original occupancy study](../../verification/evidence/06/native/tracking_scope.json) |

## How to read the W files

All W endpoints and margins in the CSV files use probabilities. Multiply by 100 to compare with percentage points in Table S25 and in the prior quota ledger. Let [L,U] and [a,b] denote the target and reference intervals. The fields are

- width = U minus L. joint_width adds b minus a, giving the width for the difference.
- margin = L minus b. upper_gap = U minus a. Exclusions use strict separation on either side and are also reported separately as up and down.
- plain_lo and plain_hi on the betting rows precede the fixed-quota adjustment. The side files give the signed mean terms, penalties, constants and bending terms before clipping. Split FLCI uses the center and half width. S10 and S7 use their original paired fits. S7 uses the nonnegative density constraint and the tensor features. S10 uses a centered residual bound and the additive spline.
- Each comparison uses 32,000 selected detector reads per arm after a common disjoint 2,000-event scale sample. As in the published pools, a nominal hard event must have both readouts to enter the common pool. K=2 uses both views of the first 16,000 hard events. K=1 and split FLCI fit and evaluate on the first views of 32,000 hard events. Training consumes one quarter of each arm. The budget counts reads used by the analysis after selection. The attempted-call mass study counts production attempts instead.
- The S7 single fit has the same feature basis as the paired fit, 65% of training rows for the solve, the same eight ridge candidates and a single-view variance on the other 35%. Its evaluation penalty uses 24,000 simulation rows. The paired penalty uses 12,000. FLCI uses the same single predictor. The initial S10 fitting target stays at the historical 0.05. Final target intervals spend 0.04 and the shared reference spends 0.005 in each tail.
- For the observed evaluation fold, the two nominal strata have weights 0.85/n0 and 0.15/n1. We use the same design weights for all methods. Split FLCI estimates the data variance of the weighted mean as the sum of the squared fractions times within-stratum sample variances divided by stratum counts. Its simulation term uses the single residual variance divided by 24,000. Its bias allowance is 0.376 times the residual sample SD. This comparator uses a normal approximation.
- In the contrast files the difference is K=2 minus the named baseline. McNemar two-sided exact sign probabilities use discordant pairs. Holm adjustment covers the eight injected score, cut and comparator contrasts within each study. This is a secondary analysis. binom_lo and binom_hi are descriptive two-sided 95% Clopper–Pearson limits under an independent-block binomial model. No rates are pooled across scores, cuts, baselines or studies.

## Which samples overlap?

The replay uses the original 20 simulation blocks per cut, including the original background pools and permutations. Its background-only and mixture trials share events. The new experiment uses separate PYTHIA and Delphes seeds for fresh null, background and ZW events. There are 20 new null and 20 new injected targets per cut. A target contains 12,000 accepted draws split 3,000/9,000. Injections have 450 and 1,350 W events in the two folds. Null targets have a second independently drawn QCD stratum with the same quotas. The two scores and all arms share a given target. Across the 80 targets there are 960,000 distinct generator-seed / row-index keys. The production ledger includes surplus and failed events. Seeds are disjoint from the original independent jobs. The same nominal MC block supports both hypotheses and both studies. We reuse the original pooled reference within each cut, separate from simulation and pseudo-data. The comparison measures conditional sensitivity to these specific replacements and reference choices. Rejecting the specified QCD reference does not imply coverage for a signal outside the discrepancy class.

## Additional seeds, historical protocol

We used the four submitted generator and detector pairs, shard order and mixture seeds. Each shard has 1,500 ZW events at 180 GeV and the 66–116 GeV Z window. The fixed reference is the archived nominal PYTHIA value. This check uses the original alpha 0.05 and overlapping splits. The first pair of rows changes only ZW. The second pair repeats the check on the separate regenerated nominal and background pools while retaining the fixed archived reference.

| Inputs | S7 count | S7 mean margin | S10 count | S10 mean margin |
|---|---:|---:|---:|---:|
| Commenter's report | 2/20 | −0.002024 | 3/20 | −0.002749 |
| Archived pools | 2/20 | −0.002634 | 1/20 | −0.003664 |
| Regenerated pools | 2/20 | −0.002144 | 6/20 | −0.001076 |

The S7 count agrees. The margins and S10 count remain unresolved. The same generator seeds alone do not establish equality of the remaining pools, event order or scores. The record includes the fixed reference means, input hashes and the first and last trial checks with the unmodified analysis functions.

## The spectrum and the tracker

S4 trial 0, 72–84 GeV, has central values of 7.20% for paired MM, 6.84% for OmniFold and 7.37% for IBU. The paired box covers 0–17.15%, including R1 at 4.38% and R4 at 7.57%. All 50 archived limits include both spectra. The 0.748 Pearson-radius lower limit concerns the original generator settings. The common-cut study uses B = 0.376 for specified-reference tests.

The 84.5% headline applies to the simulated tracker with simulation-assisted tracking and idealized charged pileup removal. The occupancy pilot has five hard events. The event tables do not retain the individual silicon crossings needed to apply trajectory losses. The planned full occupancy study would require 46,000 additional hard-shower calls, about 87 CPU hours before overlays. We use the scope restriction offered in the issue. There is no new occupancy-loss width estimate.

For the original tracker, single, full and overlay widths are 14.652, 12.063 and 12.465 GeV. The retention estimate is a ratio of mean gains, 84.46%. Its conditional Monte Carlo error across random partitions is 0.80 percentage points. A separate paired resampling of whole hard rows within fixed train/evaluation roles, with all three fits repeated, gives 84.97% across 500 refits. The individual ratios have a central 95% range of 60.7–109.9%. Ratios above 100% occur when overlay is narrower than full. These are refit variations conditional on a common event pool, not an uncertainty band for changes to the tracker.

## Production and event-level replay

These commands require the runtimes and caches in the [earlier environment instructions](../../verification/REPRODUCTION.md). The nominal cache, original detector inputs and shower tables are not redistributed. The public endpoint checks above run independently of them. Use the same C++ producer, reader, skimmer and card as the common-cut study. BASE is the installation directory from the earlier build. Use a clean output directory. The Linux launcher needs TMPDIR=/dev/shm and Python with NumPy. The code checks metadata and the hash before reusing a completed shard.

```bash
export LD_LIBRARY_PATH="$BASE/lib:$LD_LIBRARY_PATH"
export PYTHIA8DATA="$BASE/p8310/share/Pythia8/xmldoc"
export LS_FRESH_LINUX="$PWD/followup/w/private"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Build verification/compute/bin/skim as in verification/manuscript/audit/skim_build.sh.
test -x verification/compute/bin/skim
python followup/w/produce.py extra.jobs 4
python followup/w/produce.py power.jobs 8
```

For the fits use NumPy, SciPy, scikit-learn and threadpoolctl. NOM points to the prior independent nominal shard directory. OLD contains the retained server/prod_data, pool and merged_npz subdirectories. V10 is a separate checkout of commit 2986fbbb78c735148bfc59227d2a661c81c1f42c with the original analysis modules. Install pandas for that replay. The files under results are kept separate.

```bash
cd followup/w
python w_compare.py references --nominal "$NOM" --out replay
python w_compare.py matched --nominal "$NOM" --out replay
python w_compare.py power --nominal "$NOM" --new "$LS_FRESH_LINUX" --out replay
python w_compare.py extra --old "$OLD" --new "$LS_FRESH_LINUX" --out replay
python controls.py --nominal "$NOM" --old "$OLD" --new "$LS_FRESH_LINUX" --out replay
python lineage.py --private "$LS_FRESH_LINUX" --results replay
python retention.py "$V10" "$OLD/merged_npz" ../../verification/evidence/07/S19_history_intervals.csv.gz replay/bootstrap
```

The [power design](design.md) and both shard lists were saved in local history before the new target outcomes were computed. This is a follow-up to inspected earlier results, not external preregistration. The first production session ended after 28 completed power shards. The same manifest was resumed with checksum validation. The public launcher locates the same generator driver in the verification tree.
