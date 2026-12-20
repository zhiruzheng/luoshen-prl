# Numerical records and comparisons for V11.2

The first two tables give the updated comparisons in the Letter. The remaining sections retain the different historical and control protocols. See [the response](REVIEWER_REPLY.md) for the seven questions and [the command ledger](REPRODUCTION.md) for execution and provenance.

## Equal attempted reads, including failures

In each of five settings we compare 32,000 single reads with 16,000 pairs, fitting scales on training events. The R4 pseudo-data labels are independent Bernoulli draws. The reference quantity for each descriptive hit is the clipped sample truth. Results share inputs within a generated block. Brackets denote paired 95% Student intervals across 20 block differences. All widths and differences are in GeV.

| Cut (GeV) | Target | Single | Paired | Reduction | Difference [interval] | Narrower |
|---|---|---:|---:|---:|---:|---:|
| 180 | R1 | 7.563 | 6.496 | 14.10% | 1.066 [0.963, 1.169] | 20/20 |
| 180 | R2 | 7.519 | 6.390 | 15.02% | 1.130 [1.045, 1.215] | 20/20 |
| 180 | R4 | 9.164 | 7.883 | 13.97% | 1.280 [1.122, 1.439] | 20/20 |
| 210 | R1 | 8.134 | 6.966 | 14.37% | 1.169 [1.022, 1.315] | 20/20 |
| 210 | R4 | 9.813 | 8.418 | 14.22% | 1.395 [1.263, 1.527] | 20/20 |

[Attempt-by-attempt eligibility](evidence/08/attempt_eligibility.csv) and [paired comparisons](evidence/08/attempt_trials.csv) retain missing reads. Setting aside each failed read before counting simulation calls would change the experiment. The single-readout arm gives identical output when called without a second view.

## W comparison with known composition and a pooled reference

For Fig. 4(b), the strata receive their design weights of 0.85 and 0.15. The background and simulation cut in GeV is the second column, and ZW180 or ZW210 gives the replacement pool. All signal pools in this comparison use the 66–116 GeV Z window. The merged percentage uses the replacement signal pool. The remaining numerical entries are in percentage points except the final column. The truth shift subtracts the pooled point reference. The contrast width includes both sides of the reference interval. The lower margin is the lower endpoint for the mixture minus the upper endpoint for the reference. Each count uses 20 blocks with the same reference at each threshold.

| Score | Cut | Replacement | Merged | Shift | Target width | Contrast width | Margin | Exclusions |
|---|---|---|---:|---:|---:|---:|---:|---:|
| S7 | 180 | ZW180 | 51.98% | 4.592 | 7.573 | 8.025 | -0.302 | 4/20 |
| S7 | 180 | ZW210 | 64.81% | 5.825 | 7.604 | 8.056 | 0.673 | 20/20 |
| S7 | 210 | ZW180 | 51.98% | 4.485 | 7.680 | 8.149 | -0.618 | 0/20 |
| S7 | 210 | ZW210 | 64.81% | 5.718 | 7.678 | 8.147 | 0.321 | 19/20 |
| S7 | 180 | hardBG | — | 0.021 | 7.436 | 7.889 | -3.974 | 0/20 |
| S7 | 180 | sameBG | — | -0.050 | 7.516 | 7.968 | -4.053 | 0/20 |
| S10 | 180 | ZW180 | 51.77% | 4.812 | 7.877 | 8.346 | -0.682 | 0/20 |
| S10 | 180 | ZW210 | 64.73% | 6.216 | 7.925 | 8.395 | 0.341 | 16/20 |
| S10 | 210 | ZW180 | 51.77% | 4.540 | 8.608 | 9.110 | -1.380 | 0/20 |
| S10 | 210 | ZW210 | 64.73% | 5.945 | 8.649 | 9.151 | -0.391 | 1/20 |
| S10 | 180 | hardBG | — | 0.198 | 7.667 | 8.136 | -3.913 | 0/20 |
| S10 | 180 | sameBG | — | -0.028 | 7.660 | 8.129 | -4.089 | 0/20 |

The [joined results](evidence/08/pooled_controls.csv) and [signed endpoints](evidence/08/quota_trials.csv) use an independent pooled reference. The 19/20 and 1/20 results at common 210 GeV concern S7 and S10 respectively. These compare different scores, predictors and observation designs. There is no assumption that the global radius contains the full injected signal law. [Fixed-reference controls](REVIEWER_REPLY.md) use another design.

## Accepted-read comparison before the attempted-read check

The following five rows condition the nominal study on matched readouts and use a separate calibration sample. The comparisons below share the generated event blocks used above. Changing calibration, eligibility and the sampling of the signal component together prevents a single-cause interpretation.

Twenty separately generated blocks per comparison, within the 66–116 GeV Z window. The nominal, data and reference streams use different seeds. The signal fraction in the mixture pool is 15%. Methods and queries in the same block share events. The A14 extension has its own design record. Readouts per method are 32,000 with 12,000 observed records. Widths are two-sided and in GeV.

| Cut | Sample | Single | Paired | Gain | Mean difference [95% interval] | Wins | Hits S/P | Leave-one-out hits S/P |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 180 | R1 | 7.550 | 6.577 | 12.90% | 0.974 [0.807, 1.140] | 20/20 | 20/20 | 20/20 |
| 180 | R2 | 7.511 | 6.583 | 12.36% | 0.928 [0.776, 1.081] | 20/20 | 20/20 | 20/20 |
| 180 | R4 | 9.277 | 7.691 | 17.10% | 1.586 [1.445, 1.728] | 20/20 | 20/20 | 20/20 |
| 210 | R1 | 8.179 | 7.022 | 14.15% | 1.158 [1.039, 1.277] | 20/20 | 20/20 | 20/20 |
| 210 | R4 | 9.908 | 8.400 | 15.22% | 1.508 [1.337, 1.679] | 20/20 | 20/20 | 20/20 |

A win means strictly smaller paired width. S/P denotes the counts for single and paired methods separately, each out of 20. The intervals in brackets use the sample standard deviation of 20 paired differences and a Student quantile. Hits concern finite-pool targets, then the mean of the other 19 blocks. The second check has dependent targets. Neither is an exact test of population coverage.

As a sensitivity check, remove block 11. This block includes the one shard that required a read retry. Both complete views of its 3,000 events were also reproduced field by field.

| Cut | Sample | Single | Paired | Mean difference | Wins |
|---|---|---:|---:|---:|---:|
| 180 | R1 | 7.551 | 6.581 | 0.970 | 19/19 |
| 180 | R2 | 7.513 | 6.587 | 0.926 | 19/19 |
| 180 | R4 | 9.293 | 7.715 | 1.578 | 19/19 |
| 210 | R1 | 8.182 | 7.041 | 1.141 | 19/19 |
| 210 | R4 | 9.889 | 8.419 | 1.471 | 19/19 |

[Generation inventory](evidence/03/blocks/generation.csv) · [All intervals](evidence/03/blocks/mass_intervals.csv) · [All deletions](evidence/03/blocks/mass_drop_one.csv) · [Input and replay checks](evidence/03/blocks/retry_checks.csv) · [Truth and reconstruction filters](evidence/06/acceptance.csv)

## Common-window W sensitivity before the quota correction

These controls give the certification records equal weights regardless of their realized signal proportion. For the figure with the 15% fraction restored, use the second table above. The background threshold also applies to the simulation and the reference. ZW180 and ZW210 denote injection from the respective signal pool. The sameBG control uses the rest of the same-cut background, while hardBG substitutes harder background. Merged fractions use both terminal W daughters within ΔR < 0.8. Δ denotes the truth score less the reference and L the lower endpoint less the reference. W denotes full interval width. All three are fractions. The displayed Δ, W and L use the independent per-block plug-in analysis. The SD of L is over generation blocks.

All exclusion counts are out of 20. Block uses the point reference in each block. Fixed uses a common reference, held fixed as specified before generation. Joint reserves 1% for that block’s reference uncertainty, with 4% for the target interval. Pooled joint repeats this with the combined reference sample. The latter trials share the uncertainty of that reference. No joint error control across queries or across the displayed configurations is claimed.

### S7 · Soft Drop mass and τ₂₁

| Background | Substitution | Merged | Δ | W | L | SD of L | Block | Fixed | Joint | Pooled joint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 180 | ZW180 | 52.0% | 0.04592 | 0.07490 | −0.00037 | 0.00442 | 10 | 9 | 0 | 3 |
| 180 | ZW210 | 64.8% | 0.05825 | 0.07521 | +0.00936 | 0.00455 | 19 | 20 | 8 | 19 |
| 180 | sameBG | — | −0.00050 | 0.07414 | −0.03779 | 0.00418 | 0 | 0 | 0 | 0 |
| 180 | hardBG | — | 0.00021 | 0.07354 | −0.03702 | 0.00475 | 0 | 0 | 0 | 0 |
| 210 | ZW180 | 52.0% | 0.04485 | 0.07586 | −0.00339 | 0.00384 | 3 | 3 | 0 | 0 |
| 210 | ZW210 | 64.8% | 0.05718 | 0.07595 | +0.00596 | 0.00282 | 19 | 20 | 1 | 18 |
| 210 | sameBG | — | −0.00093 | 0.07590 | −0.03908 | 0.00296 | 0 | 0 | 0 | 0 |

### S10 · Ungroomed mass and τ₂₁

| Background | Substitution | Merged | Δ | W | L | SD of L | Block | Fixed | Joint | Pooled joint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 180 | ZW180 | 51.8% | 0.04812 | 0.07839 | −0.00409 | 0.00538 | 5 | 1 | 0 | 0 |
| 180 | ZW210 | 64.7% | 0.06216 | 0.07886 | +0.00618 | 0.00555 | 18 | 17 | 2 | 16 |
| 180 | sameBG | — | −0.00028 | 0.07625 | −0.03834 | 0.00473 | 0 | 0 | 0 | 0 |
| 180 | hardBG | — | 0.00198 | 0.07633 | −0.03658 | 0.00473 | 0 | 0 | 0 | 0 |
| 210 | ZW180 | 51.8% | 0.04540 | 0.08568 | −0.01094 | 0.00385 | 0 | 0 | 0 | 0 |
| 210 | ZW210 | 64.7% | 0.05945 | 0.08608 | −0.00101 | 0.00408 | 7 | 6 | 0 | 3 |
| 210 | sameBG | — | −0.00045 | 0.08396 | −0.04238 | 0.00385 | 0 | 0 | 0 | 0 |

[Reference values](evidence/03/blocks/references.csv) · [Block records](evidence/03/blocks/W_trials.csv) · [Paired change across signal thresholds](evidence/03/blocks/W_paired_change.csv) · [Omit block 11](evidence/03/blocks/W_drop_11.csv) · [Overlapping controls](REVIEWER_REPLY.md)

### Additional check of the truth neighborhoods

A bounded function of six truth coordinates gives a variational lower bound on the full-state divergence. The classifier was trained on early blocks. Evaluation uses only blocks 12–19. These are simultaneous lower limits under independent and identically distributed rows within each production role, conditional on trained functions. B is the square root of Pearson divergence. A lower limit below a proposed radius cannot validate that radius. A signal outside a null class does not invalidate testing that null. It restricts a confidence-coverage claim for the signal. These samples use the Z window even for ZW210.

| Cut | Sample | Odds cap | B moment score | B lower limit | KL moment score | KL lower limit |
|---|---|---:|---:|---:|---:|---:|
| 180 | bg | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 180 | bg | 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 180 | ZW180 | 25 | 0.4833 | 0.4483 | 0.0607 | 0.0532 |
| 180 | ZW180 | 100 | 0.6610 | 0.5662 | 0.0734 | 0.0620 |
| 180 | ZW210 | 25 | 0.5717 | 0.5391 | 0.0816 | 0.0735 |
| 180 | ZW210 | 100 | 0.8353 | 0.7507 | 0.1041 | 0.0914 |
| 210 | bg | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 210 | bg | 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 210 | ZW180 | 25 | 0.5154 | 0.4803 | 0.0714 | 0.0632 |
| 210 | ZW180 | 100 | 0.7043 | 0.6251 | 0.0857 | 0.0742 |
| 210 | ZW210 | 25 | 0.5376 | 0.5035 | 0.0734 | 0.0654 |
| 210 | ZW210 | 100 | 0.7785 | 0.6935 | 0.0926 | 0.0803 |
| 180 | hardBG | 25 | 0.0916 | 0.0463 | 0.0043 | 0.0019 |
| 180 | hardBG | 100 | 0.0916 | 0.0000 | 0.0043 | 0.0010 |
| 180 | A14 | 5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 180 | A14 | 10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

[Frozen variational design](manuscript/audit/radius_design.md) · [Bounded moments](evidence/03/radius/moments.csv) · [Block variability](evidence/03/radius/block_estimates.csv)

### Independent check at the historical signal cuts

A separate follow-up uses 18,000 newly generated ZW events at 210 GeV with the default Z range. Background and simulation use 180 GeV with the Z window. The two background roles use the single- and double-readout selections of the same confirmation cohort. The classifier was frozen on the previous windowed data. Its predictions on all prior evaluation blocks were verified by hash. The two caps share a new error allocation of 0.05 over 12 moment bounds.

| Odds cap | B lower limit | KL lower limit | B above 0.465 | KL above 0.0979 |
|---|---:|---:|---:|---:|
| 25 | 0.54416 | 0.07511 | yes | inconclusive |
| 100 | 0.74849 | 0.09222 | yes | inconclusive |

These lower bounds on the selected truth law concern the regenerated process at the stated settings. They do not estimate a particular projected residual discrepancy. [Fixed design](manuscript/audit/radius_default_design.md) · [New production keys](evidence/03/radius/default_check/signal_shards.csv) · [Test sample IDs](evidence/03/radius/default_check/test_ids.csv) · [Moment bounds](evidence/03/radius/default_check/moments.csv)

## Signed residual check

The simulation laws need not agree on all event details for one predictor to have little residual drift. The following sufficient check asks if the mean residual on the simulated signal mixture lies between two attainable residual means in the nominal ball. It uses labelled truth that would be unavailable in a real unfolding measurement.

For a frozen predictor, let R = h − g(Y) and let v(X) take values ±1. For sign s, the density 1 + s B(v − E₀v) is normalized, is nonnegative for B ≤ 1/2 and has square-root Pearson divergence at most B. Its mean signed residual exceeds s E₀R by B cov₀(v,R). We compare a lower bound on this excess to an upper bound on the corresponding signed change under the 15% injection, including the single versus paired selection difference. A positive margin is sufficient for this sign. A negative margin leaves the comparison open.

We use 120,000 new nominal pairs and 18,000 additional signal events, with one error budget of 0.05 over seven one-sided moment bounds per predictor and one exact binomial limit. We keep the original 20 fits per method. One population score is averaged over two readouts at a given nominal event. The single-readout estimator still uses one draw in its original fit. The new events serve only to evaluate the frozen predictors. Passing the check gives no statement about the global radius, a future retrained predictor or a joint 95% guarantee including the original fit.

| Fit | Unit | B | Upper sign | Lower sign | Both | Smallest upper margin | Smallest lower margin |
|---|---|---:|---:|---:|---:|---:|---:|
| mass_k1 | GeV | 0.465 | 20/20 | 20/20 | 20/20 | +0.9982 | +1.1718 |
| mass_k2 | GeV | 0.465 | 20/20 | 20/20 | 20/20 | +0.8137 | +1.3081 |
| S7 | percentage points | 0.376 | 0/20 | 20/20 | 0/20 | −1.3763 | +1.1697 |
| S10 | percentage points | 0.376 | 0/20 | 20/20 | 0/20 | −0.9309 | +2.3557 |

The historical implementation reproduces all 80 sets of endpoints. The released code gives the same 80 coefficient vectors at the same input permutations. Its endpoints differ by over 10⁻⁸ in 59 fits. The largest change is 0.03020 GeV for mean mass and 0.01632 percentage points for S10. S7 endpoints agree.

[Design and estimand](manuscript/audit/bridge_check_design.md) · [Coefficient hashes and endpoints](evidence/03/bridge/fit.csv) · [Evaluation IDs](evidence/03/bridge/validation_shards.csv) · [Statistical inputs](evidence/03/bridge/moments.csv) · [All signed comparisons](evidence/03/bridge/drift.csv)

## Spectra and point fits

S4 changes both the observed permutation and the simulated subset. S14 holds the 12,000 observed records in their original order. S14P uses exactly the S14 records after a shared permutation. Each protocol has five overlapping trials. Width is the mean full width in percentage points across ten bins. Simultaneous hits require the indicated spectrum to be inside all ten intervals. R4 is the target pool. R1 is the pure-QCD reference. A separate paired MM point estimate accompanies the KL box. There is no assumption that it equals a box midpoint.

![One full-scale historical trial](evidence/04/S4_trial0_full.png)

### S4

| Point fit or interval | Inputs | Point W₁ (GeV) | Width (pp) | R4 | R1 | Drawn sample |
|---|---|---:|---:|---:|---:|---:|
| Single MM / KL | 32k x 1 | 0.375 | 22.421 | 5/5 | 5/5 | 5/5 |
| Paired MM / KL | 16k x 2 | 0.372 | 22.410 | 5/5 | 5/5 | 5/5 |
| KL floor | 16k x 2 | — | 20.727 | 5/5 | 5/5 | 5/5 |
| OmniFold | 32k x 1 | 1.779 | 2.535 | 0/5 | 0/5 | 0/5 |
| IBU | 32k x 1 | 0.397 | 1.779 | 5/5 | 0/5 | 5/5 |
| OmniFold, grouped | 16k x 2 | 1.558 | 2.627 | 0/5 | 0/5 | 0/5 |
| IBU, grouped | 16k x 2 | 0.418 | 1.938 | 4/5 | 0/5 | 3/5 |
| OF + generator | 32k x 1 | — | 5.142 | 1/5 | 2/5 | 1/5 |
| OF grouped + generator | 16k x 2 | — | 5.173 | 2/5 | 1/5 | 2/5 |

### S14

| Point fit or interval | Inputs | Point W₁ (GeV) | Width (pp) | R4 | R1 | Drawn sample |
|---|---|---:|---:|---:|---:|---:|
| Single MM / KL | 32k x 1 | 4.180 | 22.522 | 5/5 | 5/5 | 5/5 |
| Paired MM / KL | 16k x 2 | 4.177 | 22.494 | 5/5 | 5/5 | 5/5 |
| KL floor | 16k x 2 | — | 20.749 | 5/5 | 5/5 | 5/5 |
| OmniFold | 32k x 1 | 1.385 | 2.211 | 0/5 | 0/5 | 0/5 |
| IBU | 32k x 1 | 0.359 | 1.825 | 5/5 | 0/5 | 5/5 |
| OmniFold, grouped | 16k x 2 | 1.330 | 2.820 | 0/5 | 0/5 | 0/5 |
| IBU, grouped | 16k x 2 | 0.334 | 1.962 | 5/5 | 0/5 | 5/5 |
| OF + generator | 32k x 1 | — | 5.746 | 3/5 | 2/5 | 3/5 |
| OF grouped + generator | 16k x 2 | — | 6.072 | 3/5 | 2/5 | 3/5 |

### S14P

| Point fit or interval | Inputs | Point W₁ (GeV) | Width (pp) | R4 | R1 | Drawn sample |
|---|---|---:|---:|---:|---:|---:|
| Single MM / KL | 32k x 1 | 0.417 | 22.403 | 5/5 | 5/5 | 5/5 |
| Paired MM / KL | 16k x 2 | 0.400 | 22.390 | 5/5 | 5/5 | 5/5 |
| KL floor | 16k x 2 | — | 20.686 | 5/5 | 5/5 | 5/5 |
| OmniFold | 32k x 1 | 1.174 | 2.195 | 0/5 | 0/5 | 0/5 |
| IBU | 32k x 1 | 0.359 | 1.843 | 5/5 | 0/5 | 5/5 |
| OmniFold, grouped | 16k x 2 | 1.286 | 2.737 | 0/5 | 0/5 | 0/5 |
| IBU, grouped | 16k x 2 | 0.334 | 1.959 | 5/5 | 0/5 | 5/5 |
| OF + generator | 32k x 1 | — | 5.643 | 3/5 | 2/5 | 3/5 |
| OF grouped + generator | 16k x 2 | — | 5.975 | 2/5 | 2/5 | 2/5 |

For equal reads, 16k truth records are nested in a set of 32k. The grouped comparison uses exactly the same 16k simulation IDs and two views. Each pair receives a shared Poisson multiplicity. Plain empirical bands use statistical variation of MC and data. The generator sensitivity adds the larger absolute Herwig or A14 shift in quadrature with the standard error before multiplying by the simultaneous critical value. No JES term enters this table. KL boxes assume a truth-divergence budget and zero response transfer. The different assumptions must be compared alongside widths.

[Matched IDs](evidence/04/complete_matched_ids.csv) · [Point errors by bin](evidence/04/complete_fit_bins.csv) · [All band endpoints](evidence/04/complete_per_bin.csv) · [Mean width by bin](evidence/04/complete_width_by_bin.csv) · [All variants and assumptions](evidence/04/complete_box_summary.csv) · [Historical V7 check](evidence/04/S14_legacy_check.csv)

### Additional S4 statistical refits

| Method | Old W₁ | Replay W₁ | Old R4 hits | New R4 hits | New R1 hits | New width (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ensemble_OF_it3_M5 | 1.618 | 1.618 | 0/5 | 0/5 | 0/5 | 2.751 |
| CFM_Unfold_6D | 0.756 | 0.756 | 0/5 | 0/5 | 0/5 | 2.570 |
| Iter_CFM_3it | 0.654 | 0.654 | 0/5 | 0/5 | 0/5 | 2.443 |

The archived ensemble and flow bands used 15 resamples at trial 0 and shared uncertainty estimates across the other trials. The new bands use a separate set of 15 per trial. The other neural comparisons use separate statistical fits as indicated in the ledger. These repeated fits do not make the five trials independent.

Intervals use the original ten bin fractions. The historical distance normalizes the included fractions. In 17 of 80 one-pass and 7 of 80 iterative flow histograms the included mass falls short of one by more than 10⁻¹⁰. The largest deficit is 0.033 percentage points. Neither assigning the missing mass to the first bin nor normalizing every histogram alters the simultaneous counts. [Raw bin fractions](evidence/04/S4_histogram_mass.csv) · [Support conventions](evidence/04/S4_support_conventions.csv).

The separate 100-resample experiment uses pool permutation seed 9100. Its binned error in the original weighting is 1.334319 GeV and becomes 1.616018 GeV under the bin-center spacing convention. The change is evaluated on exactly the same point predictions. The last bin is open for counting, with surrogate center 139 GeV for the latter distance.

[Five 100-bootstrap samples](evidence/04/B5/samples.csv) · [Archived versus repeated](evidence/04/B5/comparison.csv) · [Two distance definitions](evidence/04/B5/metric.csv)

The five separate 100-replicate jobs use one R4 target and four composition samples. The latter correspond to two calibrations and two signs. The table below compares the R4 cumulative error and the two recovered mean gaps. All 44 scalar comparisons are in the linked ledger.

| Statistic | Archived (GeV) | Replayed (GeV) |
|---|---:|---:|
| R4 binned error | 1.33431932 | 1.33431928 |
| Mean gap, point calibration | 0.40954192 | 0.40954180 |
| Mean gap, frozen bootstrap calibration | 0.19542838 | 0.19542875 |

## Composition and detector distinguishability

The 180 GeV comparison uses the frozen nominal bridge. The 210 GeV comparison is a transfer stress. The primary bounded-moment tilt and the secondary bootstrap-calibrated tilt were selected using the old training sample. The cut and tilt combinations receive a simultaneous error allocation over both moment radii and both means. The mass gap below uses both views symmetrically. Its lower limit bounds a shift between two reweighted means. It gives no lower bound on nonidentification.

| Cut | Calibration | Pairs | Gap (GeV) | Lower limit (GeV) | B+ upper | B− upper |
|---|---|---:|---:|---:|---:|---:|
| 180 | bounded | 179989 | 3.876 | 3.018 | 0.3984 | 0.3278 |
| 180 | bootstrap | 179989 | 4.604 | 3.805 | 0.4844 | 0.3890 |
| 210 | bounded | 179996 | 4.249 | 3.190 | 0.4211 | 0.3418 |
| 210 | bootstrap | 179996 | 5.050 | 4.064 | 0.5117 | 0.4051 |

Weighted AUC uses predictions on the second readout, weights from the first readout and different event IDs across the two roles. In the mass-tilt control, weights use truth mass. The z column is the score-mean difference divided by its estimated error for two hypothetical independent 12,000-event observations. It is a scale comparison. AUC standard errors refer to integration on the weighted simulation sample with a fixed critic.

| Cut | Held-out score | AUC | AUC SE | z at 2 × 12k |
|---|---|---:|---:|---:|
| 180 | raw_mass | 0.50089 | 0.00063 | 0.97 |
| 180 | ridge | 0.50453 | 0.00065 | 1.61 |
| 180 | hgb | 0.51228 | 0.00065 | 4.22 |
| 180 | mlp | 0.51332 | 0.00064 | 4.46 |
| 180 | mass_tilt_control | 0.54202 | 0.00012 | 12.66 |
| 210 | raw_mass | 0.49811 | 0.00067 | 0.56 |
| 210 | ridge | 0.51802 | 0.00071 | 4.22 |
| 210 | hgb | 0.52230 | 0.00069 | 6.91 |
| 210 | mlp | 0.52415 | 0.00068 | 7.71 |
| 210 | mass_tilt_control | 0.54213 | 0.00012 | 12.57 |

[Primary and secondary results at 180](evidence/witness/population_180.csv) · [Critics at 180](evidence/witness/critics_180.csv) · [At 210](evidence/witness/critics_210.csv)

![Composition at fixed weights](evidence/witness/frozen_tilts.png)

### Direct two-sample check on additional generator streams

The weighted-critic results above motivated a separate experiment on 180,000 new generated pairs. The score and event acceptance probabilities were fixed before these additional data were generated. The moment test uses all retained pairs. Each direction of the discrimination comparison uses only its own set of generator events. Each test has a threshold of 0.05/12 within this additional study.

| Tilt | n | Truth gap | Lower limit | log E (+) | log E (−) | Both at B = 0.465 |
|---|---:|---:|---:|---:|---:|---:|
| bounded | 179992 | 3.799 | 2.951 | 721.55 | 1357.84 | yes |
| bootstrap | 179992 | 4.511 | 3.722 | 32.77 | 389.79 | yes |

To check the preset radius, the log of the mixed betting capital must reach log(240) = 5.481 on each sign. The fixed-threshold score keeps the covariance of the paired numerator and normalizer. Earlier upper limits used separate moment bounds on a different sample.

For a common comparison on all retained pairs, each readout receives the weight from the other readout. Both directions enter with equal weight. This descriptive calculation uses all accepted pairs. The integration errors include the common denominator and do not describe detector-systematic uncertainty.

| Tilt | Test | Truth (GeV) | Reconstructed (GeV) | Difference (GeV) |
|---|---|---:|---:|---:|
| bounded | residual | 3.799 ± 0.053 | 0.277 ± 0.051 | 3.522 ± 0.039 |
| bounded | mass_control | 3.881 ± 0.023 | 3.748 ± 0.026 | 0.134 ± 0.008 |
| bootstrap | residual | 4.511 ± 0.064 | 0.335 ± 0.061 | 4.176 ± 0.048 |
| bootstrap | mass_control | 4.606 ± 0.028 | 4.449 ± 0.031 | 0.157 ± 0.010 |

[Full-pool readout sums](evidence/witness/confirmation/mass_receipts.csv) · [Finite-sample comparison](evidence/witness/confirmation/mass_comparison.csv). The following permutation tests use disjoint, accepted samples for the two signs, so their realized mass shifts differ from the full-pool calculation.

| Tilt | Score | n per sign | Particle shift (GeV) | Visible shift (GeV) | AUC | Randomization p |
|---|---|---:|---:|---:|---:|---:|
| bounded | MLP | 12000 | 4.112 | 0.737 | 0.5185 | 0.00005 |
| bounded | truth_mass_control | 12000 | 3.815 | 3.758 | 0.5415 | 0.00005 |
| bootstrap | MLP | 12000 | 4.343 | 0.162 | 0.5144 | 0.00005 |
| bootstrap | truth_mass_control | 12000 | 4.848 | 4.759 | 0.5536 | 0.00005 |

The randomization statistic is an absolute mean-score difference. The p-values do not test the size of the AUC. The positive control uses a direct truth-mass tilt with raw detector mass as its score. [Design](manuscript/audit/direct_discrimination.md) · [Per-shard moments](evidence/witness/confirmation/per_shard.csv) · [Distinct sample IDs](evidence/witness/confirmation/direct_tests.csv)

## Positive-part residual support

The invalid variance-rescaled diagnostic is excluded. Each row sums two signed upper confidence limits, allocating 0.05/16 within each experiment. These are residual contributions in GeV. They omit observed-data and response uncertainty. The second cohort was reserved before its generation.

| Inputs | B | Score | Residual upper width | Plug-in value |
|---|---|---|---:|---:|
| development | 0.376 | Jensen | 6.0129 | 5.4911 |
| development | 0.376 | zero | 5.1636 | 4.6081 |
| development | 0.376 | capped | 5.1637 | 4.6060 |
| development | 0.376 | projected | 5.1636 | 4.6062 |
| development | 0.465 | Jensen | 7.3369 | 6.7317 |
| development | 0.465 | zero | 6.3436 | 5.6981 |
| development | 0.465 | capped | 6.3428 | 5.6931 |
| development | 0.465 | projected | 6.3430 | 5.6934 |
| prospective | 0.376 | Jensen | 6.2594 | 5.9382 |
| prospective | 0.376 | zero | 4.9530 | 4.5985 |
| prospective | 0.376 | capped | 4.9521 | 4.5968 |
| prospective | 0.376 | projected | 4.9521 | 4.5968 |
| prospective | 0.465 | Jensen | 7.6461 | 7.2888 |
| prospective | 0.465 | zero | 6.0898 | 5.6867 |
| prospective | 0.465 | capped | 6.0880 | 5.6839 |
| prospective | 0.465 | projected | 6.0880 | 5.6839 |

[Derivation](SUPPORT.md) · [Additional paired scores](evidence/05/prospective/scores.csv)

## Event-level evidence and the cost of replication

The local analysis of the recovered detector outputs is distinct from an attempt to regenerate individual showers. The original 520 shards contain 62,000 hard events and 104,000 detector calls. The saved truth selection retained 51,106 records. Distinct complete keys do not prove independence. The original role formulas shared 33,840 inputs before hashing across different engines, including 940 on the same event at mean pileup 40. The 20,000-record minimum-bias library contains 1,794 empty calorimeter deposit records. In the reconstructed draws at 200, the mean number of nonempty draws is 181.97. The two overlays share at least one background event in 86.24% of the pairs and at least one event at the same rotation in 2.82%. These comparisons condition on a fixed library. All 260 cache entries agree. The production analysis reproduced 105,600 S19 widths and all numerical fields of 60,000 S22 trial records. See [event sources](evidence/07/shards.csv), [local checksums](evidence/07/batches.csv), [resplitting](evidence/07/splits_by_uid_both_versions.csv) and [timing crosswalk](evidence/07/scheduler_crosswalk.csv).

| PF mean groomed mass, pileup 200 | Archive (GeV) | Production replay | Released version |
|---|---:|---:|---:|
| k1_24k | 14.65238 | 14.65238 | 14.65145 |
| full_12k | 12.06294 | 12.06294 | 12.04909 |
| pu_12k | 12.46546 | 12.46546 | 12.45399 |
| pu_eqtot | 12.10819 | 12.10819 | 12.10513 |
| pu_eqcpu | 12.10865 | 12.10865 | 12.10554 |

At 12,000 events per replicated arm and the historical settings, redrawing the pileup alone keeps 84.46% of the full reduction. At modeled cost parity it approaches the full-pair width. The timing table contains modeled core-hours per independent run using the recovered production measurements. The final column includes the simulation time for a new shared background library. Generation of this library is accounted for separately from hard-event generation. The main comparison holds it fixed.

| Method | Selection basis | Hard calls | Marginal | With new pilot | With pilot and library simulation |
|---|---|---:|---:|---:|---:|
| single | preselected | 24000 | 47.07 | 55.13 | 60.09 |
| single | yield_adjusted | 28985 | 56.84 | 66.58 | 71.54 |
| full | preselected | 24000 | 46.94 | 55.01 | 59.97 |
| full | yield_adjusted | 28986 | 56.69 | 66.44 | 71.39 |
| pu12 | preselected | 12000 | 24.26 | 32.32 | 37.28 |
| pu12 | yield_adjusted | 14493 | 29.29 | 39.04 | 43.99 |

The 2,000-event crossed pilot uses four overlay combinations and two showers per truth event. The yield-adjusted rows also charge for generator events failing the fiducial selection. [Full cost ledger](evidence/07/cost_both_versions.csv) · [Multiplier and budget factorial](evidence/07/S19_factors.csv) · [Independent folds](evidence/07/S19_auxiliary_folds.csv)

## Pilot forecasts

The disjoint crossed pilot predicts 87.8% retention in the highlighted PF example, versus 59.9% when the calculation removes pure pileup fluctuations only. In the 24 S19 conditions the mean absolute errors after clipping are 9.39 and 18.02 percentage points. Most of the improvement comes from PF. In Calo alone the pure-pileup control has a small advantage. This is a retrospective check with shared events across conditions.

![Pilot predictions](evidence/07/pilot_retention.png)

[Pilot definition](manuscript/audit/retention_design.md) · [Per-setting predictions](evidence/07/pilot_retention.csv) · [Rank diagnostics](evidence/07/ranks_disaggregated.csv)

## Occupancy and fresh transports

The baseline reconstructs tracks from simulated silicon crossings before pileup overlay. The 84.5% retention is for this particular model. A separate five-event program check varies the retention of each track with the number of foreign trajectory markers in its coarse angular cell. The removal probability is 1 − (1 − c)ⁿ. The cell size and c describe a stress test without a detector-efficiency calibration.

The two fresh programs give identical stock outputs at the same seeds. The packed library reproduces 770 fields to the printed precision. All 350 calorimeter comparisons within the instrumentation test agree. The zero-overlay response is unchanged. Each row uses multiple views of the same five pilot events. Counts of repeated track appearances are shown explicitly.

| Pileup | c | Views | Both pass | Lost hard tracks | Lost pileup tracks | Groomed mass changes | Median absolute change (GeV) |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 10 | 8 | 0/971 | — | 0 | 0.000000 |
| 0 | 0.25 | 10 | 8 | 0/971 | — | 0 | 0.000000 |
| 0 | 1 | 10 | 8 | 0/971 | — | 0 | 0.000000 |
| 40 | 0 | 20 | 18 | 0/1942 | 0/10364 | 0 | 0.000000 |
| 40 | 0.25 | 20 | 17 | 30/1942 | 200/10364 | 4 | 0.000000 |
| 40 | 1 | 20 | 17 | 112/1942 | 669/10364 | 8 | 0.000000 |
| 140 | 0 | 20 | 18 | 0/1942 | 0/35560 | 0 | 0.000000 |
| 140 | 0.25 | 20 | 18 | 82/1942 | 1550/35560 | 9 | 0.000005 |
| 140 | 1 | 20 | 18 | 309/1942 | 5725/35560 | 18 | 0.045058 |
| 200 | 0 | 20 | 16 | 0/1942 | 0/50286 | 0 | 0.000000 |
| 200 | 0.25 | 20 | 16 | 90/1942 | 2997/50286 | 9 | 0.000149 |
| 200 | 1 | 20 | 16 | 386/1942 | 10735/50286 | 15 | 0.258757 |

The program check cannot estimate the change in width gain. The production-scale intervention has not been run. The test of whole-event PF-to-Calo replacement is a different diagnostic. [Stock control](evidence/06/native/control_check.json) · [All five events](evidence/06/native/control_views.csv) · [Tracking summary](evidence/06/native/control_summary.csv) · [JES response](evidence/06/jet_response.csv) · [Particle-flow migration](evidence/06/PF_migration.csv)

### Repeating the simulation from particle records

The shared-file test uses the same 20 hard events at three range cuts in mm. The early prototype uses an original hard-event file with newly produced pileup. The other small checks regenerate the hard events at documented seeds and use the recovered 20,000-event pileup library. Exact means equality of all seven recorded jet fields for a readout. We align columns by name and omit shifted positive-pileup records absent from the early prototype. The studies have different inputs and are displayed separately.

| Input | Channel | All fields equal / views | Median absolute mass difference (GeV) | Maximum absolute mass difference (GeV) |
|---|---|---:|---:|---:|
| original_hepmc_0.5 | truth | 20/20 | 0.00000 | 0.00000 |
| original_hepmc_0.5 | zero_p | 15/40 | 0.52215 | 8.04559 |
| original_hepmc_1.0 | truth | 20/20 | 0.00000 | 0.00000 |
| original_hepmc_1.0 | zero_p | 6/40 | 1.26103 | 10.20215 |
| original_hepmc_2.0 | truth | 20/20 | 0.00000 | 0.00000 |
| original_hepmc_2.0 | zero_p | 5/40 | 1.08553 | 13.97221 |
| original_hard_regenerated_pileup | truth | 5/5 | 0.00000 | 0.00000 |
| original_hard_regenerated_pileup | zero_p | 0/10 | 2.53681 | 10.05498 |
| original_hard_regenerated_pileup | overlay_p | 0/60 | 5.12944 | 34.82428 |
| regenerated_hard_original_pileup_mev | truth | 24/24 | 0.00000 | 0.00000 |
| regenerated_hard_original_pileup_mev | zero_p | 2/36 | 2.28747 | 21.26273 |
| regenerated_hard_original_pileup_mev | overlay_p | 8/180 | 2.03851 | 63.12573 |
| regenerated_hard_original_pileup_gev | truth | 4/4 | 0.00000 | 0.00000 |
| regenerated_hard_original_pileup_gev | zero_p | 0/8 | 0.74751 | 7.64929 |
| regenerated_hard_original_pileup_gev | overlay_p | 0/48 | 1.97909 | 11.60854 |

[Same-file comparison](evidence/06/native/paired_control_same_hepmc.csv) · [Other channels](evidence/06/native/stock_summary.csv) · [Local calls and timings](evidence/06/native/historical_stock_run.json)
