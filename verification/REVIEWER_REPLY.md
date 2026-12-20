# Response to the seven checks on Luoshen V11.2

Thank you for rerunning the analysis and for identifying the issues in the counting code and the positive-part argument. Your observation about paired mean-mass intervals also holds when we charge both methods for every attempted detector read, including failures. Across five settings, the reduction in mean width is **14.0% to 15.0%**. The W benchmark is sensitive to the generation cuts and the choice of reference.

We preserved [V11.2 at fb101e7](https://github.com/zhiruzheng/luoshen-prl/commit/fb101e7dde8e9c13232e8f8deb654628190c24b2) and the available original inputs and outputs. We kept reconstructions, regenerated events and changes to the statistical procedure separate. The public verification commit is pinned in the issue reply. Its [index](README.md) lists a reproducible numerical check for each item. Sections 1–7 of `REPRODUCTION.md` give the commands for the corresponding answers. Section 8 covers the checks we added. Running `python integrity.py` from the verification directory verifies its files. Input identifiers and hashes are in `evidence/00/`.

## 1. We reconstructed the S5 and S6 counts

The original S6 summary assigned a literal 20 to the paired count. That was a reporting error. We replaced the assignment with a direct test of whether the lower endpoint is at or below the truth and the upper endpoint is at or above it. **The original per-trial endpoint files were unavailable for every row.** We reconstructed the endpoints using the recovered event pools and production schedules, including the replacement of the ordinary paired summary at step 1051 and the separate final R5 calibration.

The table gives the finite-pool truth and mean full widths in GeV. Wins count narrower paired intervals. The last column counts paired intervals containing the truth.

| Case | S5 truth | Single | Paired | Wins | Hits |
|---|---:|---:|---:|---:|---:|
| R1 | 45.68654 | 7.627 | 6.646 | 20/20 | 20/20 |
| R2 | 44.24351 | 7.598 | 6.658 | 20/20 | 20/20 |
| R3 | 45.56347 | 7.708 | 6.730 | 20/20 | 20/20 |
| R4 | 49.64591 | 9.265 | 7.997 | 20/20 | 20/20 |
| R5 | 45.56228 | 10.438 | 9.783 | 20/20 | 20/20 |
| R5 CRN | 45.56228 | 11.344 | 10.750 | 19/20 | 20/20 |

All single and comparator entries also give 20/20. S6 reuses the paired S5 trials. Thus 240 primary and 360 external intervals produce the 36 table entries. Inserting one miss in each of the six paired rows separately returns 19/20 in every test. The external R1 routine used the closure-only mean of 45.61912 GeV. S5 pooled nominal simulation and closure records. The revised matched comparison uses one truth per case. With the stricter R5 calibration, pairing beats single readout in 17/20 splits. Split FLCI has a slightly smaller mean width, 13.147 versus 13.186 GeV.

**Verification.** Run `python manuscript/audit/verify_S56.py`. In `evidence/01/`, `paired_direct.csv` and `external_replay.csv` give the endpoints and truths. `verified_S56.csv` maps them to S5 and S6. These are overlapping splits, so the hit counts alone do not establish a population coverage probability.

## 2. Event order explains the fixed-target R4 anomaly

We recovered the production sampler. It concatenated 10,200 background and 1,800 W events before the split. The training sample contained 9,000 background and no W events. Validation contained 1,200 background and all 1,800 W events. The released sampler shuffles this mixture. With the original order, the fits frequently reverted to unit weights.

| Target | W in train / validation | Fallbacks, single / paired | Mean binned W₁, GeV |
|---|---:|---:|---:|
| Refreshed | 1,350.83 / 449.17 | 0 / 0 | 0.385 / 0.390 |
| Fixed, original order | 0 / 1,800 | 98 / 94 | 3.993 / 3.824 |
| Fixed, same IDs shuffled | 1,348 / 452 | 0 / 0 | 0.428 / 0.458 |
| W first | 1,800 / 0 | 12 / 12 | 4.041 / 4.106 |

The first three rows use 100 trials each and the last uses 12. The refreshed class counts are averages. For the original fixed order, the two single fits that did not fall back both selected 0.2. The six paired fits selected (0.01, 0.0001) four times, (0.06, 0.0001) once and (0.25, 0.0001) once.

**Verification.** The original per-fit logs are missing. These selections are replays. Section 2 gives the six commands using `v6_replay.py` and `v6_check.py`. The order hashes, counts and fit choices are in `evidence/02/v6_fixed_000.csv` and `V6_comparison.csv` in the same directory. We revised Supplemental Sec. S4.3. The large error follows a class imbalance induced by ordering. The shuffled fixed target gives a slightly smaller point error for the single fit. The interval-width comparison measures a different outcome.

## 3. W sensitivity depends on the generated signal and the reference

At the original cuts, the S7 and S10 mean lower margins over the fixed PYTHIA reference were +0.00847 and +0.00616. The corresponding full widths were 0.07488 and 0.08013. Both gave 20/20 exclusions. The fixed reference values were 0.06061253 and 0.07491099, with truth shifts of 0.05899 and 0.06234, respectively. The original W daughter axes are unavailable. We therefore measured merged fractions on the regenerated pools, requiring both terminal decay quarks within ΔR < 0.8 of the leading truth jet.

We used PYTHIA 8.310 and Delphes 3.5.1 with four 1,500-event shards per signal pool, generator seeds 600001–600004 and detector seeds 650001–650004. We fixed the W fraction at 15% and B at 0.376. The Z window is 66–116 GeV. The shift is truth minus reference. Width is the full two-sided interval width. Margin is the lower endpoint minus reference. Entries are means on the probability scale. Each count uses 20 overlapping splits.

### S7 uses Soft Drop mass and τ₂₁

The tensor-product fit samples 12,000 records from a 16,000-event mixture. The regenerated reference is 0.060492896.

| Signal selection | Merged | Shift | Width | Margin | Exclusions |
|---|---:|---:|---:|---:|---:|
| 210, default Z | 65.04% | 0.05983 | 0.07493 | +0.00954 | 20/20 |
| 210, Z window | 64.58% | 0.05813 | 0.07490 | +0.00846 | 20/20 |
| 180, default Z | 52.96% | 0.04700 | 0.07521 | −0.00056 | 11/20 |
| 180, Z window | 50.00% | 0.04418 | 0.07535 | −0.00285 | 0/20 |
| 180, Z window, our extra seeds | 53.00% | 0.04841 | 0.07506 | +0.00047 | 13/20 |
| Harder Z+jets | — | −0.00059 | 0.07466 | −0.03762 | 0/20 |

### S10 uses ungroomed mass and τ₂₁

The additive fit uses a fixed 12,000-event target. The regenerated reference is 0.076583274.

| Signal selection | Merged | Shift | Width | Margin | Exclusions |
|---|---:|---:|---:|---:|---:|
| 210, default Z | 65.56% | 0.06326 | 0.07916 | +0.00897 | 20/20 |
| 210, Z window | 64.67% | 0.06206 | 0.07909 | +0.00700 | 20/20 |
| 180, default Z | 52.33% | 0.04858 | 0.07862 | −0.00297 | 1/20 |
| 180, Z window | 51.17% | 0.04751 | 0.07858 | −0.00254 | 3/20 |
| 180, Z window, our extra seeds | 53.33% | 0.05008 | 0.07872 | −0.00143 | 4/20 |
| Harder Z+jets | — | 0.00178 | 0.07643 | −0.03495 | 0/20 |

We reproduce all four specified selections and the harder-background control. Our extra seeds were 710001–710004 and 750001–750004. The exact seeds for your additional 2/20 and 3/20 result were unavailable, so that particular comparison remains open.

### Matching the replacement events

We held the remaining 85% of the background and the nominal simulation fixed. For the replacement component we required leading truth jet transverse momentum of 150–550 GeV, hard-process transverse momentum of 210–550 GeV and absolute pseudorapidity below 2.5. We matched in cells of 15 GeV, 15 GeV and 0.5. This common high-momentum region changes the population under study.

| Table and matched component | Merged | Shift | Width | Margin | Exclusions |
|---|---:|---:|---:|---:|---:|
| S7, ZW from 180 window | 65.21% | 0.05880 | 0.07523 | +0.01009 | 20/20 |
| S7, ZW from 210 window | 66.83% | 0.06031 | 0.07532 | +0.01225 | 20/20 |
| S7, harder Z+jets | — | −0.00043 | 0.07467 | −0.03717 | 0/20 |
| S10, ZW from 180 window | 64.94% | 0.06363 | 0.07916 | +0.00826 | 20/20 |
| S10, ZW from 210 window | 66.61% | 0.06432 | 0.07925 | +0.01003 | 20/20 |
| S10, harder Z+jets | — | 0.00178 | 0.07637 | −0.03597 | 0/20 |

### Matching the production cuts and charging for the reference

In a separate design we applied a common Z window and common generation threshold to simulation, background and signal. We used 20 generated blocks per setting and a disjoint pooled reference of 63,999 events at 180 GeV or 63,998 at 210 GeV. Blocks at a given threshold share their reference. We allocated 0.04 error probability to the target and 0.01 to the reference.

Our follow-up check found that training can change the signal fraction left in a fixed-quota certification fold. We therefore weight the two known simulation strata at 85% and 15%. The table contrasts the original equal weighting of events with this correction. Margins use the upper reference limit and are in percentage points.

| Cut (GeV) | Score | Original weights | Fixed strata | Mean margin |
|---|---|---:|---:|---:|
| 180 | S7 | 3/20 | 4/20 | −0.302 |
| 180 | S10 | 0/20 | 0/20 | −0.682 |
| 210 | S7 | 18/20 | 19/20 | +0.321 |
| 210 | S10 | 3/20 | 1/20 | −0.391 |

Figure 4(b) uses the fixed strata. Harder background alone gave zero exclusions. These comparisons test specific reference values. The cuts change the physical signal, and the protocols differ in the fitted predictor and target sampling as well as in grooming.

A separate held-out truth contrast at the historical cuts gives a lower limit of 0.748 for the square root of the full-state Pearson divergence, above both 0.376 and 0.465. We report this as sensitivity to a particular background value. The global class cannot justify a coverage claim for this injection. With separate labelled events, both residual inequalities passed for 40 frozen mean-mass fits. The lower-side check passed in 20/20 historical fits of each W score. The upper side remained inconclusive for both scores. This check is specific to those frozen predictors. It does not certify the revised fits or establish two-sided coverage for the signal.

**Verification.** Sections 3 and 8 identify the generation, matching, replay and weighting commands. See `03/component_full.csv`, `03/kinematic/summary.csv`, `03/blocks/references.csv`, `03/bridge/summary.csv` and `08/quota_W.csv` under the evidence directory. Supplemental Secs. S4.2, S4.5 and S4.6 distinguish the three comparisons.

## 4. Figure 1 now shows one full trial and both truth spectra

We replaced the averaged, cropped panel with trial 0 and the full ratio range. All five archived paired boxes contain the R4 mixture and the R1 spectrum. At the historical KL radius, single and paired mean bin widths are 22.421 and 22.410 percentage points. These boxes cannot resolve the two spectra.

The R4 truth-based KL estimate was 0.07829797. Applying a factor of 1.25 and a floor of 0.08 gives 0.0979 after rounding. Using 0.08 alone gives 20.701 and 20.727 points. We corrected Sec. S3.4 to state the rule and its use of target truth.

In the original S4 analysis, the standard neural fit received 20 cold-start resamples on trial 0. The ensemble and each flow received 15 there. IBU received 100 per trial. In S14 only the four-iteration wide MLP and four-iteration boosted tree had dedicated trial-0 bootstraps. The separate 100-resample R4 run used target seed 9100. Replaying it gives a binned error of 1.33431928 GeV against the archived 1.33431932. The same predictions give 1.6160 GeV using the bin-center distances in S4. The window estimate is 0.11338 with interval [0.09798, 0.12878], below the sample truth of 0.14450. This separate run supplies no trial-specific errors for S4.

For the matched S4 comparison, we gave each method both readouts of the same 16,000 truth events and the same 12,000 observations. The two readouts receive the same Poisson weight. Point error and joint inclusion of all ten bins are reported separately. Widths are mean full bin widths in percentage points (pp).

| Point fit and band | W₁ (GeV) | Width (pp) | R4 hits | R1 hits |
|---|---:|---:|---:|---:|
| Paired MM and KL | 0.372 | 22.410 | 5/5 | 5/5 |
| IBU, statistical | 0.418 | 1.938 | 4/5 | 0/5 |
| OmniFold, statistical | 1.558 | 2.627 | 0/5 | 0/5 |
| OmniFold plus generator variation | 1.558 | 5.173 | 2/5 | 1/5 |

The statistical bands use 20 new fits per trial for OmniFold and 100 for IBU. The last row adds the larger A14 or HERWIG shift in quadrature before simultaneous calibration. No JES term is included here. The KL box constrains the truth law and uses zero transport. The paired point estimate is fitted separately. These distinct assumptions preclude a blanket ranking.

On S14, shuffling the fixed observation IDs reduces paired MM point error from 4.177 to 0.400 GeV. IBU gives 0.334 GeV in both orders. We also ran 15 separate resamples for each trial of the S4 ensemble and both flows. All three give zero joint R4 hits in five overlapping trials under their statistical bands.

**Verification.** See Sec. S4.1 and command group 4. The files `complete_matched_ids.csv`, `complete_fit_summary.csv`, `complete_box_summary.csv` and `complete_width_by_bin.csv` in `evidence/04/` give the common IDs, point fits, assumptions and individual bin widths.

## 5. We replaced the rescaled curve in Fig. 3(c)

Your example is correct. Enumerating all 18 outcomes gives unit variance for Z and E[(Z + 1.75)₊²] = 3.8965252521. At B = 0.465 the proposed width is 0.8538725. The valid nonnegative weights 1 ± Br attain 0.930. Matching the variance does not preserve the required positive-part inequality.

We removed that curve. For each sign s and fixed shift λ, take a nonnegative function d of the truth state, frozen before evaluation. Conditional independence makes the expected product of (sR₁ + λ + d) and (sR₂ + λ + d), given X, equal to (sr + λ + d)². This dominates (sr + λ)₊². An individual product can be negative, so Sec. S3.3 gives a separate bounded-score argument for its mean.

On 47,998 held-out pairs at B = 0.465, the Jensen and zero-slack paired upper bounds are 7.646 and 6.090 GeV. They concern only the residual contribution. The new lower-bound row gives 3.54 and 4.37 GeV for expected interval width in a Gaussian reference model with clipped mass at B = 0.376 and 0.465. It has no interpretation as a Delphes lower bound.

**Verification.** Command group 5 covers the counterexample and signed scores. The input ledger is `evidence/05/prospective/scores.csv`. The plotted values are in `evidence/08/figure3.csv`.

## 6. Detector migrations and the open tracking question

The standalone PF tracker uses simulated track IDs and pre-step momentum at the first recorded step per distinct silicon layer. It requires at least four layers, averages transverse momentum and then applies smearing. Tracking precedes pileup overlay. Charged pileup removal is idealized. The standalone pseudo-data are truth selected at jet transverse momentum above 150 GeV and absolute pseudorapidity below 2. Failed reconstructions remain outcomes. The historical Run-2 pools require the relevant truth and reconstructed jets. The new equal-attempt comparison also retains failed reads.

We reproduce your median ratios of 1.025, 1.025 and 1.000 for ordinary mass, transverse momentum and Soft Drop mass. In 12,000 original common-seed pairs, 1,237 ordinary masses changed bin. The stored groomed mass, τ₂₁, multiplicity and absolute pseudorapidity were unchanged at tolerance 10⁻⁵. The historical JES variation acts on the final ordinary jet.

| Intervention | Groomed migrations, +2.5% | Groomed migrations, −2.5% |
|---|---:|---:|
| Direct groomed-mass rescaling | 512 | 539 |
| Uniform PF rescaling | 494 | 512 |
| Neutral hadrons only | 174 | 142 |

The two PF tests use a separate 12,000-event cohort with reclustering. Neutral-only changes also move τ₂₁ in 11,033 and 11,037 records. In the low-threshold window control the S10 exclusion count moves from 3/20 to 7/20 and 0/20 under the uniform shifts.

An instrumentation test on five events changed groomed mass in 9 of 16 accepted views at the intermediate track-loss setting. The production hit histories needed to apply this intervention retrospectively were unavailable. **We have no measurement of the change in interval-width gain from occupancy-dependent tracking.** We restrict the retention claim to the specified detector and tracking model.

**Verification.** See Secs. S4.3 and S5.1 and command group 6. The migration and instrumentation records are `jet_response.csv`, `PF_migration.csv` and `native/control_summary.csv` under `evidence/06/`.

## 7. We reproduced S19 and S22 from the production records

We recovered 520 hard-scatter shards and their worker logs. Rebuilding the five caches from 62,000 rows yielded 51,106 selected records. All 260 arrays and scalar entries matched. The reconstructed 104,000 shower keys and 312,000 overlay keys are distinct within each family. This checks the recorded assignment. Statistical independence conditional on the shared inputs and background library remains a modeling assumption.

The production implementation at [2986fbb](https://github.com/zhiruzheng/luoshen-prl/commit/2986fbbb78c735148bfc59227d2a661c81c1f42c) reproduces all 105,600 S19 widths to within 7.3 × 10⁻¹⁰. Under the V11.2 implementation, the multiplier grid changes exclusion counts in 23 of 1,056 cells and integer budgeting affects one more. Hit counts are unchanged. All 60,000 S22 records agree numerically. We report S19 as the production replay. The Letter uses the disjoint 3,329-event reference in S22. At mean pileup 140 and 200, one-sided exclusions on PF mean Soft Drop mass are 41 and 8 per 100 splits for overlay only, and 68 and 15 for full pairing.

For PF mean Soft Drop mass at mean pileup 200, nominal-closure widths for single, full and overlay-only designs are 14.652, 12.063 and 12.465 GeV. From unrounded widths, overlay alone retains **84.46%** of the full reduction at the same 24,000 readouts, reported as 84.5% in the Letter. The 86.8% in S18 uses 12,000 truth events per arm and a different single-readout comparator.

| Strategy | Hard showers | Marginal core-hours | With fresh pilot |
|---|---:|---:|---:|
| Full replication | 24,000 | 46.94 | 55.01 |
| Overlay only | 12,000 | 24.26 | 32.32 |

These are estimated core-hours for preselected inputs with a fixed minimum-bias library. A fresh crossed pilot adds 2,000 particle events, 4,000 showers and 8,000 reconstructions to each design. At comparable generation-inclusive cost, the overlay width is 12.108 GeV compared with 12.063 for full replication. Across 24 settings, overlay is narrower in nine at matched cost.

The auxiliary S19 folds had disjoint simulations but overlapping pseudo-data. Using two disjoint targets of 4,164 events, overlay wins 24/24 comparisons against single readout and 10/24 against full pairing at equal hard-shower count. S22 already separates its target and reference.

The complete historical HepMC inputs and engine states are missing. In a separate regeneration, 47,580 of 52,000 PYTHIA rows matched all stored truth fields. Reading 20 preserved original events recovered all 20 truth jets at each of three production cuts. Detector outputs differed across installations. The event replay above uses the recovered production outputs.

**Verification.** See Secs. S5.1 and S5.4–S5.6 and command group 7. Under `evidence/07/`, `batches.csv` identifies the caches, `shards.csv` gives generation and random-stream identifiers, `splits_by_uid_both_versions.csv` gives split hashes, `scheduler_crosswalk.csv` identifies the timing logs and `cost_both_versions.csv` gives the two cost conventions. Restricted event files and private logs are omitted from this directory.

## Additional checks we initiated

**Does the mass spectrum explain the observed response?** On 179,992 held-out pairs we redistributed each of two fixed tilts within 1 GeV particle-mass bins. The particle-level gap changed from 4.51064 to 4.50995 GeV while the reconstructed gap changed from 0.33511 to 4.19197 GeV. The increase was 3.857 ± 0.047 GeV by a 60-shard jackknife. A direct mass tilt changed the reconstructed gap by less than 0.001 GeV under the same operation. Figure 1(b) isolates dependence within bins. A separate classifier test detects a small difference in reconstructed distributions.

**Does pairing survive a strict call budget?** We charged each arm for 32,000 attempted reads, used only training events to estimate scales and drew 12,000 observations per setting. Every setting gave narrower paired intervals in all 20 blocks. The reduction in mean width ranged from 13.97% to 15.02%. The smallest individual reduction was 0.572 GeV. Settings share inputs within a block. We report the five comparisons separately.

**How well does the pilot predict where to spend the budget?** With a disjoint pilot, the rank correlations were 0.826 for the 40 mixture settings and 0.583 for the 24 nominal settings. At fixed detector view and pileup, it ordered 67 of 80 observable pairs in the mixture comparison and 30 of 36 in nominal closure. At fixed view and observable it ordered only 14 of 24 pileup pairs in closure. We now distinguish ranking observables, predicting the size of the gain and reducing computing cost.

**Additional table checks.** We recovered the driver and original event pools for S2. The original per-fit output was unavailable. The 40 reconstructed splits with five methods each reproduce all 200 printed numerical entries. We clarified the comparison column in S11 and the different refit counts in S12. We corrected the rounding of several entries, including three in S18. We also separated the first-readout conditional loss rate (1,780/13,547 or 13.14%) from the overall discordance rate (3,597/47,999 or 7.49%) under the tighter cut.

**Which radius and target are being used?** We verified all 285 printed values in the Pearson frontier of S13. An auxiliary historical KL scan agrees numerically with B²/2 in tuning and evaluation. The retained code uses log(1 + B²) and changes five exclusion counts. The original runtime choice cannot be established from that match alone. This auxiliary scan is separate from the S4 radius. We also recalculated the Gaussian comparison for the clipped target and wrote out the exact finite-sample width terms.

The detailed calculations and commands are in `evidence/08/` and Sec. 8 of `REPRODUCTION.md`. We appreciate the independent check. Please keep the issue open for verification of these records.
