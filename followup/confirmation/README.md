# What Should We Simulate Twice in Collider Unfolding?

[Letter](paper/main_prl.pdf) · [Supplement](paper/supplement.pdf) · [Issue #1](https://github.com/zhiruzheng/luoshen-prl/issues/1) · [Analysis commands](analysis/README.md) · [Checksums](SHA256SUMS.txt)

This update adds a 32-block W test, a separate detector sample with occupancy-dependent track loss, and signed bias checks for all 200 mass predictors in Fig. 1(a). The [earlier 20-block study](../w/README.md) and the [V11.2 verification archive](../../verification/README.md) remain separate. The revised Letter counts attempted detector calls in Fig. 1(a), selected readouts in the W comparison, and estimated core-hours in the cost comparison.

## Check the public records

From the repository root with Python 3.10 or later and NumPy, run

```sh
python -B followup/confirmation/records/check_records.py
```

This checks the file manifest, 400 frozen endpoints and 800 moment summaries, runs six regression tests, reconstructs split identities from the W shard records and checks the 192 intervals and paired contrasts. It also recomputes the PF widths, retained fractions, matched-cost ratios and individual refit quantiles from the endpoints. For the W and frozen-predictor comparisons, the three reference tables under records/parent are unchanged copies of the corresponding files in [7b968fd](https://github.com/zhiruzheng/luoshen-prl/tree/7b968fdca1f684b324de0e66b22d247492721143).

The public check starts from derived tables. Original event files, full overlay caches and raw worker logs remain outside the repository. See the [analysis paths and input requirements](analysis/README.md) for the separate event-level calculation.

## 1. Independent W blocks at the selected working point

The earlier matched-cut comparison motivated a new test of the S7 score built from Soft Drop mass and τ₂₁. Before generating these blocks we fixed the common 210 GeV threshold, the 66–116 GeV Z window, a 15% ZW fraction, B = 0.376, the trial count and the primary contrast in a [local design record](records/protocol.md). No externally registered protocol is implied.

| Method | Injection width (pp) | Lower margin (pp) | Injection exclusions | Pure QCD exclusions |
|---|---:|---:|---:|---:|
| Single | 7.875 | −0.019 | 17/32 | 0/32 |
| Paired | 7.734 | +0.402 | 31/32 | 0/32 |
| Split FLCI | 7.605 | +0.001 | 16/32 | 0/32 |

Each block has fresh nominal simulation and separate pure-QCD and injected targets with 12,000 selected observations each. Within a block the methods share the targets, 85/15 treatment, nominal pool, calibration and reference uncertainty. Both nominal views must pass. A single-readout design uses only the first view. Each design receives 32,000 selected detector reads plus the common 2,000-event calibration sample. The same 63,998-event PYTHIA reference is used across all blocks. Tests condition on it. The interval error allocation is 0.04 for the target and 0.01 for the reference.

The margin is the target lower endpoint minus the reference upper endpoint. Widths and margins above use percentage points. The CSVs store fractions. All exclusions were upward. Of 32 injection blocks, 17 excluded the reference with both paired and single readouts, 14 only with pairing, none only with single readouts and one with neither. The primary two-sided exact McNemar p-value is 0.0001220703125. The higher paired midpoint explains 0.350 of the 0.421 percentage point increase in the mean lower margin. The two-sided 95% exact binomial interval for 0/32 reaches 10.9%. The comparison addresses rejection of a specified QCD mean at this working point. It does not establish coverage for the injected law.

The second detector pass on one shard of block 123 was interrupted. Two complete repeats using its original seeds agreed on all saved fields. The first complete output was retained. Omitting the block gives 30/31 versus 17/31. Table S25 reports the separate development study at both thresholds and for both scores. Section S8 and Fig. S8(a) report the new test.

[Trial endpoints](records/w/rows.csv) · [Summaries and exact intervals](records/w/summary.csv) · [Contrasts](records/w/comparisons.csv) · [Leave-one-out results](records/w/leave_out.csv) · [Shard seeds](records/w/shards.csv) · [Replay hashes](records/recheck.json)

![W margins and mean Soft Drop mass widths at fixed readout count and equal estimated cost](graphics/FigS8.png)

## 2. What the mass intervals establish

In Fig. 1(a), mean jet-mass interval widths fall by 13.97–15.02% across five settings, each with 20 blocks. The midpoint RMSE rises in all five. Settings at a given threshold share nominal simulation. For each of the 200 frozen predictors, the entire associated block was excluded from the signed check. All 200 passed both signs. The smallest margin was 0.374 GeV. The simultaneous error budget for this retrospective sufficient-condition check is separate from the original interval error budget. It applies to the tested predictors and simulation laws.

The lower bounds on the global Pearson radius for the 180/180 and 210/210 mixtures are 0.566 and 0.693. The 0.748 bound refers to the original asymmetric cuts. Section S4.1 shows the full S4 trial-0 spectrum with both references. The paired box in the 72–84 GeV bin is 0–17.15%, admitting both 4.38% and 7.57%. All five ten-bin boxes admit both spectra.

[Signed checks](records/p0/frozen.csv) · [Moment summaries](records/p0/moments.csv) · [Widths and midpoint errors](records/scope/mass_and_midpoint.csv) · [Aligned R5](records/scope/aligned_R5.csv) · [Response assumptions](records/scope/detector_response.csv)

## 3. Occupancy stress test at mean pileup 200

These are PF mean Soft Drop mass intervals in a new standalone Geant4 sample with a CMS-inspired detector. Track grouping uses simulation information. Losses depend on the local occupancy from other collisions, with probability 1 − (1 − c)ⁿ for n nearby markers. We recompute charged subtraction, particle-flow inputs, selections and substructure for each setting. This tests sensitivity to losses within the model. It does not simulate fake tracks or experimental pattern recognition.

| Hard-track loss | Single (GeV) | Full (GeV) | Overlay (GeV) | Reduction retained | Central 95% of refit ratios | Matched-cost overlay (GeV) |
|---|---:|---:|---:|---:|---:|---:|
| None added | 14.663 | 12.348 | 12.714 | 84.20% | 65.4–100.8% | 12.078 |
| 6.91% | 15.016 | 12.474 | 12.866 | 84.61% | 64.0–106.4% | 12.281 |
| 24.07% | 16.129 | 13.323 | 13.514 | 93.19% | 77.0–114.6% | 13.090 |

The first three designs use 24,000 readouts. Retention is (single − overlay)/(single − full), using mean widths over 20 overlapping partitions. The original sample's 84.5% remains separate. The severe setting has the highest retention and the widest intervals. In the moderate setting, 25 events migrate out of the selection and none enter. On the 5,696 passing both reconstructions, mean absolute mass error increases by 0.500 GeV.

In cluster_draws.csv, rep = 0 denotes each original partition. Repetitions 1 through 10 are whole-event refits within training and evaluation roles. There are 200 refits per setting. The central ranges above describe variability of individual refits conditional on fixed event pools and the common library. They are not confidence intervals for the mean. The final column applies the historical cost model for 12,000 events with two showers or 23,224 with two overlays, including a shared pilot and using an existing library. The overlay widths are smaller than the full-pair means by 2.19%, 1.55% and 1.75% respectively.

The new production used 46,000 hard showers and 20,000 minimum-bias events. All arms used the same new minimum-bias library. Of the 20,000 baseline records, 19,502 matched the older library byte for byte. The other 498 were concentrated in one shard. All 640 hard-event shards completed. We recorded 7,222 Geant4 navigation warnings within one micrometer of the solenoid boundary. No fatal error occurred. The logs alone cannot determine a reconstruction effect. Sections S5.1 and S5.4 describe the checks and the separate small-budget study.

[Design](records/tracking_plan.md) · [Widths](records/detector/evidence/06/native/tier_8/widths.csv) · [Refit records](records/detector/evidence/06/native/tier_8/cluster_draws.csv) · [Refit summaries](records/detector/evidence/06/native/tier_8/cluster_summary.csv) · [Migration](records/detector/evidence/06/native/tier_8/response_shifts.csv) · [Matched cost](records/detector/evidence/06/native/tier_8/corrected_cost_summary.csv) · [Detector diagnostics](records/detector/evidence/06/native/tier_8/navigation.json) · [Original first eighth](records/detector/evidence/06/native/tier_1/verified_summary.csv)

## Rebuild the graphics and manuscript

With Matplotlib and NumPy, run from the repository root. Use a new output directory.

```sh
python -B followup/confirmation/graphics/letter_figures.py . rebuilt_letter
python -B followup/confirmation/records/plot_followup.py
```

The first command reads the original public tables, reconstructs the four vector figures and exports plot_data.json with source digests. For a standalone rebuild, replace the dot with followup/confirmation/graphics/plot_data.json. The second command reads the released W trials and tracking widths and creates summary.pdf, summary.svg and previews next to the script. The shaded region in panel (a) marks exclusions by pairing alone. The lower panels in (b,c) show ratios of mean widths. The error bars above show one standard deviation across the 20 partitions.

The [Letter source](paper/main_prl.tex) and [Supplement source](paper/supplement.tex) use REVTeX 4.2 and newtx. In a scratch copy of paper, run pdflatex, bibtex and two further pdflatex passes for each document. All referenced figures are included.
