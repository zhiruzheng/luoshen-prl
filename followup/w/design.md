# Matched W comparison and conditional exclusion experiment

This plan is fixed after the original W comparisons were published and the commenter provided four ZW seeds. The four extra ZW shards are a separate check. No new power outcomes have been inspected. This is a local design record.

## Frozen choices

At each of 180 and 210 GeV use the same generation threshold and 66–116 GeV Z window for both processes. Require the original matched-jet selection. Freeze the two published scores: exp(-0.5 ((m-peak)/14)^2) / (1+exp((tau21-0.55)/0.08)). S7 uses Soft Drop mass and 76 GeV. S10 uses ungroomed mass and 80.4 GeV. Do not select between scores or cuts after testing. B = 0.376 for comparison to the specified nominal background. The target budget is 0.04 two-sided, plus 0.01 for the original shared pooled reference interval (0.005 per tail). Analyze all methods on the same pseudo-data. Use the same held-out scales, first-readout pool and training split convention as quota_trials.csv, scale as_released. The common additional 2,000 scale rows are disjoint. K=1 and split FLCI have 8,000 training plus 24,000 evaluation reads. K=2 has 4,000 training plus 12,000 evaluation pairs. All have 32,000 selected reads after scale calibration. Retain exactly the same first 16,000 hard states across arms, with K=1 and FLCI using only first views.

For S7 retain the K=2 tensor design, clipped-eigenvalue training solve, ridge grid and nonnegative certificate. Use the corresponding single-readout least squares and single validation residual variance for K=1 with the same feature family, 65% fit split and penalties adjusted to the number of evaluation rows. For S10 keep the published single and paired additive fits. Use the single fit in split FLCI. Apply fixed 85/15 weights to the two certification strata in every arm. Use the stratum-specific variance of the weighted mean in split FLCI plus the independent simulation variance, B times the sample SD of the single residual, and the published bias-aware normal critical value. This is an approximate comparator.

Report target width, width including reference uncertainty, lower minus reference upper, upper minus reference lower, exclusion in either direction and upward exclusions. Use probability units in records. The independent null rate and injection rate are estimates of specified-reference exclusion, not coverage for the signal law. Summarize the 20 blocks separately by cut and score, with paired wins and conditional binomial intervals. No claim of discovery significance.

## Matched replay

Reproduce K=2 for all 80 original common-cut mixture cells and the corresponding 80 pure background controls, then add both baselines. Keep the old S7 sample of 12,000 drawn from 16,000 and the original S10 fixed 12,000. Use the historical seeds and verify pseudo-data and simulation digests against the published records. Historical null controls reuse backgrounds. Do not combine these with the power study.

## Fresh pseudo-data

The file power.jobs specifies 320 new shards. At each threshold and in each of 20 blocks generate 12,120 independent background events for the null, 10,290 separate background events and 1,830 independent ZW events for injection. Take the first 12,000, 10,200 and 1,800 passing rows in file order. Stop for an insufficient pool. Use 3,000 training and 9,000 certification observations. Fix 15% replacement separately in each split. Under the null, mark the same positions as a second background stratum. Use PCG64 with seed 76100000 + 1000*cut + block, independently permuting the positions within each split. Use exactly the same observations for both scores. Preserve their distinct simulation permutations and scale records. No event reuse between new target trials, cuts or hypotheses. Reuse original MC and calibrations from the corresponding block, shared between hypotheses and with the earlier comparisons. References are disjoint from pseudo-data and simulation but shared across trials for a given cut. Condition inference on the reference and report this overlap. All trials use fixed analysis choices. No adaptive stopping on outcomes.

## Additional seed check

Replay supplied seeds 1611001–1611004 / 1611501–1611504 with unchanged historical background, nominal simulation and fixed reference. Also keep any distinct regenerated choices explicit. The commenter's other pools are not assumed identical. This check uses the historical 0.05 intervals without reference uncertainty.
