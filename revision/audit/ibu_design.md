# IBU transfer test, analysis plan

This is a follow-up on previously studied samples. Freeze the recipe before computing IBU outputs. Input requirements were checked against the archived schema. This is a local analysis plan, not an independent preregistration.

## Targets and units

Primary setting is nominal closure at mean pileup 200, PF Soft Drop mass. Report PF and calorimeter reconstruction at 40, 140 and 200 in the same order, including losses. Use GeV bins with edges 0, 10, 20, 30, 40, 60, 80 and 160 for truth and reconstructed mass. Clip outlying values into the end bins. Use cached detector acceptance and keep failures in a separate response category. Report the migration probability from truth [20,30) into reconstructed [20,30) as a fixed example. No parameter tuning or new event generation.

## Cost and resampling

Use the nominal Geant4 cache after excluding the first 2,000 pilot events. R1 is the separate closure pool. Condition on the archived minimum-bias library. Use the generation-inclusive cost of 12,000 full pairs with the same pilot charge for all strategies, preselected inputs and the full precision timing ledger. Round event counts down. Compare a single view of each independent hard draw, two independent showers with independent overlays, and one shower with two independent overlays. Also tabulate one shower with two overlays on just 12,000 hard draws as a lower-cost control.

Use 2,000 conditional bootstrap replicates and PCG64 seed 20261220. Sample hard-event clusters with replacement from the common reservoir. For each draw choose one of its four crossed orientations uniformly, use it as the common first readout and retain the corresponding conditional partner for each paired design. The indices and orientations are nested across methods. A cluster contributes total weight one, irrespective of the number of readouts. Bootstrap replicates measure sensitivity to the empirical event distribution and are not new simulations. For data uncertainty draw the same 6,000 R1 events with replacement for all methods in each replicate. Also hold the entire observed R1 histogram fixed to isolate simulation variability. Use common resampling indices across views and pileup settings.

## Analysis

Fit a standard iterative Bayesian unfolding (IBU) with four iterations and the simulated particle-level histogram as initial prior. Include inefficiency through the column normalization and inverse efficiency correction. Infer shapes from reconstructed passes only. Stop on unsupported occupied bins or zero truth efficiency. Do not impute an output. No Luoshen bridge, sensitivity radius, fit selection or interval calculation enters IBU.

Primary response metric is the sum of bootstrap variances of conditional migration probabilities, including failure, weighted by the nominal truth-bin frequencies from the reservoir. Also report the full cell array and the fixed diagonal example. Primary IBU metric is RMSE of the bin-center mean relative to the corresponding R1 finite-pool truth, with resampled observations. Report signed error, sample SD, RMSE and fixed-observation results. Secondary check uses simulated mean truth mass within each bin and the continuous clipped R1 truth mean. Compare paired changes to both single and full. Monte Carlo errors refer only to the conditional resampling calculation. A reduction in response noise alone is evidence for improved response estimation. Claim a downstream advantage only to the extent supported by the unfolded errors.

## Inputs

- g4_py8_nom_32k.npz SHA-256 c8c24adb01c6643260ed39395b54d5069a3ea23c14bea49beba2b6da39be0a56
- g4_py8_r1_10k.npz SHA-256 7ab4034aab84f125240bc543c0c630dfdde643ad4adacf4ac4e944949e121a7d
- cost_full_precision.csv SHA-256 a91e15710766675d950bcf31b843825cf2f6f44c9a22607d7c4a0bfca4cfd592
