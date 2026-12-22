# Optimizing Detector Simulation for Unfolding Collider Data

[Letter](followup/measurement/paper/main_prl.pdf) · [Supplemental Material](followup/measurement/paper/supplement.pdf) · [LaTeX and figures](followup/measurement/paper) · [Analysis and reproduction instructions](followup/measurement/README.md)

The [public measurement records](followup/measurement/records) accompany the two manuscripts. The [crossed shower and pileup predictions](verification/evidence/08/interaction_cells.csv) and [retention estimates](verification/evidence/07/pilot_retention.csv) give the inputs to Secs. S5.3 and S6.1.

Run the public check from the repository root with NumPy, SciPy and pandas.

    python -B followup/measurement/verify.py

## Related analyses

[Matched-cost Bayesian unfolding](revision/README.md) · [Verification records](verification/README.md) · [Original study](https://github.com/zhiruzheng/luoshen-prl/tree/fb101e7dde8e9c13232e8f8deb654628190c24b2/paper)

## W sensitivity follow-up

[Trial records, commands and full comparison](followup/w/README.md) · [Matched replay](followup/w/results/matched_summary.csv) · [New pseudo-data](followup/w/results/power_summary.csv) · [Baseline tracker stability](followup/w/results/baseline_summary.csv)

The follow-up compares equal-budget single, paired and split FLCI intervals for fixed W scores. For the Soft Drop score at 210 GeV, 14 of 20 paired intervals on new targets exclude the specified reference, compared with 7 single and 7 split FLCI intervals. Table S25 gives both scores and thresholds. The pileup retention headline applies to the original simulation-assisted tracker. The [prior draft](https://github.com/zhiruzheng/luoshen-prl/tree/e04b20826d64a18c0139019d95ea04d0f8e534d7) remains available.

## What changes when we reuse a shower?

At mean pileup 200 in our standalone Geant4 simulation, redrawing only pileup retained 84.5% of the reduction in interval width for mean Soft Drop mass with particle flow and 81.5% with calorimetry alone. These comparisons fixed the number of readouts. The [24-setting cost comparison](revision/expected/s19_comparison.csv) separately tests what happens when the saved time buys additional hard events.

In a four-iteration Bayesian unfolding study at the same estimated cost as single readouts, two pileup overlays per shower reduced the weighted response-matrix variance by 22.4% for particle flow at pileup 200. With the observed histogram held fixed, the standard deviation of the unfolded binned mean decreased by 14.3%. Resampling 6,000 observations as well reduced RMSE by 1.8%. These are conditional bootstrap comparisons on existing simulated samples.

[Analysis plan](revision/audit/ibu_design.md) · [Budget](revision/ibu/budget.csv) · [Results](revision/ibu/summary.csv) · [Paired comparisons](revision/ibu/comparisons.csv) · [Figure S7](revision/paper/figures/figS7.png)

## Check the numbers

From the repository root, with Python, NumPy and Matplotlib installed, run

```bash
python revision/verify_revision.py
```

The check reads the supplied aggregate draws, verifies the file hashes and rebuilds the summary tables and panels in a temporary directory. The original event caches and worker logs are restricted. The [reproduction instructions](revision/README.md) include the event-level replay commands for authorized users.

[Original repository guide](https://github.com/zhiruzheng/luoshen-prl/blob/fb101e7dde8e9c13232e8f8deb654628190c24b2/README.md) · [Issue #1](https://github.com/zhiruzheng/luoshen-prl/issues/1)
