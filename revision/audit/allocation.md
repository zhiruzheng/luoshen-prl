# Simulation allocation in collider unfolding

The Letter and supplement share one bibliography and one figure directory. From the paper directory, build each document with pdfLaTeX, BibTeX and two more pdfLaTeX passes. The supplied sources use REVTeX 4.2, newtx and microtype.

## Reproduce the revised panels and numerical tables

The input files come from [the verification release](https://github.com/zhiruzheng/luoshen-prl/tree/f8c73a83cd9c3023f3406ca1fb04f296c157588c). The input manifest records SHA-256 hashes. The shared inputs are in the repository root. Run from the revision directory with Python 3, NumPy and Matplotlib.

```
python audit/allocation_results.py .. rebuilt
```

The same command accepts the root of a full checkout of the linked commit in place of `..`. Run with normal Python assertions enabled. No detector simulation is needed. The script rebuilds Fig. 1, Fig. 4 and the trial shown with Table S4. It also produces the following tables.

| File | Measurement |
|---|---|
| mass_centers.csv | Width, inclusion and midpoint errors in the five attempted-call designs, the S5 replays and the aligned comparison. The reference for the attempted-call results is each block's observed sample truth mean. |
| profile_fits.csv | Archived R5 fitted means summarized by bias, SD, RMSE, width and hits. These methods have different trial counts. |
| qcd_widths.csv | S19 nominal PF results from two-sided endpoints. All gains are ratios of mean widths. Retention divides the overlay gain by the full gain. |
| response_widths.csv | S5.3 of the supplement. Compare single and full within a row. The two scales use the nominal and shifted calorimeter responses at alpha 0.05. |
| costs.csv | Preselected hard-event cost accounting at pileup 200. A fresh pilot is included in with_pilot_h. The same precomputed pileup library serves both designs. |

For the main equal-time comparison, the S19 production record uses pf, mu 200, R1, mean_mSD and pu_eqtot. Detector-only time matching is a separate design. Profile fits and interval centers are separate statistics. The script reconstructs interval centers from replayed endpoints. It does not attribute those centers to the original profile fits.

The files under expected contain the numerical outputs for comparison. Figure rasterization can depend on the installed fonts and Matplotlib version.
