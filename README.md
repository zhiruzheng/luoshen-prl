# Optimizing Detector Simulation for Unfolding Collider Data

[Letter](followup/tagged-precision/Letter.pdf) · [Supplemental Material](followup/tagged-precision/Supplemental_Material.pdf) · [LaTeX and vector figures](followup/tagged-precision/source) · [Release and input records](https://github.com/zhiruzheng/luoshen-prl/releases/tag/prl-tagged-precision)

The leading jet can change identity between independent detector simulations of one collision. A fit can consequently downweight features that carry a genuine signal. This study examines how repeated detector simulation affects the recovery of that signal, confidence intervals for unfolded means and the allocation of computing time.

## Reading the comparisons

- **Jet mass.** Figure 1 compares interval widths for five settings at 32,000 attempted detector calls. The uncertainty of a mean and the error of its point estimate are reported separately.
- **W signal.** Figures 2 and 7 compare signal recovery and background exclusion. Section S8.6 reports a separate study in which each block is held out while the penalty is chosen using the others. The 2,048 conditional background resamples apply to the original fitting procedures.
- **Collision data.** Figure 3 distinguishes reconstructed jet structure measured in CMS Open Data from known shifts in simulation. Figure 6 separates fitting and calibration. Figure S7 and Sec. S9.10 compare the tagged mean in four designs. Independent calibration reduces the statistical spread of a paired fit. The smallest joint statistical spread for this mean occurs with single simulations throughout. Known-truth RMSE is evaluated in simulation only.
- **Computing cost.** Figures 4 and 5 distinguish repeating a full detector simulation from changing the pileup overlay. The eight-overlay study uses standalone Geant4. The Run-2 software timing and downstream repetition test are in Sec. S9.6.

## Verification

Download [Analysis_Records.zip](https://github.com/zhiruzheng/luoshen-prl/releases/download/prl-tagged-precision/Analysis_Records.zip) and [SHA256SUMS.txt](https://github.com/zhiruzheng/luoshen-prl/releases/download/prl-tagged-precision/SHA256SUMS.txt) to the same directory. The numerical checks work on the archived files without access to a detector production site. The following commands use a POSIX shell and Python with the dependencies specified in the archive.

~~~sh
grep '  Analysis_Records.zip$' SHA256SUMS.txt | sha256sum -c -
unzip -q Analysis_Records.zip -d records
cd records
python -B check_release.py
python -B precision/verify.py
export CMSBIG="$PWD" PYTHONPATH="$PWD/CMS_CMSSW_256"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd design
python -B verify_design.py
~~~

See [check outputs](followup/tagged-precision/validation.txt) and the README files in the top level, design and precision directories of the archive. The package includes derived probe records, simulation identifiers, per-block results, input settings and scripts. Raw detector production and local conditions caches are excluded.

| Result | Input or output path in the archive |
|---|---|
| Main width comparison | benchmarks/attempt_trials.csv |
| Block-level fit and penalty scan | CMS_PRL_validation/results/w_response.csv |
| Held-out validation | precision/results/w_blocks.csv |
| Primary background resamples | controls/null_2048.csv |
| Tagged estimate and partial error budget | precision/results/precision.csv |
| Selected simulation truth | precision/results/truth_trials.csv.gz |
| Sensitivity at matched budget | precision/results/probe_resolution.csv |
| Direct overlay experiment | CMS_PRL_validation/results/direct_cost.csv |

## Manuscript

From the [source directory](followup/tagged-precision/source), compile with REVTeX 4.2 and the newtx fonts. The two manuscripts also include the resolved bibliography files.

~~~sh
for name in main_prl supplement
do
  pdflatex -halt-on-error "$name.tex"
  bibtex "$name"
  pdflatex -halt-on-error "$name.tex"
  pdflatex -halt-on-error "$name.tex"
done
~~~

[CMS SingleMuon data](https://opendata.cern.ch/record/30530) · [CMS corrections](https://opendata.cern.ch/record/12508) · [Benchmark records](followup/measurement/README.md) · [Verification archive](verification/README.md)

This independent analysis uses CMS Open Data and has not been reviewed by the CMS Collaboration.