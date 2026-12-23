# Optimizing Detector Simulation for Unfolding Collider Data

[Letter](followup/cms-unfolding/Letter.pdf) · [Supplemental Material](followup/cms-unfolding/Supplemental_Material.pdf) · [Source and figures](followup/cms-unfolding/source) · [Analysis records and checksums](https://github.com/zhiruzheng/luoshen-prl/releases/tag/prl-cms-unfolding)

When detector fluctuations change the leading jet, fitting a reconstructed observable can attenuate a genuine signal. We study the use of independent detector simulations of the same collision to estimate persistent errors and to recover the change in a particle-level mean. We then compare the value of another collision, a new shower and a new pileup overlay.

## Reading the results

- Figures 1 and 2 compare interval widths, midpoint errors and background exclusions in simulated boosted Z + jets events. The independent reference is shared across the 32 signal blocks.
- Figure 3 combines a controlled signal shift in simulation with a measurement of jet substructure in CMS Open Data. Known-truth errors refer to simulation. The data comparison measures a difference between selected samples.
- Figures 4 and 5 study the shower and pileup contributions to uncertainty. The overlay multiplicity depends on the variance components and local reconstruction price.
- Figure 6 compares paired fitting and independent calibration. Section S9.9 reports sensitivity to jet energy scale, resolution, pileup and tagging variations using public CMS 2016 corrections.
- Figure 7 gives the penalty scan at 15% WZ injection. The error of the corrected point estimate and the performance of the interval are evaluated separately.

## Verification

Download [Analysis_Records.zip](https://github.com/zhiruzheng/luoshen-prl/releases/download/prl-cms-unfolding/Analysis_Records.zip) and [SHA256SUMS.txt](https://github.com/zhiruzheng/luoshen-prl/releases/download/prl-cms-unfolding/SHA256SUMS.txt) from the same release. Run the checks below in a POSIX shell with Python and the packages listed in the archive. The main check reads the archived values. The second check tests fit allocation, calibration and the response contributions. No cluster access is needed for either.

~~~sh
grep '  Analysis_Records.zip$' SHA256SUMS.txt | sha256sum -c -
unzip -q Analysis_Records.zip -d records
cd records
python -B check_release.py
export CMSBIG="$PWD" PYTHONPATH="$PWD/CMS_CMSSW_256"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd design
python -B verify_design.py
~~~

The archive includes input identifiers, grouped results, numerical inputs, code and production templates. See the two README files in the archive for commands and sample definitions. The penalty scan uses CMS_PRL_validation/results/w_response.csv. The size of the known signal shift is defined in the Supplemental Material. Local raw detector output and conditions caches are excluded.

[Check outputs](followup/cms-unfolding/validation.txt) · [Benchmark controls](followup/measurement/README.md) · [Original verification](verification/README.md) · [CMS SingleMuon record](https://opendata.cern.ch/record/30530) · [CMS correction tables](https://opendata.cern.ch/record/12508)

This is an independent study using CMS Open Data. It has not been reviewed by the CMS Collaboration.

## Typesetting

In followup/cms-unfolding/source use a TeX installation with REVTeX 4.2, newtx, booktabs and the standard LaTeX packages. Run the following commands for each of main_prl and supplement.

~~~sh
for name in main_prl supplement
do
  pdflatex -halt-on-error "$name.tex"
  bibtex "$name"
  pdflatex -halt-on-error "$name.tex"
  pdflatex -halt-on-error "$name.tex"
done
~~~