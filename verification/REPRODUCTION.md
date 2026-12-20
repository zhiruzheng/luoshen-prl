# Reproducing the Luoshen V11.2 audit

The reference is [fb101e7dde8e9c13232e8f8deb654628190c24b2](https://github.com/zhiruzheng/luoshen-prl/commit/fb101e7dde8e9c13232e8f8deb654628190c24b2). All local revisions are kept separate. We retained every available production input and output. Missing artifacts are identified in the response and the input ledger. The rebuilt tables, fresh generation and statistical stress tests have separate ledgers. The original V11.2 release and the review workspace are separate.

## What can be checked from the public branch

From the directory containing `evidence` and `manuscript`, use Python 3.9 or later. The first three commands need only the standard library. For the seven individual checks see [the index](README.md).

```text
python manuscript/audit/check_ledger.py evidence
python manuscript/audit/verify_extensions.py evidence
python manuscript/audit/verify_S56.py evidence/01
python manuscript/audit/uid_receipt.py
```

The checks recompute interval hits, selection effects and numeric summaries from the supplied ledgers. The final command also needs NumPy. It regenerates 62,000 ordinal-based identities and derived random keys from the per-shard retention masks and compares 6,000 index digests and 20,400 UID digests. A ledger establishes reproducibility of the recorded calculations. A fresh simulation is a separate experiment.

The branch containing this directory is the verification revision. The original release files outside this directory remain at the V11.2 baseline. The earlier local IDs below identify the sequence of the investigations. They are local provenance labels, not remote links. The SHA in the issue reply pins the public copy. To start from untouched inputs, check out the baseline separately.

```bash
git clone https://github.com/zhiruzheng/luoshen-prl.git inputs/original
git -C inputs/original switch --detach fb101e7dde8e9c13232e8f8deb654628190c24b2
```

## Index by question

All results refer to the same V11.2 base. The public verification commit in the issue reply is common to the seven checks. The local development IDs below identify the order of the numerical protocols. The exact commands follow in the numbered sections.

| Check | Version or protocol | Inputs and numerical output | Effect |
|---|---|---|---|
| 1 | 81f9a1c, historical step 1051 | [Event inputs](evidence/00/input_ids.csv), [36 entries](evidence/01/verified_S56.csv) | Calculate every count from endpoints, mark reconstructed records |
| 2 | Production V6 and fb101e7 sampler | [Orders and fits](evidence/02/V6_comparison.csv) | Attribute the fixed-target failure to the class split |
| 3 | 539e380, 83fe533, 8985568, 5fd4224, 51a9720 | [Generation keys](evidence/03/blocks/shards.csv), [W trials](evidence/03/blocks/W_trials.csv), [residuals](evidence/03/bridge/drift.csv) | Separate signal sensitivity, global discrepancy and the two signs of each bridge |
| 4 | fb101e7, 2e573ae, 4c7e410 | [Trial IDs](evidence/04/complete_matched_ids.csv), [paired point errors](evidence/04/complete_fit_summary.csv), [bands](evidence/04/complete_box_summary.csv) | Align IDs and show unclipped ratios, bootstrap scope and radius choice |
| 5 | 99858a8, 314c284, 5a4adc4, 2e573ae | [Residual support](evidence/05/prospective/two_sided.csv), [tilt tests](evidence/witness/confirmation/moment.csv) | Replace the rescaled curve with a paired-product bound and separate Gaussian comparison |
| 6 | 4c89955, 2e573ae, 4c7e410 | [PF shifts](evidence/06/PF_migration.csv), [instrument check](evidence/06/native/control_summary.csv) | Scope the retention result to the simulated tracker |
| 7 | Production 2986fbb, fb101e7, 4c89955, 4c7e410 | [Shards](evidence/07/shards.csv), [timing logs](evidence/07/scheduler_crosswalk.csv), [costs](evidence/07/cost_both_versions.csv) | Report cost with and without a pilot, version effects and the separate raw transport check |

## Files and versions

* [Pristine snapshot](evidence/00/pristine_manifest.csv) gives the 124 release-file checksums. [Verified inputs](evidence/00/verified_sources.csv) identifies preserved sources. [Run-2 inputs](evidence/00/input_ids.csv) and [pools](evidence/00/pool_ids.csv) include production scripts, original result JSONs and data digests. [Runtime](evidence/00/verified_sources.json) lists numerical library versions.
* [Historical extracts](manuscript/audit/receipts/README.md) identify production steps and the replacement of the paired summary. Only the numerical and timing material needed to interpret those steps is included.
* The corrected source starts from d71fb8c. Local revisions 539e380 and 83fe533 specify the independent generation and A14 extension. Revision 81f9a1c contains the historical replay. Revisions 99858a8, 314c284 and 8985568 record the separate support, frozen-tilt and radius checks. Revision 4c89955 contains the S19 factorial and detector instrumentation. The posted commit identifies the delivered analysis. These are local records of ordering. There is no external preregistration.
* The sources for S19 are also checked against [V10.1 at 2986fbb](https://github.com/zhiruzheng/luoshen-prl/commit/2986fbbb78c735148bfc59227d2a661c81c1f42c). The V10.1 and V11.2 result JSONs match. See [source hashes](evidence/07/source_identity.csv) and [function comparisons](evidence/07/production_versions.json).
* The original file timestamps, recovered commands, step logs and reconstructed event hashes address different aspects of provenance. A local time stamp or deterministic seed formula cannot prove statistical independence. Original seed states at each simulation call and all original generator records were not preserved in the recovered material.

## Layout for a full replay

Run in a new output directory. Use the untouched release in `inputs/original`, its original Git history, the restricted Run-2 production snapshot in `inputs/server`, the five merged Geant4 caches in `inputs/merged_npz`, and the first regeneration in `inputs/pool`. The production tree retains its original names under `prod_data` and `results_real_cpp_k2`. The first-pass analysis directory is `prior`. It includes the prior findings, data ledgers and readers. Only shareable portions are supplied. The follow-up source is under `manuscript`. The supplied numerical ledgers refer to the preserved baseline. The independent reproduction of each original paper row requires the historical inputs identified below. Some preparation steps require the private first-pass workspace. The quick checks consume their public outputs directly.

The examples below use Windows for the statistical analysis and a Linux environment for native simulation. Set the path variables explicitly. The examples assume that the mounted directories have already been populated with the verified files. An investigator without those restricted inputs can still run the two standard-library checks above.

```powershell
$env:LS_FIVE = (Get-Location).Path
$env:LS_BASE = Join-Path $env:LS_FIVE 'inputs'
$env:LUOS_AUDIT = $env:LS_BASE
$env:LS112_ROOT = Join-Path $env:LS_BASE 'original'
$env:LS_PRIOR = Join-Path $env:LS_FIVE 'prior'
$env:PYTHONPATH = $env:LS_PRIOR
$env:LS_SECONDARY = Join-Path $env:LS_FIVE 'secondary'
$env:LS_MB_STORE = Join-Path $env:LS_SECONDARY 'sealed'
$env:LS_LIB_STORE = $env:LS_MB_STORE
$env:LS_FRESH = Join-Path $env:LS_SECONDARY 'fresh'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:LOKY_MAX_CPU_COUNT = '3'
$base = $env:LS_BASE
$orig = $env:LS112_ROOT
git -C $orig --no-optional-locks status --porcelain
git -C $orig rev-parse HEAD
```

Maintain a separate verified installation of PYTHIA 8.310, HepMC 2.06.11, Delphes 3.5.1 and ROOT. The Linux launcher in the first pass selected that installation, the source path `DEL`, the C++ compiler `CXX` and `BASE`. In Linux, equivalent path settings for a new workspace are

```bash
export LS_FIVE="$PWD"
export BASE="$PWD/inputs" LS_BASE="$PWD/inputs" LS_PRIOR="$PWD/prior"
export LS_SECONDARY="$PWD/secondary"
export LS_FRESH_LINUX="$LS_SECONDARY/fresh"
export LD_LIBRARY_PATH="$BASE/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Use the generator, reader, libraries and annotated output fields from the first build. The original first-pass build and preparatory commands are documented separately. Rebuilding in the recovered source tree would contaminate the archive. The `sealed/INPAC` and `sealed/MB` receipts and `secondary/sealed` objects are local restricted materials. Their filenames are logical storage labels. No access or authentication code is required for the public checks.

## 1. Coverage

The historical 20-split ordinary rows use the actual replacement step. The final R5-CRN row uses the separate betting closure and schedule. The table crosswalk deliberately reuses the S5 paired endpoint rows for S6. The direct endpoint check independently counts both upper and lower failures. The common protocol in the last command is a different analysis.

```text
python manuscript/audit/gather_prior.py
python manuscript/audit/extra_records.py
python manuscript/audit/archive_search.py
python manuscript/audit/old_scan.py
python manuscript/audit/direct_counts.py --jobs 3
python manuscript/audit/replay_1051.py
python manuscript/audit/verify_S56.py
python manuscript/audit/paired_tables.py --jobs 3
```

The first pass supplies the independent [source audit](evidence/01/S56_source_audit.csv). Its underlying commands, run in the first-pass directory, are

```text
python coverage_replay.py paired
python coverage_replay.py external
python coverage_replay.py seed_check
python coverage_replay.py matched
python coverage_replay.py paired public
python coverage_replay.py public_crn public
python coverage_replay.py regen public
python reconcile.py
```

## 2. Reordered V6 fits

Run from the first-pass directory. The historical V6 sampler is loaded from the recovered production script. The released sampler supplies the shuffled comparison. Preserve the assignment order within both classes, apply the specified permutation and record the split before fitting. Reverse order is a deliberate stress control.

```text
python v6_replay.py units 0 100
python v6_replay.py fixed 0 100
python v6_replay.py refresh 0 100
python v6_replay.py shuffle 0 100
python v6_replay.py wfirst 0 12
python v6_check.py
```

Check [the eight comparisons](evidence/02/V6_comparison.csv) against the four trial files in the same directory. Selected hyperparameters and failures are reconstructed. Averages of binwise Wasserstein errors and widths of mean-mass intervals are different quantities.

## 3. Signal selection, independent cohorts and truth radii

The original and partly overlapping first re-generation use [the generator controls](evidence/03/W_generation.csv). The terminal W quarks are matched geometrically to the generator jet. A record without a W has no merged-W fraction. From the follow-up root run

```text
python manuscript/audit/cut_replay.py --version release --jobs 2
python manuscript/audit/match_w.py
python manuscript/audit/seed_overlap.py
python manuscript/audit/cut_replay.py --version release --jobs 1 --complete
python manuscript/audit/cut_replay.py --version historical --jobs 1 --complete
```

Keep the [earlier 36 cells](evidence/03/old_and_regenerated.csv) separate from the complete two-version factorial. Rows in the latter change both the source of nominal MC and the source of background. The same nominal reference must be held fixed across signal choices. Use `truth - own_ref`, `margin_own` and `exclude_own` for a regenerated reference. Columns `ref`, `margin` and `exclude` use the preserved reference.

For fresh production, copy the frozen plans, require exact order and never substitute a new random seed for a failed job. See [independent design](manuscript/audit/fresh_design.md) and [A14 extension](manuscript/audit/r2_extension.md). The statistical comparison uses 32,000 detector calls per arm and 12,000 target rows. The production inventory includes extra views, scale data, selection losses, separate reference pools and both thresholds.

```powershell
python manuscript/audit/delphes_plan.py
Copy-Item -LiteralPath manuscript/audit/r2.jobs -Destination evidence/plans/r2.jobs
```

In Linux, build and run the unmodified nominal branches. The recovery sequence recorded below concerns one shard with intermittent read failures. Normally run the ordinary producer once. It checks completed shard hashes on restart. To reproduce the split execution from scratch, run indices 0–421 and 423–759 through the ordinary producer, then supply 422 through the isolated readers.

```bash
bash manuscript/audit/skim_build.sh
bash manuscript/audit/run_delphes.sh independent 3 0 422
bash manuscript/audit/run_delphes.sh independent 3 423 760
bash manuscript/audit/run_delphes.sh r2 1
bash manuscript/audit/retry_view.sh
bash manuscript/audit/retry_view.sh --verify
```

The production invocation was initially `run_delphes.sh independent 3`. Two failed runs, including an isolated `independent 1 422 423`, left no accepted result for the affected shard. A seekable-file control compared the full generator output to a new FIFO stream. Both gave SHA-256 `bff321ad3c31875238f2b14396accedf45508bbba30b67091e8cbec6f722e38e`. The two isolated detector passes used the same 3,000 generator events, 12000423 for PYTHIA and 22000423 and 32000423 for Delphes. Some read attempts exited after three events. One nominal verification of each view completed, using `retry_view.sh --verify --profile` to finish the second verification with the same filenames as the short format check. The recovery retains the first complete output per view. A separate check compares all 18 stored fields per event for each view. The cause of the intermittent failures is unresolved. The diagnostic retries and reader startup attempts are excluded from the production row count. Their exact total detector work is unavailable. For sensitivity omit the entire block with index 11 and re-form the pooled reference.

```text
python manuscript/audit/fresh_runs.py
python manuscript/audit/r2_runs.py
python manuscript/audit/fresh_summary.py
python manuscript/audit/acceptance.py
python manuscript/audit/omit_block.py
python manuscript/audit/radius_holdout.py
```

See the [additional radius test](manuscript/audit/radius_design.md). The auxiliary lower bounds test the discrepancy assumptions using blocks 12–19. A lower bound below a chosen radius cannot certify adequacy.

### Independent repetition at the original ZW settings

Local revision 5fd4224 records the [separate 210 GeV default-window comparison](manuscript/audit/radius_default_design.md). Reproduce the preceding test and the confirmation sample from section 5 before running the statistical check. The same background generator events have two roles with different readout requirements. The frozen function is verified against all prior prediction hashes.

```powershell
Copy-Item -LiteralPath manuscript/audit/radius_default.jobs -Destination evidence/plans/radius_default.jobs
Copy-Item -LiteralPath manuscript/audit/bridge_check.jobs -Destination evidence/plans/bridge_check.jobs
```

```bash
bash manuscript/audit/run_delphes.sh radius_default 1 0 5
bash manuscript/audit/run_delphes.sh radius_default 2 5 12
```

```text
python manuscript/audit/radius_default.py
python manuscript/audit/plot_blocks.py
```

### Test of frozen predictors

Revision 51a9720 records the [additional design](manuscript/audit/bridge_check_design.md). This experiment was specified after the preceding full-state discrepancy results and has separate seeds. Run the historical version before the public version. The original 10000 + 137 t mass permutation schedule is reinstated in memory. All 80 coefficient digests must agree. The two endpoint algorithms have separate records. The new observations are used only in the validation step.

```bash
bash manuscript/audit/bridge_sample.sh 1 0 52
```

```text
python -u manuscript/audit/bridge_replay.py --history
python -u manuscript/audit/bridge_replay.py
python -u manuscript/audit/bridge_check.py
```

The statistical driver expects this new sample in `compute/residual_sample/bridge_check`. The nominal training sample for the signed function comes from the original production archive. See the [two code versions](evidence/03/bridge/fit.csv) and the [evaluation keys](evidence/03/bridge/validation_shards.csv). There is no automatic extrapolation from the fixed predictors to a newly chosen observable.

## 4. Spectra, fit accuracy and bootstrap scope

All comparisons name the simulation and observed index orders. S4 uses the main mixture, S14 the historical fixed mixture, S14P the same set after permutation. The grouped two-view controls assign identical simulation multiplicities to the two views. The 100-bootstrap branch has its own seed and separate input hashes.

```text
python manuscript/audit/refit_main.py
python manuscript/audit/matched_cert.py
python manuscript/audit/matched_refits.py
python manuscript/audit/refit_tuned.py --workers 2
python manuscript/audit/baseline_systematics.py
python manuscript/audit/spectra.py
python manuscript/audit/fixed_reorder.py main
python manuscript/audit/refit_tuned.py --permuted --workers 1
python manuscript/audit/spectra.py complete
python manuscript/audit/refit_modern.py
python manuscript/audit/b5_replay.py
python manuscript/audit/b5_metric.py
python manuscript/audit/bin_widths.py complete
python manuscript/audit/figures_followup.py
python manuscript/audit/plot_mechanism.py
```

After memory interruptions, the commands `python -u manuscript/audit/matched_refits.py S14P`, `python -u manuscript/audit/baseline_systematics.py S14P`, `python -u manuscript/audit/refit_tuned.py --permuted --workers 1` and `python -u manuscript/audit/b5_replay.py` resumed from complete fits. Serial V7 fitting checks source, trial and variant before reusing a complete fit. No ranks or outcomes are criteria for restarting. A bootstrap is independent of another trial's fit conditional on inputs and the specified implementation. It need not use disjoint events.

The production of the last five resamples of S4 trial 4 and batches 0–7 for the minus-sign second B5 tilt was split off using `python -u manuscript/audit/complete_tail.py modern` and `python -u manuscript/audit/complete_tail.py b5`. On Windows these optional helpers use psutil for lower process priority. Running the sequential commands alone suffices. Both schedules use the same keyed workers, event IDs, seeds and aggregate only once. The separate R4-only replay has [101 predictions](evidence/04/B5/refits_r4.csv) and [14 checked quantities](evidence/04/B5/comparison_r4.csv).

The historical flow histograms start at zero and have an open last bin. Their support sums can be below one. An initial unit-sum assertion stopped the aggregation after the 80 S4 jobs were saved. We preserved all outputs and reran only the aggregation via `python -u manuscript/audit/refit_modern.py`. The new check records [all included fractions](evidence/04/S4_histogram_mass.csv) and compares the original band convention with two alternatives. It changes no fits. The [trial-by-trial table](evidence/04/S4_support_conventions.csv) includes all 45 comparisons.

## 5. Positive-part inequality and frozen composition test

Run the regression tests and the additional bound experiment. The latter uses a joint error allocation over 16 residual-support statements. It excludes uncertainty in the observed-data mean. The composition experiment uses a separate calibration protocol.

```text
python -m unittest discover -s manuscript/tests -p "test*.py" -v
python manuscript/audit/paired_envelope.py
python manuscript/audit/support_followup.py development
python manuscript/audit/support_followup.py prospective
python manuscript/audit/witness_blocks.py fit
python manuscript/audit/witness_blocks.py 180 210
python manuscript/audit/tilt_receipts.py
python manuscript/audit/plot_tilts.py
```

See [support design](manuscript/audit/support_design.md), [paired proof](SUPPORT.md) and [frozen-tilt design](manuscript/audit/witness_design.md). First-pass `python core_tests.py witness extended` supplies the original fit check. The exploratory 12-statement analysis has a different multiplicity allocation.

### Independent two-sample test

After the first weighted-critic check, revision 5a4adc4 froze an additional [60-shard design](manuscript/audit/direct_discrimination.md). The independent events are used for two purposes. A fixed bounded-moment check tests the discrepancy threshold. A distinct-event rejection sample tests the response signal at the experimental sample size. The new simultaneous error allocation covers the twelve prespecified statements in that design. The second check has a different population of events from the first. Each result retains its own confidence construction.

```powershell
Copy-Item -LiteralPath manuscript/audit/confirmation.jobs -Destination evidence/plans/confirmation.jobs
```

```bash
bash manuscript/audit/run_delphes.sh confirmation 1 0 32
bash manuscript/audit/run_delphes.sh confirmation 3 32 60
```

The reader exited during shards 21 and 57 of this additional sample. Repeating the same commands verifies existing files and completes missing shards. For the recorded restart, the missing ranges used `confirmation 1 21 22`, `confirmation 1 23 32` and `confirmation 1 57 58`. We required two complete equal outputs at each affected key. The check commands below compare the generator stream, card digests, the retained arrays and their shapes. A first verification attempt also exited for each affected shard. All complete checks used the original seeds. The count of 360,000 detector calls describes the accepted production, excluding failed starts and these verification reads.

```bash
bash manuscript/audit/check_readout.sh confirmation 21
bash manuscript/audit/check_readout.sh confirmation 57
```

```text
python manuscript/audit/confirm_discrimination.py
python manuscript/audit/tilt_readout.py
python manuscript/audit/plot_verified.py
```

The auxiliary comparison in the updated Figure 1(b) uses both assignments of the readouts. It was added for interpretation after inspecting the prespecified tests. The permutation decision and the error allocation are unchanged. [Readout check 21](evidence/witness/rechecks/f21_180_sim_00.json) · [Readout check 57](evidence/witness/rechecks/f57_180_sim_00.json).

## 6. Detector interventions

The earlier JES and direct groomed mass results use `python detector.py` and `python controls.py archive zw210 zw210w zw180 zw180w fresh hard` in the first-pass directory. A separate analysis appends reconstruction branches to the original Delphes card. The new branches scale PF inputs before jet clustering. Require that unvaried arrays match previous nominal outputs.

```bash
bash manuscript/audit/run_delphes.sh variation 2
```

```text
python manuscript/audit/pf_check.py
```

For the native controls build the executable and recreate the preliminary truth checks in section 7 first. The underlying Linux commands are

```bash
bash manuscript/audit/run_detector.sh validate
bash manuscript/audit/run_detector.sh archive
```

```text
python manuscript/audit/control_views.py
python manuscript/audit/compare_stock.py
```

The launcher `bash manuscript/audit/native_controls.sh 6 2` ran these two checks. A local `compute/defer_benchmark` flag omits the later production-speed estimate. Use the two commands above to replay exactly the included stages. The first pilot comparison identified an earlier file format. We matched the named fields, including the different order of shower two and the zero-pileup shift. The pilot archive lacks 42 columns for JES copies at positive pileup. The corrected run requires the expected schema difference explicitly. The production executable and input records were unchanged.

The [native instrumentation check](evidence/06/native/control_check.json) uses 200 minimum-bias events, the recovered pilot hard events and local stock-versus-instrumented comparisons. Its [scope record](evidence/06/native/tracking_scope.json) has no width estimate. The larger study protocol in the source is a design only. The earlier whole-event PF-to-Calo replacement is a separate diagnostic. [Historical input transport](evidence/06/native/historical_stock_run.json) uses three range cuts on the same 20 original events and seven regenerated hard-event subsets with the recovered library.

## 7. S19, S22 and cost accounting

The original first-pass commands that create the two V11.2 replay directories are

```powershell
python -u "$orig/experiments/run_independent_qcd_ref_exclusion.py" --merged-dir "$base/merged_npz" --out-dir "$base/replay22" --workers 2 --chunk-size 20 --n-trials 100
python -u s19.py 3
python g4_check.py
python g4_check.py 19
```

The following follow-up steps stream the recovered raw tables, check the caches and reconstruct generator, shower and overlay identifiers. Use a full checkout with the V10.1 ancestor available. `git show` reads the earlier version into a separate build tree. The release checkout stays fixed.

```text
python manuscript/audit/stage_b_evidence.py
python manuscript/audit/verify_library.py
python manuscript/audit/verify_inputs.py
python manuscript/audit/split_lineage.py
python manuscript/audit/uid_receipt.py build
python manuscript/audit/stage_b_cost.py
python manuscript/audit/aggregate_stage_b.py
python manuscript/audit/replay_history.py 2
python manuscript/audit/aggregate_stage_b.py fitted
python manuscript/audit/grid_factorial.py 2
python manuscript/audit/fold_controls.py
python manuscript/audit/variance_rank.py
python manuscript/audit/retention.py
python manuscript/audit/plot_retention.py
```

The A–D factorial uses the same trial data and changes the multiplier candidates and integer budgets one at a time. Tables S19 and S22 use different reference contracts. The auxiliary two-fold controls are separate from the 100 repeated splits. See [S19 folds](evidence/07/S19_auxiliary_folds.csv) and [S22 folds](evidence/07/S22_auxiliary_folds.csv).

The compact [ordinal masks](evidence/07/ordinal_masks.csv) encode which raw events enter each cache. For raw ordinal i, bit i in the little-endian packed mask indicates retention. The identifier is batch × 1,000,000 + shard × 1,000 + i. The shard row gives the generator seed, detector base, transport count and offsets. Shower j uses the pre-hash index 2i + j. The tracker adds 0x1111 to that index before hashing. For the three positive pileup levels in increasing order, overlay j uses 17i + 3k + j, where k starts at zero. The [UID verifier](manuscript/audit/uid_receipt.py) rebuilds these identifiers and compares hashes for every shard and split. The [overlay analysis](evidence/07/overlay_reuse.csv) reconstructs draws with the local C++ standard library. The masks reconstruct ordinal identity. The stored columns cannot establish the original particle sequence or prove independent sampling.

The second archive contains the complete 20,000-record minimum-bias library and limited hard-scatter source records. The two sets of event-generation checks use separate outputs for GeV and MeV declarations. See [the native build manifest](evidence/00/native_sources.csv), with upstream data identifiers. The native build uses [Geant4 11.2.0](https://geant4.web.cern.ch/download/11.2.0.html). The two-word convention is checked against [the CLHEP engine](https://raw.githubusercontent.com/Geant4/geant4/v11.2.0/source/externals/clhep/src/MixMaxRng.cc#L217-L240) and [the Geant4-bundled random driver](https://raw.githubusercontent.com/Geant4/geant4/v11.2.0/source/externals/clhep/src/Random.cc#L226-L229). For the threshold test we use the stated conditional expectation directly. For separate moment limits the range correction follows [Maurer and Pontil, Theorem 4](https://arxiv.org/pdf/0907.3740#page=2).

For a fresh build, fetch the upstream packages into the separate build workspace or reuse the byte-verified downloads. In the analysis shell run

```text
python manuscript/audit/dependencies.py
python manuscript/audit/dependencies.py emlow
python manuscript/audit/unpack_g4.py data
python manuscript/audit/g4_jobs.py
```

In Linux the unmodified program and the instrumented program have distinct output names. The two programs use the same geometry and physics configuration. The initial tracking-independent truth comparison and explicit MeV test need their own intermediate binaries.

```bash
bash manuscript/audit/build_exact.sh
bash manuscript/audit/build_exact.sh occupancy
bash manuscript/audit/build_exact.sh transport
bash manuscript/audit/draw_keys.sh
bash manuscript/audit/check_generator.sh
bash manuscript/audit/regen_truth.sh 1
bash manuscript/audit/mev_check.sh
bash manuscript/audit/regen_mev.sh 1
```

```text
python manuscript/audit/verify_truth.py
python manuscript/audit/regenerate_mev.py compare
python manuscript/audit/sequence_check.py
python manuscript/audit/native_sources.py
python manuscript/audit/small_arm_check.py
```

These checks require the native build and inputs. The provenance records for [shards](evidence/07/shards.csv), [jobs](evidence/07/scheduler_crosswalk.csv), [minbias](evidence/07/minbias.csv), [costs](evidence/07/cost_both_versions.csv) and [splits](evidence/07/splits_by_uid_both_versions.csv) allow identification before an event replay. The raw archive and the per-event UID crosswalk remain restricted.

## 8. Additional author checks and integrated results

For a public run without private inputs, the commands `python -B verify.py 1` through `python -B verify.py 7` recompute the linked summaries in order. `python -B verify.py` runs all seven. The separate UID receipt requires NumPy. To avoid publishing individual minimum-bias event records, the public verifier checks the 40 segment receipts and the library inventory total. The author-side check additionally counted the rows of the unshared event index. Machine-specific directory defaults in the public drivers have been replaced by relative input paths. Set the environment variables below for a full replay.

These are follow-up analyses of the same stored inputs. The observed differences prompted the new checks. No new event generation underlies this section. The trial-level results do not turn the overlapping splits into independent experiments.

### Offline numerical checks

Use the [S2 trials](evidence/08/S2_trials.csv), [original numerical extracts](evidence/08/original_table_values.csv), [attempt log](evidence/08/attempt_trials.csv), [quota endpoints](evidence/08/quota_trials.csv), [frontier endpoints](evidence/08/frontier_endpoints.csv) and [stage comparisons](evidence/08/stage_totals.csv). Entry numbers within `original_table_values.csv` start at zero, counting the table rows that contain alignment separators, including column headers. The table parser excludes row labels. All commands are relative to the directory containing `evidence/`.

```text
python manuscript/audit/second_tables.py --check
python manuscript/audit/second_counts.py --check
python manuscript/audit/second_gaussian.py --check
python pooled_controls.py --check
```

The author-side typesetting checks covered S1–S12, S14, S15 and S17, all 285 Pearson values of S13, both panels of S18, S16, S19, S21 and S22. S20 and S23 are qualitative. Raw clock logs for the first two production-cost inputs of S8 were unavailable. Its analysis timings aggregate the five archived settings, taking the cold-start trial for the main neural baseline. The tabulation of 200 S2 values was independently rebuilt from the preserved driver and production pools in the replay below. The public package provides numerical records, updated plots and the analysis programs. It omits the draft manuscript and its typeset-text testing utilities.

### Rebuild with the identified inputs

In a new analysis workspace, first follow sections 1–7. Copy the derived public table inputs in evidence/08 into that workspace before using this list. The figure scripts write to manuscript/paper/figures under that output tree. Provide the preserved release at `inputs/original` and historical production functions at `inputs/server`. Do not run regeneration commands in an unpacked evidence directory intended for comparison. The S2 calculation checks the hash of the production driver and calls its point-estimation function only. The original per-fit output was unavailable. Eight trials in each of five settings yield 200 recorded point fits. The two IDs in each row hash the first 32,000 nominal indices as little-endian int64 and the observed 12,000-by-six array as little-endian float64 in row-major order.

```text
python -B -u manuscript/audit/submission_replay_s2.py --jobs 3
python manuscript/audit/second_scope.py
python manuscript/audit/second_gaussian.py
python manuscript/audit/second_projection.py
python manuscript/audit/second_attempts.py
python manuscript/audit/second_quota.py
python manuscript/audit/second_s19.py
python manuscript/audit/second_frontier.py
python manuscript/audit/second_kl_history.py
python manuscript/audit/second_tables.py
python manuscript/audit/second_counts.py
python -c "from pathlib import Path; Path('manuscript/paper/figures').mkdir(parents=True,exist_ok=True)"
python manuscript/audit/submission_figures.py
python manuscript/audit/submission_supp.py
python manuscript/audit/submission_controls.py
python pooled_controls.py
```

* The [matched spectra](evidence/08/projection.csv) use the separately generated [60 shards](evidence/witness/confirmation/new_shards.csv). The fine-bin reconstruction uses the same particles and readouts on both sides of a comparison. The leave-one-event-out version removes the self term. The [per-bin sufficient statistics](evidence/08/projection_1GeV_cells.csv) and [delete-shard contrasts](evidence/08/projection_drop_shard.csv) reconstruct the full-sample shifts and jackknife uncertainty. See the [projection design](manuscript/audit/projected_design.md).
* The [attempt comparison](evidence/08/attempt_summary.csv) draws from the previously generated unfiltered samples, including missed reads. The [design](manuscript/audit/attempt_design.md) sets the single and paired budgets and the Bernoulli mixture. In development we tried an invalid-pair negative control by permuting second views across particle events. A guard rejected an empty interval. For the actual single-arm isolation test we dispatched the entire single calculation with the second array absent and verified equality in every comparison. No invalid pair enters the reported analysis.
* The [fixed-quota study](evidence/08/quota_W.csv) instead assumes that the mixture labels and 15% proportion are known by design. The [score receipts](evidence/08/quota_scores.csv) identify both sides for 1,120 intervals. [Pooled comparisons](evidence/08/pooled_controls.csv) show the resulting 12 cells of Fig. 4(b). The target width and the contrast width have different definitions. [S19 sensitivity](evidence/08/S19_quota_summary.csv) uses the historical fixed generator reference. S22 has separate binomial counts in the two folds.
* [Radius cross-checks](evidence/08/frontier_counts.csv) use five displayed lower-radius points for the joint null checks and eight radii for the [width series](evidence/08/frontier_width.csv). The [auxiliary KL comparison](evidence/08/frontier_KL_matrix.csv) crosses tuning and evaluation choices. Only the half-square rule in both places reproduces the archived widths and counts. This is numerical reconstruction. The runtime proof of that choice is missing.
* The [pilot comparison](evidence/08/pilot_order.csv) distinguishes ranking within detector and pileup from ranking across pileup. The [cost comparison](evidence/08/cost_comparison.csv) keeps the production analysis separate from fb101e7. The [interaction inputs](evidence/08/interaction_cells.csv) are a byte-for-byte copy of the release file, verified against its [hash](evidence/08/public_files.csv).
* The [Gaussian calculations](evidence/08/gaussian_bounds.csv) use calibrated component scales only. They do not identify a collider information bound. [Figure 3 values](evidence/08/figure3.csv) keep those lower bounds separate from the residual-only upper bounds.

The exact starting points for the extra designs were local revisions 0d80c47, 6595516 and ba352f5. Local revision 8fe8488 records the subsequent analysis. The issue reply identifies the public verification commit. Intermediate IDs document chronology only.
