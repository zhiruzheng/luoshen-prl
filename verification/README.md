# Reproduction of the seven V11.2 checks

[Full response](REVIEWER_REPLY.md) · [Numerical tables](RESULTS.md) · [Event-replay commands](REPRODUCTION.md) · [Issue](https://github.com/zhiruzheng/luoshen-prl/issues/1)

All additions on this branch are under `verification/`. The original paper, published results, programs and main branch at [fb101e7](https://github.com/zhiruzheng/luoshen-prl/tree/fb101e7dde8e9c13232e8f8deb654628190c24b2) are unchanged. The original S6 field is preserved in the release. The recalculated counts, controlled changes and new comparisons are in this directory. The revised analyses are separate from the published PDF.

## Quick check

From the repository root on this branch, use Python 3.9 or later. The first three commands need no third-party packages and do not regenerate events. Run without optimization. The optional last command requires NumPy and regenerates ordinal-based cache and random-stream identifiers.

```bash
cd verification
python -B integrity.py
python -B verify.py
python -B manuscript/audit/uid_receipt.py
```

The command `python -B verify.py 1 2 3` runs only the first three checks. Individual commands below are relative to `verification/`. The short commands verify deposited calculations. The full production and event-replay instructions in [REPRODUCTION.md](REPRODUCTION.md) require the identified restricted inputs.

| Check | Command | Principal records |
|---|---|---|
| 1. S5/S6 | `python -B verify.py 1` | [36 entries](evidence/01/verified_S56.csv), [primary endpoints](evidence/01/paired_direct.csv), [external endpoints](evidence/01/external_replay.csv), [regression](manuscript/tests/test_coverage_ledger.py) |
| 2. V6 | `python -B verify.py 2` | [Order and fallback counts](evidence/02/V6_comparison.csv), [fixed-order trials](evidence/02/v6_fixed_000.csv) |
| 3. W | `python -B verify.py 3` | [Crossed historical and regenerated inputs](evidence/03/component_full.csv), [matched comparison](evidence/03/kinematic/summary.csv), [known strata](evidence/08/pooled_controls.csv) |
| 4. Fit and inclusion | `python -B verify.py 4` | [Full trial](evidence/04/S4_trial0_full.png), [fits](evidence/04/complete_fit_summary.csv), [box assumptions](evidence/04/complete_box_summary.csv), [ID digests](evidence/04/complete_matched_ids.csv) |
| 5. Positive part | `python -B verify.py 5` | [Argument](SUPPORT.md), [signed scores](evidence/05/prospective/scores.csv), [figure values](evidence/08/figure3.csv) |
| 6. Detector | `python -B verify.py 6` | [JES](evidence/06/jet_response.csv), [constituent changes](evidence/06/PF_migration.csv), [scope of tracker check](evidence/06/native/tracking_scope.json) |
| 7. Pileup | `python -B verify.py 7` | [Caches](evidence/07/batches.csv), [keys](evidence/07/shards.csv), [splits](evidence/07/splits_by_uid_both_versions.csv), [timing](evidence/07/scheduler_crosswalk.csv), [costs](evidence/07/cost_both_versions.csv) |

The full test suite needs the scientific Python packages listed in the repository. It reads the original 19 result JSON files and their checksum record from the repository root.

~~~bash
python -B -m unittest discover -s manuscript/tests -p "test*.py" -v
~~~

### What was preserved

The [public snapshot manifest](evidence/00/pristine_manifest.csv) and [input digests](evidence/00/verified_sources.csv) identify the original artifacts. The pre-existing top-level directories outside `verification/` still reproduce the historical file tree. Run the corrected methods under `verification/manuscript/` in a separate workspace. The per-trial S5/S6 endpoints and V6 selections are reconstructions. Original logs or per-trial files that could not be located are specified in the [response](REVIEWER_REPLY.md).

This directory contains derived measurements, trial endpoints, hashes and analysis code. It omits restricted event caches, original hard events, private logs, credentials, the minimum-bias library and the unreleased paper draft. The five-event occupancy check establishes an implementation response only. Its effect on the gain in width remains open. The [trial and split checks](REPRODUCTION.md) are conditional on the recorded simulation design.

The mixture and signal comparisons answer different questions. The [equal-attempt comparison](evidence/08/attempt_summary.csv) includes failed reads and uses independent Bernoulli labels for R4. The [generation-cut controls](evidence/03/component_full.csv) hold the reference fixed. The [new common-cut comparison](evidence/08/pooled_controls.csv) includes uncertainty in the pooled generator reference and accounts for known signal quotas. The [S19 record](evidence/07/S19_threeway.csv) uses the production implementation and its original fixed reference. The [S22 comparison](evidence/07/S22_cells.csv) separates reference and target events.

The original project license applies. Generated code and text received AI assistance.
