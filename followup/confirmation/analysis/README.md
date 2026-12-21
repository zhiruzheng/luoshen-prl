# Analysis paths and inputs

For the public, event-free calculation, run `python -B records/check_records.py` in the parent directory. These additional programs document the fits that produced the records. The entire analysis requires restricted events. All paths below are relative to a **scratch copy** of this analysis directory so that the released tables stay immutable.

## Confirmation at 210 GeV

Set `LS_SHIP` to the absolute root of this repository. The independent generator and detector seeds, process, threshold and Z window are in [confirmation32.jobs](confirmation32.jobs). The only portability edit to jobs.py is the lookup of the repository through LS_SHIP. The public [W comparison implementation](../../w/w_compare.py) is checked by SHA-256. With Python, NumPy, SciPy, scikit-learn and threadpoolctl installed, use

```sh
python -B jobs.py
python -B confirm.py
python -B w_validation.py
```

The first command checks the job list and seed separation without events. The other two read private/confirm32 with a .json receipt and .npz array for each of the 640 shard names. They fit and evaluate each comparison, repeat the calculation in a second directory and compare the five primary tables byte for byte. They also compute the per-block truth means and leave-one-block results. The common reference is taken from the original verification records. The W study uses 32,000 **selected** nominal reads per design after a common 2,000-event calibration. The broader production includes the second readout used for nominal selection. Completed shards contain 1,927,680 generated events and 3,079,680 detector calls, excluding partial failures and the separate replay.

## Frozen mass predictors

For the private replay set LS_FRESH to the regenerated event store and LS_FIVE to the analysis root with the original verification evidence and job plans. Set LS_BASE to the input tree containing original/src and original/experiments. Put verification/manuscript/audit and verification/manuscript/src on PYTHONPATH. Run `python -B p0.py` for the frozen-predictor check. Run `python -B scope.py` for the matched public comparators. The error budget in p0.py is separate from the intervals. Reuse of blocks across predictors is accounted for in the simultaneous check.

## Occupancy and matched cost

Use the same audit modules. For these commands LS_FIVE points to a separate scratch tree with evidence/06/native/tier_8 containing the restricted pilot, double, single and data arrays. LS_BASE points to the release input tree. Set AUDIT to the absolute path of verification/manuscript/audit. With the original serialized inputs, the serial analysis sequence is

```sh
python -B "$AUDIT/transport_widths.py" 8
python -B "$AUDIT/transport_widths.py" 8 --calo
python -B "$AUDIT/transport_folds.py" 8
python -B cost_followup.py
python -B uncertainty.py 8
```

The production run distributed the fixed partitions across workers and reused the same estimators. The public [tracking design](../records/tracking_plan.md) and [secondary analysis](../records/secondary.md) distinguish the 20 matched partitions, 200 refits per tracking setting and disjoint small-budget checks. The plotting and public audit programs only require derived records. They do not infer shower independence from interval widths.
