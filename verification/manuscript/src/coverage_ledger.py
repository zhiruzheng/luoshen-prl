"""Inclusive pointwise hits. Missing or incomplete series never count as success."""
from math import isfinite, isclose
def count_hits(trials, expected=20, *, width=None):
    if trials is None:
        return None
    if not isinstance(expected, int) or expected < 1:
        raise ValueError("invalid denominator")
    seen = set()
    hits = 0
    total = 0.
    for row in trials:
        tid = row["trial"]
        if type(tid) is not int or tid in seen or not 0 <= tid < expected:
            raise ValueError("duplicate or invalid trial")
        seen.add(tid)
        lo, hi, truth = (float(row[k]) for k in ("lo", "hi", "truth"))
        if not all(map(isfinite,(lo,hi,truth))) or hi < lo:
            raise ValueError("invalid endpoints or truth")
        if "width" in row and not isclose(hi-lo,float(row["width"]),abs_tol=1e-9):
            raise ValueError("inconsistent width")
        hits += int(lo <= truth <= hi)
        total += hi-lo
    if len(seen) != expected:
        raise ValueError("incomplete trial series")
    if width is not None and not isclose(total/expected, float(width),abs_tol=1e-9):
        raise ValueError("coverage and mean width from different runs")
    return hits
def make_series(rows, method, truth=None):
    series = []
    for r in rows:
        series.append(dict(trial=r.get("trial",r.get("tr")), lo=r["lo_"+method],
                           hi=r["hi_"+method], truth=r["truth"] if truth is None else truth,
                           width=r["w_"+method]))
    count_hits(series)
    return series
