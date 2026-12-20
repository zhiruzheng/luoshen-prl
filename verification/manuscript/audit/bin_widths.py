"""Separate average full widths per bin from any plot of averaged endpoints."""
from pathlib import Path
import os,csv,statistics,collections,sys
d=Path(os.environ.get('LS_FIVE',Path(__file__).resolve().parents[2]))/'evidence/04'
def summary(prefix):
    a=collections.defaultdict(list)
    with (d/(prefix+'per_bin.csv')).open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            a[tuple(r[k] for k in ['protocol','method','inputs','index'])].append(r)
    rows=[]
    for (label,method,kind,bin_),g in sorted(a.items(),key=lambda x:(x[0][:3],int(x[0][-1]))):
        assert sorted(int(q['trial']) for q in g)==list(range(5))
        v=[100*(float(y['hi'])-float(y['lo'])) for y in g]
        counts={k:sum(float(y['lo'])<=float(y[k])<=float(y['hi']) for y in g) for k in ['R1','target','sample']}
        rows.append(dict(protocol=label,method=method,inputs=kind,bin=bin_,edge_low=g[0]['edge_low'],
            edge_high=g[0]['edge_high'] if int(bin_)<9 else None,width_pp=statistics.mean(v),
            sd_width_pp=statistics.stdev(v),min_width_pp=min(v),max_width_pp=max(v),**counts))
    with (d/(prefix+'width_by_bin.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),'bin summaries')
if __name__=='__main__':summary('complete_' if 'complete' in sys.argv else '')
