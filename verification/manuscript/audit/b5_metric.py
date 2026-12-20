"""Keep the saved cumulative error and the common support-point metric distinct."""
from pathlib import Path
import json,csv,os
d=Path(os.environ.get('LS_FIVE',Path(__file__).resolve().parents[2]))/'evidence'/'04'/'B5'
def compute():
    x=json.loads((d/'refits'/'r4_0.json').read_bytes())
    p=x['est'][0][:10]
    q=json.loads((d/'source.json').read_bytes())['r4_truth'][:10]
    bins=[0,20,28,36,44,52,62,72,84,98,180]
    centers=[(a+b)/2 for a,b in zip(bins,bins[1:])]
    g=[abs(sum(p[:i])/sum(p)-sum(q[:i])/sum(q)) for i in range(1,11)]
    rows=[dict(bin=i,lower=bins[i],upper=bins[i+1] if i<9 else None,surrogate_center=centers[i],point=p[i],truth=q[i],
        abs_cdf=g[i],as_archived=g[i]*(bins[i+1]-bins[i]) if i<9 else 0.,
        center_weighted=g[i]*(centers[i+1]-centers[i]) if i<9 else 0.) for i in range(10)]
    with (d/'metric.csv').open('w',encoding='utf8',newline='') as out:
        a=csv.DictWriter(out,fieldnames=list(rows[0]));a.writeheader();a.writerows(rows)
    a=sum(z['as_archived'] for z in rows);b=sum(z['center_weighted']for z in rows)
    assert abs(a-1.3343193194881362)<1.e-5
    print('B5 conventional weighting in archive',a,'S4/S14 convention',b)
if __name__=='__main__':compute()
