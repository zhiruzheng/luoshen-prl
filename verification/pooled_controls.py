"""Join corrected quota endpoints to the exact pooled references used in Fig. 4(b)."""
import csv,math,sys,statistics
from pathlib import Path
d=Path(__file__).resolve().parent/'evidence'
def read(k):
    with (d/k).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def go():
    refs={(r['cut'],r['tab']):r for r in read('03/blocks/references.csv')}
    blocks={(r['cut'],r['tab'],r['scenario'],r['trial']):r for r in read('03/blocks/W_trials.csv')}
    plot={(r['cut'],r['query'],r['source']):r for r in read('08/figure4.csv')}
    weights=read('08/quota_trials.csv')
    rows=[]
    for (cut,k,name),p in plot.items():
        reference=refs[cut,k]
        rel=[z for z in weights if (z['cut'],z['table'],z['scenario'],z['scale'])==(cut,k,name,'as_released')]
        assert len(rel)==20 and len({u['trial'] for u in rel})==20
        values=[]
        for z in rel:
            w=blocks[cut,k,name,z['trial']]
            assert z['q']==w['target'] and z['q_ce']==w['q_ce']
            L,H=[float(z['weighted_'+v]) for v in ['lo','hi']]
            A,B=[float(reference[q])*100 for q in ['lo','hi']]
            assert max(abs(A-float(z['reflo'])),abs(B-float(z['refhi'])))<1e-7
            assert abs(L-B-float(z['weighted_margin']))<1e-7
            assert (L>B or H<A)==int(z['weighted_exclude'])
            C=100*float(w['truth'])
            assert abs(C-float(z['truth']))<1e-6,(C,z['truth'])
            values.append(dict(merged_pct=100*float(w['pool_merged']) if name.startswith('ZW') else 0.,
                               shift_pp=C-100*float(reference['pooled']),target_width_pp=H-L,
                               contrast_width_pp=H-L+B-A,lower_pp=L-B,upper_pp=H-A,excl=int(L>B or H<A)))
        av=lambda k:statistics.mean(u[k] for u in values)
        count=sum(u['excl'] for u in values)
        assert count==int(p['count']) and abs(av('lower_pp')-float(p['mean_pp']))<1e-8
        rows.append(dict(tab=k,cut=cut,source=name,n_reference=reference['n'],n_blocks=len(values),
                         merged_pct=av('merged_pct') if name.startswith('ZW') else '',
                         **{k:av(k) for k in ['shift_pp','target_width_pp','contrast_width_pp','lower_pp','upper_pp']},
                         exclusions=count))
    if '--check' in sys.argv:
        old=read('08/pooled_controls.csv');assert len(old)==len(rows)==12
        for a,b in zip(old,rows):
            for n,v in b.items():
                assert str(v)==a[n] or (isinstance(v,float) and abs(v-float(a[n]))<1e-8)
    else:
        with (d/'08/pooled_controls.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    print('All 240 signed-contrast intervals reproduce the twelve cells of Fig. 4(b).')
if __name__=='__main__':
    assert __debug__
    go()
