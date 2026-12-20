"""Descriptive checks on the five-event instrumentation run only. No new detector calls."""
from lab import *
import collections,statistics
folder=out/'06'/'native'
def calculate():
    z=load(folder/'control_check.json')
    assert z['instrumentation_pass'] and z['stock_instrumented_identical'] and z['packed_stock_fields']==770
    with (folder/'replay'/'new_keys.tsv.views').open(encoding='utf8',newline='') as f:
        views=list(csv.DictReader(f,delimiter='\t'))
    g=collections.defaultdict(dict)
    for r in views:
        key=tuple(int(r[k]) for k in ('mu','event','shower','overlay'))
        m=int(r['model'])
        assert m not in g[key] and int(r['calo_checked'])==1
        g[key][m]=r
    assert len(g)==70 and len(views)==420
    res=[]
    for (mu,i,j,k),q in sorted(g.items()):
        first=q[0]
        assert set(q)==set(range(6))
        for m,h in q.items():
            assert all(h[c]==first[c] for c in h if c.startswith('calo_'))
            assert all(h[c]==first[c] for c in ['view_seed','occ_seed','word1','word2','track_seed','actual_mu','hs_n','pu_n'])
            if not mu:assert all(h[c]==first[c] for c in h if c.startswith('pf_'))
            hs,pu=int(h['hs_loss']),int(h['pu_loss'])
            if m in (0,3,4):assert pu==0
            if m in (0,3,5):assert hs==0
            if not mu:assert hs==pu==0
            if m==2:assert hs>=int(q[1]['hs_loss']) and pu>=int(q[1]['pu_loss'])
            def selected(v):return int(v['pf_has'])==1 and float(v['pf_pt'])>=150.
            a=selected(first);b=selected(h)
            change=lambda k:float(h[k])-float(first[k]) if a and b else None
            res.append(dict(pilot_ordinal=i,mu=mu,shower=j,overlay=k,model=m,hs_n=int(h['hs_n']),pu_n=int(h['pu_n']),
                 hs_loss=hs,pu_loss=pu,ref_pass=int(a),pass_now=int(b),mass_shift=change('pf_m'),groomed_shift=change('pf_msd')))
    table(folder/'control_views.csv',res)
    summary=[]
    for mu in (0,40,140,200):
        for m in range(6):
            rows=[q for q in res if q['mu']==mu and q['model']==m]
            n=len(rows);assert n==(10 if not mu else 20)
            shifts=[abs(q['groomed_shift']) for q in rows if q['groomed_shift'] is not None]
            assert len(shifts)>0
            u=dict(mu=mu,model=m,events=5,views=n,passed_pairs=len(shifts),migration=sum(q['ref_pass']!=q['pass_now'] for q in rows),
                   mass_changed=sum(q['mass_shift'] not in (None,0.) for q in rows),
                   groomed_changed=sum(a>0 for a in shifts),median_abs_groomed=statistics.median(shifts),max_abs_groomed=max(shifts))
            for label in ('hs','pu'):
                total,lost=[sum(q[label+'_'+k] for q in rows) for k in ('n','loss')]
                u.update({label+'_n':total,label+'_lost':lost,label+'_fraction':None if not total else lost/total})
            summary.append(u)
            if mu==200 and m<=2:print(u)
    table(folder/'control_summary.csv',summary)
    emit(folder/'tracking_scope.json',dict(scope='instrumentation_only',events=5,views=420,production_tier=None,
         identity=sha(folder/'control_views.csv'),response=sha(folder/'control_summary.csv'),
         zero_pileup='unchanged',gain_with_occupancy=None,
         note='Existing detector check only. Repeated views of five events cannot measure a width gain.'))
if __name__=='__main__':calculate()
