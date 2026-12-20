"""How much of the first same-seed regeneration actually overlaps the archive?"""
from lab import *
import collections
select_version('release')
import run2_methods as R
d=out/'03'
def uniquejoin(a,b):
    ax=[v.tobytes() for v in np.asarray(a,dtype='<f4')]
    bx=[v.tobytes() for v in np.asarray(b,dtype='<f4')]
    ca=collections.Counter(ax);cb=collections.Counter(bx)
    lookup={v:i for i,v in enumerate(bx) if cb[v]==1}
    p=np.array([lookup.get(v,-1) if ca[v]==1 else -1 for v in ax])
    return p
def run():
    counts=[];picks=[]
    for c,n in [('nom','nom_monash_k2'),('r1','obs_closure_monash'),('r2','obs_a14'),('zw210','obs_zw_signal')]:
        a=get(n);b=pool(c)
        oldY=a['Y1' if c=='nom' else 'Y']
        for label in ['X','XY']:
            s=a['X'] if label=='X' else np.c_[a['X'],oldY]
            t=b['X'] if label=='X' else np.c_[b['X'],b['Y']]
            p=uniquejoin(s,t);matched=p>=0
            counts.append(dict(case=c,level=label,old=len(s),regenerated=len(t),matched=int(matched.sum()),same_offset=int(np.sum(p==np.arange(len(s))))))
            if c=='zw210':
                # A sensitivity bound; finite precision coincidences cannot prove ancestry.
                w=R.get_signal('zw210');valid,both=R.angles(w);assert valid.all()
                for tab in (7,10):
                    if tab==7:
                        rng=np.random.default_rng(20261216);rng.permutation(16000);index=rng.permutation(6000)[:2400]
                    else:
                        rng=np.random.default_rng(777);rng.choice(16000,10200,replace=False);index=rng.choice(6000,1800,replace=False)
                    v=p[index];n0=len(v);m0=(v>=0).sum();yes=both[v[v>=0]].sum()
                    picks.append(dict(table=tab,key=label,n=n0,matched=m0,unknown=n0-m0,matched_merged=yes,lower=yes/n0,upper=(yes+n0-m0)/n0,
                                      frac_assuming_unique_match=yes/m0))
    table(d/'old_seed_overlap.csv',counts)
    table(d/'old_axes_partial.csv',picks)
    print(counts);print(picks)
if __name__=='__main__':run()
