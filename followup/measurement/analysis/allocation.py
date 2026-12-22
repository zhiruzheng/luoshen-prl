"""Reconstruct projected allocations from grouped PF migration counts.

Run with --events only to extract the aggregate counts from the private 26,497-event file.
Without --events the entire calculation, including the hard-event pilot bootstrap, is public.
"""
from pathlib import Path
import hashlib,json,csv,os,argparse
import numpy as np
from functools import lru_cache
from scipy.stats import binom
from collections import Counter
job=Path(__file__).resolve().parents[1]
repo=job.parents[1]
ibu=repo/'revision/ibu'
eps=repo/'verification/evidence/07'
views=['1','fhs','fpu','ind']
edges=[10,20,30,40,60,80]
names=['truth','s1b1','s1b2','s2b1','s2b2']
depths=[(j,b) for j in range(1,17) for b in range(1,16//j+1)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):
    with f.open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def put(p,rows):
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def extract(path,output):
    meta=json.loads((ibu/'origin.json').read_text())
    assert sha(path)==meta['sha256']['g4_py8_nom_32k.npz']
    with np.load(path,allow_pickle=False) as z:
        assert len(z['X'])==26497
        a=np.digitize(z['X'][:,3],edges)
        rows=[]
        for mu in (40,140,200):
            def cell(t):
                k=f'p{mu}_{t}'
                return np.where(z[k+'_has'],np.digitize(z[k][:,3],edges),7)
            allbins=np.column_stack([a]+[cell(t) for t in views])
            for split,v in [('pilot',allbins[:2000]),('heldout',allbins[2000:])]:
                keys,n=np.unique(v,axis=0,return_counts=True)
                rows.extend(dict(mu=mu,split=split,**dict(zip(names,k)),count=m) for k,m in zip(keys,n))
    put(output/'patterns.csv',rows)
def design(data,mu,part):
    records=[r for r in data if int(r['mu'])==mu and r['split']==part]
    ix=np.array([[int(r[k]) for k in names] for r in records])
    counts=np.array([int(r['count']) for r in records])
    truth=ix[:,0];v=ix[:,1:]
    X=np.concatenate([np.ones((len(ix),1)),np.eye(8)[v].mean(axis=1),
        (v!=v[:,[3,2,1,0]]).mean(1,keepdims=True),
        (v!=v[:,[1,0,3,2]]).mean(1,keepdims=True)],axis=1)
    def moments(w):
        t=np.stack([w[:,truth==i]@X[truth==i] for i in range(7)],axis=1)
        assert t[:,:,0].min()>0
        p=t[:,:,0]/w.sum(axis=1)[:,None]
        a=t[:,:,1:]/t[:,:,:1]
        return p,1-(a[:,:,:8]**2).sum(axis=2),a[:,:,8],a[:,:,9],a[:,:,:8]
    return counts,moments
def costs(mu):
    x={r['method']:r for r in read(eps/'cost_both_versions.csv') if int(r['mu'])==mu and r['basis']=='preselected'}
    a=x['full'];b=x['pu12']
    gen=float(a['gen_h'])*3600/12000
    shower=(float(a['det_h'])-float(b['det_h']))*3600/12000
    ov=float(b['det_h'])*3600/24000-shower/2
    assert abs(12000*(gen+2*shower+2*ov)-3600*float(a['marginal_h']))<1e-6
    return gen,shower,ov,float(a['pilot_h'])
@lru_cache(None)
def inverse(n,p):
    # Conditional E[1/M | M>0], M binomial. Direct PMF summation on effective support.
    mu=n*p
    k=np.arange(max(1,int(mu-14*np.sqrt(mu)-30)),min(n,int(mu+14*np.sqrt(mu)+30))+1)
    lp=binom.logpmf(k,n,p)
    ww=np.exp(lp-lp.max())
    return (ww/k).sum()/ww.sum()
def evaluate(terms,ns):
    p,v,f,o,_=terms
    N=len(p);ans=np.empty((N,len(ns)))
    # Repeated bootstrap bin probabilities lie on a 1/2000 grid.
    unique,inv=np.unique(p,return_inverse=True)
    ix=inv.reshape(p.shape)
    for column,((j,b),n) in enumerate(zip(depths,ns)):
        val=np.array([inverse(int(n),float(q)) for q in unique])
        ans[:,column]=1.e4*(p*val[ix]*(v-f+(f-o)/j+o/(j*b))).sum(1)
    return ans
def tables(data,out,R=2000):
    mom=[];prices=[];grid=[];opt=[];boot=[];freq=[];matched=[]
    for mu in [40,140,200]:
        gen,cs,cb,pilot_h=costs(mu)
        populations=[]
        for part in ['pilot','heldout']:
            count,fun=design(data,mu,part)
            assert count.sum()==(2000 if part=='pilot' else 24497)
            t=fun(count[None,:]);populations.append(t)
            p,v,f,ov,ph=t
            for i in range(7):
                mom.append(dict(mu=mu,split=part,bin=i,count=round(count.sum()*p[0,i]),p=p[0,i],
                   trace=v[0,i],d_full=f[0,i],d_overlay=ov[0,i],
                   between_events=v[0,i]-f[0,i],between_showers=f[0,i]-ov[0,i],within_shower=ov[0,i],
                   **{'P'+str(k):ph[0,i,k] for k in range(8)}))
            if part=='pilot':
                rng=np.random.default_rng([812772,mu])
                reps=fun(rng.multinomial(2000,count/count.sum(),size=R))
        prices.append(dict(mu=mu,gen_s=gen,shower_s=cs,overlay_reco_s=cb,ratio=cb/cs,
            pilot_h=pilot_h,budget_h=12000*(gen+2*(cs+cb))/3600))
        scenarios=[('measured',cb/cs)]+[(f'ratio_{x:.2f}',x) for x in [.10,.25,.5,1.0]]
        scenarios+=[(f'local_{pct}',cb/cs*pct/100) for pct in [80,90,95,105,110,120]]
        for name,c in scenarios:
            budget=12000*(gen+2*cs*(1+c))
            ns=[int(np.floor(budget/(gen+j*cs*(1+b*c))+1e-8)) for j,b in depths]
            u,t=[evaluate(part,ns)[0] for part in populations]
            choice=int(np.argmin(u));best=int(np.argmin(t))
            for k,(j,b) in enumerate(depths):
                grid.append(dict(mu=mu,scenario=name,c=c,j=j,b=b,n=ns[k],calls=ns[k]*j*b,
                  pilot_T=u[k],heldout_T=t[k],reduction_pct=100*(1-t[k]/t[0]),
                  selected=int(k==choice),heldout_min=int(k==best)))
            opt.append(dict(mu=mu,scenario=name,c=c,pilot_j=depths[choice][0],pilot_b=depths[choice][1],
                 heldout_j=depths[best][0],heldout_b=depths[best][1],n=ns[choice],
                 reduction_pct=100*(1-t[choice]/t[0]),regret_pct=100*(t[choice]/t[best]-1)))
            if name!='measured':continue
            for row in read(ibu/'analytic_check.csv'):
                if row['view']!='pf' or int(row['mu'])!=mu or row['arm'] not in ['single','overlay','full']:continue
                k=depths.index({'single':(1,1),'overlay':(1,2),'full':(2,1)}[row['arm']])
                assert abs(t[k]-1e4*float(row['analytic']))<1e-7
                trial=next(x for x in read(ibu/'summary.csv') if x['view']=='pf' and int(x['mu'])==mu and x['arm']==row['arm'])
                matched.append(dict(mu=mu,design=row['arm'],j=depths[k][0],b=depths[k][1],n=ns[k],
                    projected_T=t[k],measured_T=1.e4*float(row['bootstrap']),
                    fixed_SD_GeV=trial['fixed_binned_sd'],resampled_RMSE_GeV=trial['fresh_binned_rmse']))
            # Resample each entire crossed hard event once with all four reconstruction outcomes attached.
            vals=evaluate(reps,ns)
            picks=np.argmin(vals,axis=1)
            for r,k in enumerate(picks):
                boot.append(dict(mu=mu,rep=r,j=depths[k][0],b=depths[k][1],pilot_T=vals[r,k],
                  heldout_T=t[k],heldout_regret_pct=100*(t[k]/t[best]-1),
                  pilot_6_minus_5_pp=100*(vals[r,4]-vals[r,5])/vals[r,0]))
            for k,n in sorted(Counter(picks).items()):
                freq.append(dict(mu=mu,j=depths[k][0],b=depths[k][1],wins=n,rate=n/R,
                     heldout_regret_pct=100*(t[k]/t[best]-1)))
            print('mu',mu,'choice',depths[choice], '4..7 projected gains',100*(1-t[3:7]/t[0]),
                 'pilot frequencies',Counter(depths[k] for k in picks),flush=True)
    for n,r in [('moments',mom),('costs',prices),('grid',grid),('optima',opt),('pilot_draws',boot),
                ('pilot_choices',freq),('measured',matched)]:put(out/(n+'.csv'),r)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--events',type=Path,help='private input to extract aggregate counts')
    a.add_argument('--out',required=True,type=Path)
    args=a.parse_args();out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.events:extract(args.events,out)
    src=out if args.events else job/'records/allocation'
    tables(read(src/'patterns.csv'),out)
if __name__=='__main__':main()
