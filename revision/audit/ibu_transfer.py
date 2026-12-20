"""Matched-cost IBU on hard-event clusters. See ibu_design.md for inputs."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np

EDGES=np.array([0,10,20,30,40,60,80,160],float)
MID=(EDGES[1:]+EDGES[:-1])/2
K=len(MID)
SETTINGS=[(view,mu) for view in ('pf','calo') for mu in (40,140,200)]
ARMS=['single','full','overlay','overlay12']
B=2000
SEED=20261220

def write(out,rows):
    with out.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def bins(x):
    if not np.isfinite(x).all():raise ValueError("invalid measured mass")
    return np.searchsorted(EDGES[1:-1],x,side='right')

def reco(z,key,skip=0):
    ok=z[key+'_has'][skip:]
    if ok.dtype!=np.bool_:raise ValueError("flag")
    y=np.full(len(ok),K,dtype=int)
    y[ok]=bins(z[key][skip:,3][ok])
    return y

def ibu(response,prior,seen,steps=4):
    # response[truth, observation], final column represents losses.
    a=response[:,:-1]
    eff=a.sum(axis=1)
    if np.any(eff<=0) or np.any(prior<=0):raise ValueError('empty truth support')
    f=np.broadcast_to(prior,seen.shape).copy()
    for _ in range(steps):
        pred=f@a
        if np.any((pred<=0)&(seen>0)):raise ValueError('unmodeled observation')
        ratio=np.divide(seen,pred,out=np.zeros_like(pred),where=pred>0)
        f=f*(ratio@a.T)/eff
        f/=f.sum(axis=-1,keepdims=True)
    return f

def timing(path):
    with path.open(encoding='utf-8-sig') as f:
        cost={(int(r['mu']),r['method']):r for r in csv.DictReader(f) if r['basis']=='preselected'}
    ledger=[]; n={}
    for mu in (40,140,200):
        budget=float(cost[mu,'full']['marginal_h'])
        for arm,tag in zip(ARMS,['single','full','pu_eqtot','pu12']):
            r=cost[mu,tag]; unit=float(r['marginal_h'])/int(r['n'])
            m=12000 if arm in ('full','overlay12') else int(math.floor(budget/unit))
            if arm=='overlay':assert m==int(r['n'])
            if arm!='overlay12':assert m*unit<=budget+1e-10 and (m+1)*unit>budget
            n[mu,arm]=m
            ledger.append(dict(mu=mu,arm=arm,hard_events=m,showers=m*(2 if arm=='full' else 1),
                readouts=m*(1 if arm=='single' else 2),marginal_h=m*unit,pilot_h=float(r['pilot_h']),
                total_h=m*unit+float(r['pilot_h'])))
    return n,ledger

def generate(cache,costfile,out):
    plan=Path(__file__).with_name('ibu_design.md').read_text(encoding='utf8')
    paths=[cache/'g4_py8_nom_32k.npz',cache/'g4_py8_r1_10k.npz',costfile]
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    for name,h in hashes.items():
        if name+' SHA-256 '+h not in plan:raise ValueError('unmatched cache '+name)
    n,ledger=timing(costfile)
    write(out/'budget.csv',ledger)
    z,q=(np.load(p,allow_pickle=False) for p in paths[:2])
    x=np.clip(z['X'][2000:,3].astype(float),0,160)
    truth=np.clip(q['X'][:,3].astype(float),0,160)
    assert (len(x),len(truth))==(24497,8329)
    t=bins(x); pop=np.bincount(t,minlength=K)/len(x)
    references=np.array([MID[bins(truth)].mean(),truth.mean()])
    axes=[]; raw=[]; fixed=[]
    for view,mu in SETTINGS:
        key=view[0]+str(mu)+'_'
        # Low bit switches overlay. High bit switches shower.
        ys=np.stack([reco(z,key+s,2000) for s in ('1','fhs','fpu','ind')],axis=1)
        axes.append((t[:,None]*(K+1)+ys).ravel())
        raw.append(reco(q,key+'1'))
        fixed.append(np.bincount(raw[-1],minlength=K+1)[:-1].astype(float))
    gen=np.random.Generator(np.random.PCG64(SEED))
    resp=np.empty((len(SETTINGS),len(ARMS),B,K,K+1))
    estimates=np.empty((len(SETTINGS),len(ARMS),B,2,2))
    mmax=max(n.values())
    for b in range(B):
        idx=gen.integers(len(t),size=mmax)
        ori=gen.integers(4,size=mmax)
        qi=gen.integers(len(truth),size=6000)
        u=idx*4+ori
        hist={}
        for m in set(n.values()):
            h=np.bincount(t[idx[:m]],minlength=K)
            if h.min()==0:raise ValueError('empty truth bin')
            hist[m]=(h/m,np.bincount(t[idx[:m]],weights=x[idx[:m]],minlength=K)/h)
        for j,(_,mu) in enumerate(SETTINGS):
            seen=np.stack([fixed[j],np.bincount(raw[j][qi],minlength=K+1)[:-1]])
            first=axes[j][u]
            for k,arm in enumerate(ARMS):
                m=n[mu,arm]
                c=np.bincount(first[:m],minlength=K*(K+1)).astype(float)
                if arm!='single':
                    # XOR 3 draws the diagonally opposite cell, XOR 1 holds shower.
                    partner=axes[j][u[:m]^(3 if arm=='full' else 1)]
                    c+=np.bincount(partner,minlength=K*(K+1))
                    c*=.5
                c=c.reshape(K,K+1)
                prior,conditional=hist[m]
                if np.max(np.abs(c.sum(1)-prior*m))>1e-7:raise RuntimeError('cluster weights')
                a=c/c.sum(1,keepdims=True)
                resp[j,k,b]=a
                folded=ibu(a,prior,seen)
                estimates[j,k,b]=folded@np.stack([MID,conditional]).T
        if (b+1)%500==0:print(b+1,'of',B,flush=True)
    (out/'origin.json').write_text(json.dumps(dict(sha256=hashes,n_draws=B,seed=SEED,numpy=np.__version__,
        nominal=len(x),closure=len(truth),edges=EDGES.tolist(),steps=4,
        target_means=references.tolist(),nominal_truth_weights=pop.tolist()),indent=2)+'\n',encoding='utf8')
    np.savez_compressed(out/'aggregate_draws.npz',response=resp,estimates=estimates,reference=references,pop=pop)
    summarize(out)

def summarize(out):
    # Compare arms using common draw indices. MC errors measure numerical precision
    # of this conditional bootstrap only. No independent-pool claim.
    archive=np.load(out/'aggregate_draws.npz',allow_pickle=False)
    R,E,y,w=[archive[s] for s in ['response','estimates','reference','pop']]
    assert R.shape==(6,4,B,7,8) and E.shape==(6,4,B,2,2)
    assert np.isfinite(R).all() and np.isfinite(E).all() and np.allclose(R.sum(-1),1)
    rows=[]; contrast=[]; cells=[]
    for j,(view,mu) in enumerate(SETTINGS):
        rr=R[j]; z=E[j]-y
        loss=((rr-rr.mean(1,keepdims=True))**2*w[None,None,:,None]).sum((2,3))*B/(B-1)
        for k,arm in enumerate(ARMS):
            ids=dict(view=view,mu=mu,arm=arm)
            row=dict(**ids,trace=loss[k].mean(),diag_mean=rr[k,:,2,2].mean(),diag_sd=rr[k,:,2,2].std(ddof=1))
            for r in range(K):
                for l in range(K+1):
                    cell=rr[k,:,r,l]
                    cells.append(dict(**ids,truth_bin=r,reco_bin=l if l<K else 'miss',mean=cell.mean(),variance=cell.var(ddof=1)))
            for a,base in enumerate(['fixed','fresh']):
                for b,kind in enumerate(['binned','continuous']):
                    err=z[k,:,a,b]
                    prefix=base+'_'+kind+'_'
                    row[prefix+'bias']=err.mean()
                    row[prefix+'sd']=err.std(ddof=1)
                    row[prefix+'rmse']=np.sqrt((err**2).mean())
            rows.append(row)
        print(view,mu,'arm  trace  diag_sd   fixed_sd   bias  sd  rmse  continuous_rmse')
        for row in rows[-4:]:
            print(row['arm'],*[round(float(row[key]),7) for key in ('trace','diag_sd','fixed_binned_sd','fresh_binned_bias','fresh_binned_sd','fresh_binned_rmse','fresh_continuous_rmse')])
        for num,den in [(1,0),(2,0),(2,1),(3,1),(3,0)]:
            for metric,vals,exp in [('trace',loss,1.),('fresh_rmse',z[:,:,1,0]**2,.5),
                                    ('continuous_rmse',z[:,:,1,1]**2,.5),('fixed_sd',(z[:,:,0,0]-z[:,:,0,0].mean(1,keepdims=True))**2,.5)]:
                u,v=vals[num],vals[den]
                ratio=(u.mean()/v.mean())**exp
                mcse=100*exp*ratio*(u/u.mean()-v/v.mean()).std(ddof=1)/np.sqrt(B)
                contrast.append(dict(view=view,mu=mu,method=ARMS[num],baseline=ARMS[den],metric=metric,
                                     reduction_pct=100*(1-ratio),paired_mcse_pp=mcse))
    write(out/'response_cells.csv',cells)
    write(out/'summary.csv',rows)
    write(out/'comparisons.csv',contrast)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--costs',type=Path)
    args=ap.parse_args()
    if args.cache:
        args.out.mkdir(parents=True,exist_ok=True)
        generate(args.cache,args.costs,args.out)
    else:summarize(args.out)
