"""Run the frozen W experiment. Only aggregate a complete set of 32 blocks."""
import os,sys,math,json,hashlib,time,csv
from pathlib import Path
from jobs import plan
home=Path(__file__).resolve().parent
repo=Path(os.environ['LS_SHIP'])
sys.path.insert(0,str(repo/'followup/w'))
import w_compare as w
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.stats import binomtest
out=home/'w'
root=home/'private'/'confirm32'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lines=(home/'confirmation32.jobs').read_text().splitlines()
assert lines==plan() and len(lines)==640 and __debug__
assert sha(Path(w.__file__))=='313bafd452e52c6f43c1557a26bb6e16637266ccc4efd17c3edf11f46a204a80'
source={l.split()[0]:dict(command=l) for l in lines}
def batch(i):
    def group(tag):
        return w.load_shards(root,f'c{i}_{tag}_',source)
    raw=group('sim')
    scale=np.maximum(raw['Y'][:2000].std(0,ddof=1),1.e-6)
    nom=w.sub(raw,slice(2000,None))
    ix,_,seed=w.index(len(nom['uid']),i,7)
    assert len(ix)==32000
    sim=w.sub(nom,ix);ids=sim['uid']
    a,b=group('back'),group('sig')
    targets=[w.sub(group('null'),slice(12000)),{k:np.concatenate((a[k][:10200],b[k][:1800])) for k in a}]
    u=np.concatenate([raw['uid'],targets[0]['uid'],targets[1]['uid']])
    assert len(u)==len(np.unique(u))
    g=np.random.default_rng(76100000+210000+i)
    qix=np.r_[g.permutation(np.r_[0:2550,10200:10650]),g.permutation(np.r_[2550:10200,10650:12000])]
    r=w.ref[210,7]
    rl,rh=float(r['lo']),float(r['hi'])
    rows=[];sides=[]
    for h,target in zip(('null','injected'),targets):
        assert len(target['uid'])==12000
        t=w.sub(target,qix);t['labels']=qix>=10200
        assert t['labels'][:3000].sum()==450 and t['labels'][3000:].sum()==1350
        truth=float(np.mean(w.score(t['X'],7)))
        for method,(lo,hi,rawlo,rawhi,details),coef,ridge in w.analyze(7,sim,t,scale):
            assert 0<=lo<=hi<=1
            m=16000 if method=='k2' else 32000
            common=dict(trial=i,cut=210,score=7,hypothesis=h,method=method)
            rows.append(dict(**common,sim_seed=seed,q_seed=76100000+210000+i,sim_train=w.sig(ids[:m//4]),
                sim_eval=w.sig(ids[m//4:m]),scale_ids=w.sig(raw['uid'][:2000]),scale_sha=w.sig(scale,'<f8'),
                q_train=w.sig(t['uid'][:3000]),q_eval=w.sig(t['uid'][3000:]),q_strata=w.sig(t['labels'],'i1'),
                selected_reads=32000,calibration=2000,n_obs=12000,B=w.B,alpha=.04,coef_sha=coef,ridge=ridge,
                truth=truth,lo=lo,hi=hi,midpoint_error=.5*(lo+hi)-truth,width=hi-lo,plain_lo=rawlo,plain_hi=rawhi,
                ref_n=int(r['n']),ref_sha=r['ref_hash'],ref=float(r['pooled']),reflo=rl,refhi=rh,
                joint_width=hi-lo+rh-rl,margin=lo-rh,upper_gap=hi-rl,up=int(lo>rh),down=int(hi<rl),
                excluded=int(lo>rh or hi<rl),sample_contains=int(lo<=truth<=hi)))
            for side,terms in details.items():sides.append(dict(**common,side=side,**terms))
    assert len(rows)==6 and len(sides)==10
    return rows,sides
def provenance():
    used={r['hepmc_sha256'] for r in w.rows(repo/'verification/evidence/03/blocks/shards.csv')}
    used.update(r['hepmc_sha256'] for r in w.rows(repo/'followup/w/results/shards.csv'))
    seeds=set();summary=[]
    for l in lines:
        n=l.split()[0];note=json.loads((root/(n+'.json')).read_bytes())
        assert note['command']==l and note['features']==sha(root/(n+'.npz'))
        assert int(note['n_invalid_qq'])==0 and note['hepmc_sha256'] not in used
        used.add(note['hepmc_sha256'])
        for x in [note['gen'],*note['detector']]:
            assert x not in seeds
            seeds.add(x)
        assert note['calls']==len(note['detector'])*note['n']
        with np.load(root/(n+'.npz'),allow_pickle=False) as a:
            selected=a['has'][:,:2].all(axis=1)&a.get('has2',True)
            assert selected.sum()==note['kept']
            failures=' '.join(map(str,np.flatnonzero(~selected)))
        summary.append({key:note[key] for key in ['name','command','version','features','gen','detector','hepmc_sha256','particles','card_hashes','n','calls','kept','wall']}|dict(failed_indices=failures))
    w.put(out/'shards.csv',summary)
    print('shards',len(summary),'calls',sum(x['calls'] for x in summary),'rows',sum(x['n'] for x in summary))
def summarize(rows):
    summary=[];deltas=[]
    for h in ('null','injected'):
        arms={}
        for key in ('k1','k2','split_flci'):
            a=[i for i in rows if i['hypothesis']==h and i['method']==key]
            assert [i['trial'] for i in a]==list(range(100,132))
            arms[key]=a
            z=lambda k:np.array([v[k] for v in a])
            ex=int(z('excluded').sum())
            ci=binomtest(ex,len(a)).proportion_ci()
            summary.append(dict(hypothesis=h,method=key,n=len(a),excluded=ex,up=int(z('up').sum()),down=int(z('down').sum()),
                rate=ex/len(a),cp_low=ci.low,cp_high=ci.high,width=z('width').mean(),margin=z('margin').mean(),
                joint_width=z('joint_width').mean(),midpoint_bias=z('midpoint_error').mean(),
                midpoint_rmse=np.sqrt((z('midpoint_error')**2).mean()),sample_contains=int(z('sample_contains').sum())))
        for method in ('k1','split_flci'):
            dif=lambda k:np.array([p[k]-q[k] for p,q in zip(arms['k2'],arms[method])])
            win=int(sum(dif('excluded')==1));lose=int(sum(dif('excluded')==-1))
            deltas.append(dict(hypothesis=h,baseline=method,primary=int(method=='k1' and h=='injected'),
                 paired_only=win,other_only=lose,p_two_sided=binomtest(win,win+lose).pvalue if win+lose else 1.,
                 delta_rate=dif('excluded').mean(),delta_margin=dif('margin').mean(),delta_width=dif('width').mean(),
                 delta_midpoint=dif('midpoint_error').mean(),higher_lower=sum(dif('margin')>0),narrower=sum(dif('width')<0)))
    w.put(out/'summary.csv',summary)
    w.put(out/'comparisons.csv',deltas)
def main():
    out.mkdir(exist_ok=True)
    provenance()
    rows=[];sides=[]
    for i in range(100,132):
        r,s=batch(i);rows.extend(r);sides.extend(s)
        print(i,len(rows),flush=True)
    w.groupwrite(out/'rows.csv',rows);w.groupwrite(out/'sides.csv',sides)
    summarize(rows)
    print((out/'summary.csv').read_text(),(out/'comparisons.csv').read_text())
if __name__=='__main__':
    with threadpool_limits(1):main()
