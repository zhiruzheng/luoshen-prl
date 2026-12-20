"""Blocked extension analysis. No pooling over estimands, boost cuts or reused controls."""
from fresh_runs import *
from r2_runs import folder as r2folder
from scipy.stats import t as student,beta
import collections
dst=out/'03'/'blocks'
def interval(x):
    x=np.asarray(x,float)
    z=student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(estimate=x.mean(),sd=x.std(ddof=1),mean_lo=x.mean()-z,mean_hi=x.mean()+z)
def exact_sign(nums):
    n=len(nums);k=sum(nums)
    return float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.
def block_stats(mass_rows,w_rows,notes,kin):
    assert len(mass_rows)==100 and len(w_rows)==280 and len(kin)==160 and len(notes)==840
    assert len({p['name'] for p in notes})==len(notes)
    assert len({p['hepmc_sha256'] for p in notes})==len(notes)
    assert len(set(k for p in notes for k in [p['gen'],*p['detector']]))==sum(1+len(p['detector']) for p in notes)
    assert all(z['n_invalid_qq']==0 for z in notes)
    assert all(len(z['detector'])==(2 if '_sim_' in z['name'] else 1) for z in notes)
    for z in notes:
        kind='supplemental' if z['name'].startswith('a') else 'nominal'
        assert sha(fresh/kind/(z['name']+'.npz'))==z['features']
    table(dst/'shards.csv',notes);table(dst/'kinematic_ledger.csv',kin)
    prod=[]
    for cut in [180,210]:
        for role in ['sim','bg','zw','ref','alt']:
            ids=[z for z in notes if '_'+str(cut)+'_'+role+'_' in z['name']]
            if not ids:continue
            k=[q for q in kin if q['cut']==cut and q['cohort']==role]
            prod.append(dict(cut=cut,role=role,shards=len(ids),n_raw=sum(x['n'] for x in ids),n_keep=sum(x['kept'] for x in ids),
                calls=sum(x['calls'] for x in ids),n_below=sum(x['n_below'] for x in k) if k else None,min_ptHat=min(x['min_ptHat'] for x in k) if k else None))
    table(dst/'generation.csv',prod)
    assert sum(a['calls'] for a in prod)==4112000
    main=[]
    for cut,lab in [(180,'R1'),(180,'R2'),(180,'R4'),(210,'R1'),(210,'R4')]:
        rows=[r for r in mass_rows if (r['cut'],r['scenario'])==(cut,lab)]
        assert sorted(r['trial'] for r in rows)==list(range(20))
        assert len(set(r['target'] for r in rows))==len(set(r['mc'] for r in rows))==20
        truth=np.array([r['truth'] for r in rows])
        for i,r in enumerate(rows):
            r['leave_one_block_out']=(truth.sum()-truth[i])/19
            for k in (1,2):
                r[f'loo{k}']=int(r[f'lo_k{k}']<=r['leave_one_block_out']<=r[f'hi_k{k}'])
                assert r[f'covered{k}']==int(r[f'lo_k{k}']<=r['truth']<=r[f'hi_k{k}'])
                if lab=='R1':r[f'ref{k}']=int(r[f'lo_k{k}']<=r['truth_ref']<=r[f'hi_k{k}'])
            assert r['win']==int(r['w_k2']<r['w_k1'])
        average=lambda k:np.mean([r[k] for r in rows])
        L,U=exact_sign([r['win'] for r in rows])
        u=dict(cut=cut,scenario=lab,n=20,truth=truth.mean(),w1=average('w_k1'),w2=average('w_k2'),
             gain_percent=100*(1-average('w_k2')/average('w_k1')),wins=sum(r['win'] for r in rows),sign_lo=L,sign_hi=U,
             min_gain=min(r['diff'] for r in rows),**interval([r['diff'] for r in rows]))
        for k in ['covered1','covered2','loo1','loo2']+(['ref1','ref2'] if lab=='R1' else []):u[k]=sum(r[k] for r in rows)
        main.append(u);print('mass',cut,lab,u['w1'],u['w2'],u['wins'],u['covered2'],flush=True)
    table(dst/'mass_intervals.csv',mass_rows);table(dst/'mass_summary.csv',main)
    common={};refrows=[]
    old={int(r['tab']):r for r in read(out/'03'/'old_and_regenerated.csv') if r['mc_regenerated']==r['bg_regenerated']=='1' and r['case']=='zw210'}
    for cut in [180,210]:
        for t in [7,10]:
            x=[];ids=[]
            for i in range(20):
                r,_=load_group(f'r{i:02d}_{cut}_ref')
                rr=[z for z in w_rows if z['tab']==t and z['trial']==i and z['cut']==cut]
                assert all(digest(r['uid'])==z['ref_sha'] for z in rr) and len(rr)==(4 if cut==180 else 3)
                ids.extend(r['uid']);x.extend(R.H(r['X'],t))
            x=np.array(x);assert len(set(ids))==len(x)
            center=float(old[t]['own_ref']) if cut==180 else float(x.mean())
            historic=float(old[t]['ref']) if cut==180 else None
            sd=185421+100*t+cut
            lo=1-ucb(1-x,1.,.005,sd);hi=ucb(x,1.,.005,sd)
            assert 0<=lo<=hi<=1
            common[cut,t]=(center,historic,float(x.mean()),lo,hi)
            refrows.append(dict(cut=cut,tab=t,reference=center,historical=historic,pooled=float(x.mean()),lo=lo,hi=hi,
                           seed=sd,n=len(x),ref_hash=digest(ids)))
    table(dst/'references.csv',refrows)
    for r in w_rows:
        center,hist,pooled,lo,hi=common[r['cut'],r['tab']]
        for label,x in [('historical',hist),('common',center),('pooled',pooled)]:
            if x is None:continue
            r[label+'_ref']=x;r[label+'_shift']=r['truth']-x;r[label+'_margin']=r['lower']-x
            r[label+'_exclude']=int(r['upper']<x or r['lower']>x);r[label+'_up']=int(r['lower']>x)
        r.update(pool_joint_margin=r['lower04']-hi,pool_joint_width=r['upper04']-r['lower04']+hi-lo,
                 pool_joint_exclude=int(r['lower04']>hi or r['upper04']<lo),pool_joint_up=int(r['lower04']>hi))
        assert np.all(np.isfinite([r['truth'],r['upper'],r['lower'],r['width'],r['pool_joint_margin']]))
        assert abs((r['upper']-r['lower'])-r['width'])<1e-12
    table(dst/'W_trials.csv',w_rows)
    report=[];detail=[];diffs=[]
    for cut in [180,210]:
        for t in [7,10]:
            groups={v:[r for r in w_rows if (r['cut'],r['tab'],r['scenario'])==(cut,t,v)] for v in ('ZW180','ZW210','sameBG','hardBG')}
            for v,rg in groups.items():
                if not rg:
                    assert v=='hardBG' and cut==210;continue
                assert [r['trial'] for r in rg]==list(range(20))
                for r in rg:
                    mainrow=groups['ZW180'][r['trial']]
                    assert (r['mc'],r['scale'],r['ref_sha'])==(mainrow['mc'],mainrow['scale'],mainrow['ref_sha'])
                a=dict(cut=cut,tab=t,scenario=v,n=len(rg))
                keys=['truth','shift','width','margin','joint_margin','joint_width','common_shift','common_margin','pooled_shift','pooled_margin','pool_joint_margin','pool_joint_width']
                if v.startswith('ZW'):keys+=['pool_merged','selected_merged','n_replaced']
                for k in keys:
                    g=interval([r[k] for r in rg]);a[k]=g['estimate']
                    detail.append(dict(cut=cut,tab=t,scenario=v,metric=k,**g))
                for k in ['exclude','up','common_exclude','common_up','pooled_exclude','pooled_up','joint_exclude','joint_up','pool_joint_exclude','pool_joint_up']+(['historical_exclude'] if cut==180 else []):
                    a[k]=sum(r[k] for r in rg)
                report.append(a)
                print('W',cut,t,v,'per block, common, joint, pooled joint',a['exclude'],a['common_exclude'],a['joint_exclude'],a['pool_joint_exclude'],flush=True)
            for k in ('truth','pool_merged','width','margin','joint_margin'):
                dt=[a[k]-b[k] for a,b in zip(groups['ZW210'],groups['ZW180'])]
                diffs.append(dict(cut=cut,tab=t,contrast='ZW210 minus ZW180',metric=k,positive=sum(x>0 for x in dt),**interval(dt)))
    table(dst/'W_summary.csv',report);table(dst/'W_uncertainty.csv',detail);table(dst/'W_paired_change.csv',diffs)
def main():
    mr=[];wr=[];notes=[];kin=[]
    for i in range(20):
        r=load(ds/f'block_{i:02}.json');a=load(r2folder/f'block_{i:02}.json')
        assert r['hash']==fingerprint() and a['hash']==sha(code/'r2_runs.py')+fingerprint()
        mr+=r['mass']+[a['mass']];wr+=r['W'];notes+=r['production']+a['production'];kin+=r['kin']
    block_stats(mr,wr,notes,kin)
if __name__=='__main__':main()
