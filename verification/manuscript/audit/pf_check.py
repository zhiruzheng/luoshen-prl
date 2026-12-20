"""Full PF reruns, jet-by-jet shifts and fixed-reference stress of both estimands."""
from new_data import *
select_version('release')
import run2_methods as R
here=out/'06'
names=['uniform_up','uniform_down','neutral_up','neutral_down']
def audit():
    mass=np.array(data('k2_delphes_showdown')['meta']['bin_edges'])[1:-1]
    audit=[];effects=[];rec=[];allp={}
    for k in ['nom','r1','zw210','zw180w']:
        q,logs=load_group(k,'pf');orig=pool(k)
        lookup={u:i for i,u in enumerate(orig['uid'])};ix=np.array([lookup[u] for u in q['uid']])
        assert np.array_equal(orig['X'][ix],q['X']) and np.array_equal(orig['Y'][ix],q['Y'])
        assert all(sha(base/'regen'/r['name']/'truth.txt')==r['particles'] for r in logs)
        for r in logs:audit.append(dict(r,nominal_output_equals_prior=True))
        allp[k]=q
        for j,n in enumerate(names):
            ok=q['has'][:,2+j];a=q['Y'][ok];b=q['var'][ok,j,:]
            first=q['axes'][ok,0,:];var=q['axes'][ok,2+j-1,:]
            dr=np.hypot(first[:,0]-var[:,0],(first[:,1]-var[:,1]+np.pi)%(2*np.pi)-np.pi)
            for l,c in enumerate(('mass','pt','tau21','msd','N','abs_eta')):
                x,y=a[:,l],b[:,l];mask=x>({0:5,1:50,3:5}.get(l,0))
                z=dict(cohort=k,variant=n,observable=c,n=len(x),no_reco=int((~ok).sum()),axis_gt_0p1=int((dr>.1).sum()),
                     changed=int((abs(y-x)>1e-5).sum()),n_ratio=int(mask.sum()),median=float(np.median(y[mask]/x[mask])),
                     mean_difference=float((y-x).mean()),p90_abs=float(np.quantile(abs(y-x),.90)))
                if l in (0,3):
                    z['massbin_migrations']=int((np.digitize(x,mass)!=np.digitize(y,mass)).sum())
                    z['W_in']=int((((x<68)|(x>=92))&(y>=68)&(y<92)).sum())
                    z['W_out']=int((((y<68)|(y>=92))&(x>=68)&(x<92)).sum())
                    if l==3:z['SD_zero_flips']=int(((x<1e-3)!=(y<1e-3)).sum())
                if l==1:
                    for t in (150,200,250):
                        z[f'up_{t}']=int(((x<t)&(y>=t)).sum());z[f'down_{t}']=int(((x>=t)&(y<t)).sum())
                effects.append(z)
            for tab in (7,10):
                x0=R.H(a,tab);x1=R.H(b,tab)
                rec.append(dict(cohort=k,variant=n,tab=tab,n=len(x0),mean_nom=x0.mean(),shift=x1.mean()-x0.mean(),rms_delta=np.mean((x1-x0)**2)**.5))
    table(here/'PF_shards.csv',audit);table(here/'PF_migration.csv',effects);table(here/'PF_response.csv',rec)
    for x in effects[:24]:
        if x['observable'] in ['mass','msd','tau21']:print(x['variant'],x['observable'],x['n'],x['changed'],x['median'],x.get('massbin_migrations'))
    return allp
def run():
    a=audit()
    if 'audit' in sys.argv:return
    nom=pool('nom');nom['Y1']=nom['Y'];R.setup(nom)
    rows=[]
    for sig in ['zw210','zw180w']:
        for t in [7,10]:
            b=a['r1'];w=a[sig]
            ref=R.H(np.vstack([nom['X'],b['X']]) if t==7 else b['X'],t).mean()
            truth=None
            for j,tag in enumerate(['nominal']+names):
                dest=here/'trial_blocks'/f'{sig}_{t}_{tag}.csv'
                if dest.exists():rows+=read(dest);continue
                def vary(z):
                    if j==0:return z
                    if not np.all(z['has'][:,1+j]):raise ValueError('failed selection must be modeled')
                    return dict(z,Y=z['var'][:,j-1,:])
                target=R.mixture(vary(b),vary(w),t)
                r=[dict(R.evaluate(t,i,target,ref,nom['uid']),signal=sig,variant=tag) for i in range(20)]
                print(sig,t,tag,sum(z['exclude'] for z in r),flush=True)
                table(dest,r);rows+=r
    assert len(rows)==400
    table(here/'PF_trials.csv',rows)
    summary=[]
    for sig in ['zw210','zw180w']:
        for t in [7,10]:
            for tag in ['nominal']+names:
                r=[a for a in rows if a['signal']==sig and int(a['tab'])==t and a['variant']==tag]
                assert len(r)==20
                if tag=='nominal':ref=r
                for x,y in zip(r,ref):
                    assert x['mc']==y['mc'] and x['target']==y['target'] and abs(float(x['truth'])-float(y['truth']))<1e-12
                q=dict(signal=sig,table=t,variation=tag,n=20,n_exclusions=sum(int(z['exclude']) for z in r))
                for k in ['width','margin','truth','ref']:q[k]=np.mean([float(z[k]) for z in r])
                summary.append(q)
    table(here/'PF_exclusions.csv',summary)
if __name__=='__main__':run()
