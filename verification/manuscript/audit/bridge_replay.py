"""Retrieve the frozen predictors and check both endpoints, independently of the new test."""
from lab import *
import inspect
historical='--history' in sys.argv
select_version('historical' if historical else 'release')
import run2_methods as L
import inpac_certifier_core as core
report=out/'03'/'bridge'
target=cases[3]
# The recovered step-1051 mass loop uses the 10000+137*t schedule.
driver=inspect.getsource(L.v._run_paired_width_trial)
assert driver.count('30000 + 173 * tr')==1
exec(driver.replace('30000 + 173 * tr','10000 + 137 * tr').replace('_run_paired_width_trial','_run_mass1051'),L.v.__dict__)
def initialize():
    global nominal,obs,mass,checks
    nominal,a=inputs()
    nominal['uid']=np.arange(len(nominal['X']))
    L.setup(nominal)
    obs=mix(a[0],a[3])
    L.v._G['Y_obs_pools']={k:v['Y'] for k,v in zip(cases,[*a[:3],obs,a[-1]])}
    rng=np.random.default_rng(777)
    ix=rng.choice(len(a[0]['Y']),10200,False);iw=rng.choice(len(a[3]['Y']),1800,False)
    L.ten._G['Y_r4']=np.vstack([a[0]['Y'][ix],a[3]['Y'][iw]])
    mass={(int(r['trial']),r['method']):r for r in read(out/'01/paired_direct.csv') if r['case']==target}
    checks={(tab,int(r['trial'])):r for tab in [7,10] for r in read(prior/f'historical/S{tab}_archive_1.0.csv')}
    assert len(mass)==len(checks)==40
def response(name,x):
    if name.startswith('mass'):return np.clip(x[:,0],0.,160.)/160.
    return L.H(x,int(name[1:]))
def weights(name,j):
    if name.startswith('mass'):
        key=target;cfg=dict(B=.465,eps1=0.,eps2=0.,alpha_pw=.05)
        m=name[-1]
        _,a=observe(L.v._run_mass1051,((key,j,cfg),),['fam','br'+m,'c'+m,'idx32','idxQ'])
        fit=a['br'+m];w=fit['w'];bounds=fit['g_range']
        p=a['c'+m];lo,hi=p['lo']*160,p['hi']*160
        ref=mass[j,'k'+m]
        checksums=(digest(a['idx32']),digest(obs['uid'][a['idxQ']]))
        assert checksums==(ref['mc_order'],ref['target_order'])
        reflo,refhi=map(float,(ref['lo'],ref['hi']))
        unit=160.;B=.465
    else:
        tab=int(name[1:]);ref=checks[tab,j];unit=100.;B=.376
        reflo,refhi=map(float,(ref['lower'],ref['upper']))
        if tab==7:
            _,a=observe(L.v._fast_excl,(j,),['fam','g_rng','best_w','c6','g1c','Y1_ce'])
            p=a['c6'][.05];lo,hi=p['lo'],p['hi']
            w=a['best_w'];bounds=a['g_rng']
        else:
            _,a=observe(L.ten._run_obs_trial,(('W_2D_smooth',j,B),),['fam','br2','lo2','hi2','sc','g1c','Y16_1'])
            assert a['sc']==1
            lo,hi=a['lo2'],a['hi2'];w=a['br2']['w'];bounds=a['br2']['g_range']
    tol=1.e-7 if name.startswith('mass') else 1.e-8
    eq=max(abs(lo-reflo),abs(hi-refhi))
    if historical:assert eq<tol,(name,j,eq,lo,hi,reflo,refhi)
    info=dict(bridge=name,trial=j,unit=unit,B=B,glo=float(bounds[0]),ghi=float(bounds[1]),coefficient_sha=digest(w,'<f8'),
              k=len(w),old_lower=reflo,old_upper=refhi,replay_lower=lo,replay_upper=hi,max_change=eq)
    fam=a['fam']
    def predict(y):
        # Algebraically identical evaluation via one spline per coordinate.
        out=np.zeros(len(y));off=0
        for k in range(fam.d):
            n=fam.n_red[k]
            sp=core.BSpline(fam.knots_list[k],fam.P_list[k]@w[off:off+n],3)
            out+=sp(np.clip(y[:,k]/fam.sd_y[k],fam.lo_list[k],fam.hi_list[k]))
            off+=n
        if name=='S7':
            for start in range(0,len(y),5000):
                sl=slice(start,start+5000);out[sl]+=L.v.tensor_2d_feats(y[sl])@w[off:]
        else:assert len(w)==off
        assert out.min()>=info['glo']-1.e-11 and out.max()<=info['ghi']+1.e-11
        return out
    test=nominal['Y1'][:997]
    design=fam.design_mats(test,False)[0]
    if name=='S7':design=np.hstack([design,L.v.tensor_2d_feats(test)])
    diff=np.max(np.abs(design@w-predict(test)));assert diff<1.e-10
    if name in ['S7','S10']:
        y=a['Y1_ce'] if name=='S7' else a['Y16_1'][4000:]
        assert np.max(np.abs(predict(y)-a['g1c']))<1.e-10
    info['max_eval_diff']=diff
    return info,predict
names=('mass_k1','mass_k2','S7','S10')
if __name__=='__main__':
    initialize();records=[]
    for j in range(1 if 'smoke' in sys.argv else 20):
        for name in names:
            rec,g=weights(name,j);records.append(rec)
            if j==0:print(name,rec,flush=True)
    if len(records)==80:
        if historical:
            table(report/'historical_fit.csv',records)
        else:
            history=read(report/'historical_fit.csv')
            assert len(history)==80
            for a,b in zip(history,records):
                for k in ('bridge','trial','k','coefficient_sha','glo','ghi','B','unit'):
                    assert str(a[k])==str(b[k]),(a['bridge'],a['trial'],k)
                b.update(historical_max_change=a['max_change'],historical_lower=a['replay_lower'],historical_upper=a['replay_upper'])
            table(report/'fit.csv',records)
        print('Fixed fits',len(records),'largest endpoint change',max(x['max_change'] for x in records))
