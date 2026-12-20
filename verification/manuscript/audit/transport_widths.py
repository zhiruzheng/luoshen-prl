"""PF pileup-200 matched width, migrations and fixed/retrained pilot diagnostics."""
from lab import *
from transport_records import tier
import collections,time
os.environ['LUOSHEN_G4_RUN_ROOT']=str(base)
select_version('release')
import run_inpac_v10_selective_pu as L
import inpac_certifier_core as C
from run_inpac_v9_geant4_closure import absorbing_design_mats as design,safe_g_range as grange
def unpack(y):
    return y[:,1:].astype(float),(y[:,0]==1)&(y[:,2]>=150.)
def features(fam,y,d=False):
    x,h=unpack(y)
    return design(fam,x,h,d)
def family(y):
    x,h=unpack(y)
    assert np.any(h)
    return C.C2FlatAdditiveSpline.create(x[h],sd_y=np.maximum(x[h].std(0),1e-3))
def estimate(x,y,z,sel=None,obslist=None):
    # x contains one row per accepted simulation. y indexes views 11, 12 and 22.
    x=x.astype('f8')
    m=len(x);p=m//2;n=len(z)
    # At tier 1 the closure sample has 750 records. Keep 187 for the fit
    # and the remaining 563 for certification, with no dropped record.
    assert m==2*p and n>=4 and p%4==0
    fam=family(y[0,:p//4])
    q0,q1,_=features(fam,z,True);nt=n//4
    # V10 kept training and certification rows separate. Column stacks are lists of derivatives.
    def cut(arr,sl):
        return [b[sl] for b in arr] if isinstance(arr,list) else arr[sl]
    qa,da=q0[:nt],cut(q1,slice(0,nt));qc,dc=q0[nt:],cut(q1,slice(nt,None))
    eqdet,eqtot=L.cost_budget(200)
    arms={'k1_24k':(m,0),'full_12k':(p,2),'pu_12k':(p,1),'pu_eqcpu':(int(eqdet*m/24000),1),
          'pu_eqtot':(int(eqtot*m/24000),1),'pu_24k':(m,1)}
    if sel:arms={k:arms[k] for k in sel}
    aa,a1,a2=features(fam,y[0],True)
    sec={1:features(fam,y[1])[0],2:features(fam,y[2,:p])[0]}
    tmp=[]
    for name,(size,k) in arms.items():
        tr=size//4;d1=cut(a1,slice(tr));d2=cut(a2,slice(tr))
        g0=aa[:tr];gc=aa[tr:size]
        if k:
            gram=fam.precompute_training_gram_k2(g0,sec[k][:tr],d1,d2)
        else:gram=fam.precompute_training_gram_k1(g0,d1,d2)
        for obs in obslist or L.OBS_CERT:
            h,sc,_=L.eval_obs(x[:size],obs)
            tr_opts=dict(B=.376,eps1=0.,eps2=0.,transport_mode='zero',alpha=.05,m_cert=size-tr,nQ_cert=n-nt)
            if k:br=fam.fit_paired_bridge(h[:tr],g0,sec[k][:tr],qa,da,gram,**tr_opts)
            else:br=fam.fit_s1_bridge(h[:tr],g0,qa,da,gram,**tr_opts)
            a=br['w'];qtr,tgr=fam.eval_val_and_grad_sq(qa,da,a)
            qce,cegr=fam.eval_val_and_grad_sq(qc,dc,a)
            kwargs=dict(transport_mode='zero',alphas=(.05,),h_bounds=(0.,1.))
            common=(grange(br['g_range']),0.,0.,.376,0.,0.)
            if k:
                b=C.certify_unified_k2('chi2_zeroslack',x[tr:size],h[tr:],gc@a,sec[k][tr:size]@a,qce,cegr,
                    x[:tr],h[:tr],g0@a,sec[k][:tr]@a,qtr,tgr,*common,**kwargs)[.05]
            else:
                b=C.certify_archival_s1_coupled('chi2_zeroslack',h[tr:],gc@a,qce,cegr,
                    h[:tr],g0@a,qtr,tgr,*common,**kwargs)[.05]
            l,hg=max(0,b['lo'])*sc,min(1,b['hi'])*sc
            assert np.isfinite(l+hg) and l<=hg
            tmp.append(dict(obs=obs,method=name,n=size,n_fit=tr,n_cert=size-tr,data_fit=nt,data_cert=n-nt,
                     lo=l,hi=hg,width=hg-l,hard_calls=size*(2 if k==2 else 1),views=size*(2 if k else 1)))
    return tmp
def pilot_rows(data):
    x=data['X'].astype('f8');y=data['Y'];nt=int(.3*len(x))
    res=[]
    for train_model in range(y.shape[0]):
        fam=family(y[train_model,0,:nt])
        a0,a1,a2=features(fam,y[train_model,0,:nt],True)
        other=features(fam,y[train_model,2,:nt])[0];gram=fam.precompute_training_gram_k2(a0,other,a1,a2)
        for model in (range(y.shape[0]) if train_model==0 else [train_model]):
            views=[features(fam,y[model,i,nt:])[0] for i in (0,1,3,2)]
            for obs in L.OBS_CERT:
                h,scale,_=L.eval_obs(x,obs)
                w=fam.fit_paired_bridge(h[:nt],a0,other,a0,a1,gram,B=.376,eps1=0.,eps2=0.,transport_mode='zero',m_cert=10000,nQ_cert=4500,alpha=.05)['w']
                r11,r12,r21,r22=[(h[nt:]-a@w)*scale for a in views]
                mse=(r11*r11+r12*r12+r21*r21+r22*r22)/4
                cross=(r11*r22+r12*r21)/2
                pu=(r11*r12+r21*r22)/2
                sho=(r11*r21+r12*r22)/2
                interaction=(r11-r12-r21+r22)**2/4
                err=mse-(pu+sho-cross+interaction)
                assert abs(err).max()<1.e-8
                avg=mse.mean()
                z=dict(train=train_model,model=model,obs=obs,n_train=nt,n_eval=len(x)-nt,
                    M=avg,A=cross.mean(),VS=(pu-cross).mean(),VB=(sho-cross).mean(),VSB=interaction.mean(),
                    rho=(avg-cross.mean())/cross.mean() if cross.mean()>1.e-12 else None,
                    variance_share=1-cross.mean()/avg,interaction_fraction=interaction.mean()/avg,pu_removed_fraction=(mse-pu).mean()/avg,
                    check=max(abs(err)),mean_view_difference=(r11-r22).mean(),view_diff_se=(r11-r22).std(ddof=1)/np.sqrt(len(r11)),
                    view_diff_lag=np.corrcoef((r11-r22)[1:],(r11-r22)[:-1])[0,1])
                # Report event-wise uncertainty in the interaction share using the delta method.
                z['interaction_fraction_se']=np.std(interaction-z['interaction_fraction']*mse,ddof=1)/(avg*np.sqrt(len(mse)))
                res.append(z)
    return res
def compare_response(data):
    rows=[]
    x=data['X'].astype('f8');y=data['Y']
    yn,hn=unpack(y[0,0])
    for model in range(y.shape[0]):
        ym,hm=unpack(y[model,0]);common=hm&hn
        for name,ix in [('m',0),('pt',1),('tau21',2),('mSD',3)]:
            # Compare absolute deviations only where both reconstructions pass. Report migrations separately.
            a=yn[common,ix];b=ym[common,ix];truth=x[common,ix];change=abs(b-truth)-abs(a-truth)
            n=len(a);assert n>0
            rows.append(dict(model=model,obs=name,all=len(hm),pass_nominal=int(hn.sum()),pass_varied=int(hm.sum()),both=n,
                    lost=int((hn&~hm).sum()),gained=int((hm&~hn).sum()),changed=int((a!=b).sum()),harm=int((change>0).sum()),
                    benefit=int((change<0).sum()),bias0=(a-truth).mean(),bias1=(b-truth).mean(),mae0=abs(a-truth).mean(),mae1=abs(b-truth).mean(),
                    mean_delta_mae=change.mean(),event_se=change.std(ddof=1)/np.sqrt(n),q025_delta=np.quantile(change,.025),q975_delta=np.quantile(change,.975)))
    return rows
def stack(a,n):
    # Two independently generated truth cohorts. Only the first has a second shower.
    assert len(a['double']['X'])==len(a['single']['X'])==1500*n
    x=np.vstack([a[k]['X'] for k in ('double','single')])
    uid=np.r_[a['double']['uid'],a['single']['uid']]
    Y=np.full((a['double']['Y'].shape[0],3,len(x),7),np.nan,dtype='f4')
    Y[:,:,:len(x)//2]=a['double']['Y'];Y[:,:2,len(x)//2:]=a['single']['Y']
    return x,Y,uid
def load_channel(n,calo=False):
    original=tier(n);a={}
    for k in ['pilot','double','single','data']:
        with np.load(original/(k+'.npz'),allow_pickle=False) as f:
            a[k]=dict(X=f['X'],uid=f['uid'],Y=f['calo' if calo else 'Y'])
    u=np.concatenate([v['uid'] for v in a.values()]);assert len(np.unique(u))==n*4000
    return a
def analyze(n,calo=False):
    dest=tier(n)/'calo' if calo else tier(n)
    dest.mkdir(exist_ok=True,parents=True)
    a=load_channel(n,calo)
    x,Y,uid=stack(a,n);data=a['data'];p=len(x)//2
    table(dest/'pilot_moments.csv',pilot_rows(a['pilot']))
    table(dest/'response_shifts.csv',compare_response(data))
    targets={o:L.eval_obs(data['X'].astype('f8'),o)[0].mean()*L.eval_obs(data['X'].astype('f8'),o)[1] for o in L.OBS_CERT}
    trial=[];splits=[]
    probe=sha(code/'transport_widths.py')+sha(tier(n)/'verification.json')+sha(C.__file__)+str(calo)
    for i in range(20):
        t0=time.monotonic()
        seed=4200200+173*i;g=np.random.default_rng(seed)
        j=np.r_[g.permutation(p),p+g.permutation(p)];k=g.permutation(len(data['X']))
        z=dict(trial=i,seed=seed,primary=digest(uid[j[:p]]),single=digest(uid[j]),data=digest(data['uid'][k]))
        for m,obs in ([(0,0)] if calo else [(0,0),(1,1),(2,2),(3,3),(0,1),(0,2)]):
            f=dest/'trial'/f'{i:02d}_{m}_{obs}.json'
            if f.exists():
                obj=load(f);assert obj['probe']==probe
                r=obj['rows']
            else:
                r=estimate(x[j],Y[m][:,j,:],data['Y'][obs,0,k],sel=None if m==obs else ['k1_24k','full_12k','pu_12k'],obslist=None if m==obs else ['mean_mSD','mean_mass'])
                for row in r:
                    th=targets[row['obs']]
                    row.update(trial=i,model=m,target=obs,reference=th,hit=int(row['lo']<=th<=row['hi']))
                emit(f,dict(probe=probe,rows=r))
            trial+=r
            if m==obs==0:
                for entry in r:
                    t=entry['n'];z[entry['method']+'_fit']=digest(uid[j[:t//4]]);z[entry['method']+'_cert']=digest(uid[j[t//4:t]])
        splits.append(z)
        print('tier',n,i,round(time.monotonic()-t0,1),flush=True)
    table(dest/'widths.csv',trial);table(dest/'seeds.csv',splits)
    if calo:
        assert read(dest/'seeds.csv')==read(tier(n)/'seeds.csv')
    combined=collections.defaultdict(list)
    for row in trial:combined[row['model'],row['target'],row['obs'],row['method']].append(row)
    def w(m,t,o,k):return np.asarray([r['width'] for r in combined[m,t,o,k]])
    summary=[]
    for (m,t,o,arm),g in combined.items():
        assert [r['trial'] for r in g]==list(range(20))
        a0=w(m,t,o,'k1_24k');a1=w(m,t,o,'full_12k');x=w(m,t,o,arm)
        base_gain=w(0,0,o,'k1_24k')-w(0,0,o,arm)
        gain=a0-x;chg=gain-base_gain;den=(a0-a1).mean()
        summary.append(dict(model=m,target=t,obs=o,method=arm,n_splits=20,hard=g[0]['hard_calls'],views=g[0]['views'],width=x.mean(),
             width_sd=x.std(ddof=1),single_gain=gain.mean(),single_gain_pct=100*gain.mean()/a0.mean(),wins_vs_single=int(sum(gain>0)),
             width_vs_full_pct=100*(x/a1-1).mean(),retention_pct=100*gain.mean()/den if den>1.e-6 else None,changed_gain=chg.mean(),
             change_p05=np.quantile(chg,.05),change_p95=np.quantile(chg,.95),hit_count=sum(int(r['hit']) for r in g)))
    table(dest/'summary.csv',summary)
    print('complete',len(summary))
def regression():
    # Check against the unmodified fb101e7 trial at one fixed PF/200 split.
    g=np.random.default_rng(420000)
    def convert(d,k):return np.column_stack([d[k+'_has'],d[k]])
    with np.load(base/'merged_npz/g4_py8_nom_32k.npz') as a,np.load(base/'merged_npz/g4_py8_r1_10k.npz') as b:
        j=g.permutation(len(a['X'])-2000)[:24000]+2000;ix=g.choice(len(b['X']),6000,replace=False)
        y=np.array([convert(a,q)[j] for q in ('p200_1','p200_fhs','p200_ind')])
        z=convert(b,'p200_1')[ix];x=a['X'][j]
    old=load(base/'S19/pf_200_0_10.json')['rec']
    a=estimate(x,y,z)
    diffs=[abs(r['width']-old[r['obs']]['r1'][r['method']]['w'][0]) for r in a]
    print(len(a),'reference widths, maximum difference',max(diffs),flush=True)
    assert len(a)==24 and max(diffs)<1.e-7
    emit(out/'06/native/S19_release_regression.json',dict(cases=len(a),max_abs=max(diffs),core=sha(C.__file__)))
if __name__=='__main__':
    if sys.argv[1]=='regression':regression()
    else:analyze(int(sys.argv[1]),'--calo' in sys.argv)
