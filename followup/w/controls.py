"""Direct controls using the original W analysis functions, without changing their sources."""
from w_compare import *
import w_compare
def load(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].astype(float) for k in ('X','Y','Y1','Y2') if k in f}
def old_driver(t,i,sim,tar):
    X,Y,Z=sim['X'],sim['Y'],sim['Y2']
    sd=np.maximum(Y.std(0,ddof=1),1e-6)
    if t==7:
        v._G.update(X_nom=X,Y1_nom=Y,Y2_nom=Z,sd_y=sd,B_sm6=.376,
          B_sm_7d={k:.185 for k in v.eval_excl_funcs(X[:1])},
          Y_obs_pools={'R1_Real_Closure':np.zeros((16000,6)),'R3_Real_Herwig7':np.zeros((15999,6)),
                       'R4_Real_BoostedW_BSM':tar['Y']})
        x=v._run_excl_trial(i)['regimes']['R4_Real_BoostedW_BSM']['W_2D_mSD_smooth']
        return x['B6_lo95_2s'],x['B6_hi95_2s']
    ten._G.update(X_all=X,Y1_all=Y,Y2_all=Z,Y_r4=tar['Y'],sd_y=sd)
    x=ten._run_obs_trial(('W_2D_smooth',i,.376))
    return x['lo_k2'],x['hi_k2']
def main(cfg):
    w=load_shards(cfg.new/'extra','extra',jobs('extra'))
    p=cfg.old/'server/prod_data'
    n,b=load(p/'nom_monash_k2.npz'),load(p/'obs_closure_monash.npz')
    n['Y']=n['Y1']
    u,g=load(cfg.old/'pool/nom.npz'),load(cfg.old/'pool/r1.npz')
    for z in [n,b,u,g]:z['uid']=np.arange(len(z['X']))
    result=[]
    for label,mc,bg in [('archived',n,b),('regenerated',u,g)]:
        for t in [7,10]:
            a=mix(bg,w,t)
            r0=score(np.vstack((n['X'],b['X'])) if t==7 else b['X'],t).mean()
            for i in (0,19):
                l,h=old_driver(t,i,mc,a)
                row,=[r for r in rows(cfg.out/'extra.csv') if r['pool']==label and int(r['score'])==t and int(r['trial'])==i]
                near(l,float(row['lo']));near(h,float(row['hi']));near(r0,float(row['ref']))
                result.append(dict(pool=label,score=t,trial=i,lo=l,hi=h,ref=r0))
    put(cfg.out/'driver_checks.csv',result)
    print('Unmodified drivers matched the first and last extra-seed trial for each score and pool.')
    # Check matched S10 single and split FLCI against the original alpha=.05
    # (before reweighting or charging for reference uncertainty).
    saved=rows(ev/'03/blocks/W_trials.csv');rs=[]
    for cut in [180,210]:
        for i in range(20):
            full=old(i,cut,'sim')
            sd=np.maximum(full['Y'][:2000].std(0,ddof=1),1.e-6)
            a=sub(full,slice(2000,None))
            bg=old(i,cut,'bg')
            for sc,signal in [('sameBG',None),('ZW'+str(cut),old(i,cut,'zw'))]:
                tar=mix(bg,signal,10)
                ten._G.update(X_all=a['X'],Y1_all=a['Y'],Y2_all=a['Y2'],Y_r4=tar['Y'],sd_y=sd)
                x=ten._run_obs_trial(('W_2D_smooth',i,.376))
                r,=[q for q in saved if q['scenario']==sc and int(q['trial'])==i and int(q['cut'])==cut and int(q['tab'])==10]
                z=dict(cut=cut,trial=i,scenario=sc)
                for label in ('k1','fl_sp'):
                    width=x['hi_'+label]-x['lo_'+label]
                    near(width,float(r['width_'+label]))
                    z[label+'_width']=width
                rs.append(z)
    put(cfg.out/'s10_pre_quota_checks.csv',rs)
    print('Matched 80 pre-quota S10 single and split FLCI width pairs.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--old',type=Path,required=True);ap.add_argument('--nominal',type=Path,required=True)
    ap.add_argument('--new',type=Path,default=here/'private');ap.add_argument('--out',type=Path,default=here/'results')
    w_compare.cfg=ap.parse_args()
    with threadpool_limits(limits=1):main(w_compare.cfg)
