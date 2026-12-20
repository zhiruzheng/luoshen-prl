"""Recompute historical frontier counts, including a forced miss per series."""
from second_tables import *
import json

def scope():
    c=only(read(dest/'acceptance_cross.csv'),'pass1 pass2')
    yes=int(c['1','1']['n']);a=int(c['1','0']['n']);b=int(c['0','1']['n'])
    assert total(c.values(),'n')==47999 and (yes,a,b)==(11767,1780,1817)
    print('Tight cut. Discordance %.6f, conditional loss %.6f'%((a+b)/47999,a/(a+yes)))
    moments=only(read(dest/'generator_moments.csv'),'mode sample quantity')
    for r in read(dest/'generator_contrasts.csv'):
        a,b=r['comparison'].split(' minus ')
        u,v=[moments[r['mode'],p,r['quantity']] for p in (a,b)]
        agree(float(u['mean'])-float(v['mean']),r['difference'],'generator shift')
        agree(math.hypot(*(float(t['sd'])/math.sqrt(int(t['n'])) for t in [u,v])),r['se'],'standard error')
    g=read(dest/'variance_denominators.csv')
    assert len(g)==20
    for r in g:
        a,b,c,d,m,v=[float(r[k]) for k in ('A','VS','VB','VSB','M','Vtot')]
        agree(a+b+c+d,m,'orthogonal sum');agree(b+c+d,v,'noise sum')
        agree(100*(c+d)/v,r['stochastic_overlay_pct'],'overlay share')
        agree(100*b/m,r['total_shower_pct'],'shower share')

def frontier():
    ref=json.loads((dest/'frontier_archive.json').read_bytes())
    trials=only(read(dest/'frontier_trials.csv'),'obs scenario trial')
    data=only(read(dest/'frontier_endpoints.csv'),'obs scenario trial B')
    extra=only(read(dest/'frontier_KL_trials.csv'),'scenario trial fit scan B')
    kt=group(read(dest/'frontier_KL_terms.csv'),'scenario trial fit sign')
    assert len(trials)==240 and len(data)==1920
    assert len(extra)==1920 and len(kt)==240
    grid=sorted(set(float(k[-1]) for k in data))
    assert grid==[.2,.25,.3,.376,.465,.6,.8,1.]
    klobs='W_2D_mSD_smooth'
    for (sc,j,k,scan,b),r in extra.items():
        rad=.5*float(b)**2 if scan=='half' else math.log1p(float(b)**2)
        u=data[klobs,sc,j,b]
        for sign in ('upper','lower'):
            parts=kt[sc,j,k,sign]
            assert set(fld(parts,'anchor'))=={.24,.42,.8}
            up=min(float(a['t'])+float(a['eta'])*(rad-1)+float(a['u_bet']) for a in parts)
            side='hi' if sign=='upper' else 'lo'
            agree(min(1.,up) if sign=='upper' else max(0.,-up),r[side],'KL envelope')
            if k==scan=='log':agree(u[side+'2_kl_sim3'],r[side],'unchanged log formula')
    matrix=[]
    for fit,scan in itertools.product(('log','half'),repeat=2):
        for B in grid:
            archive=ref['observations'][klobs]['R4_by_B'][str(B)]
            ref1,ref3=[ref['truths'][klobs][k] for k in ['R1','R3']]
            pts=[extra['R4',str(i),fit,scan,str(B)] for i in range(20)]
            no=lambda p,t: not (float(p['lo'])<=t<=float(p['hi']))
            w=mean(float(p['hi'])-float(p['lo']) for p in pts)
            e1=sum(no(p,ref1) for p in pts)
            e2=sum(no(p,ref1) and no(p,ref3) for p in pts)
            e3=sum(not no(extra['R3',str(i),fit,scan,str(B)],ref3) for i in range(20))
            matrix.append(dict(fit=fit,scan=scan,B=B,width=w,archived_width=archive['w_k2_kl_sim3'],
                width_error=abs(w-archive['w_k2_kl_sim3']),excl_R1=e1,archived_R1=archive['excl_py8_k2_kl_sim3'],
                excl_both=e2,archived_both=archive['excl_both_k2_kl_sim3'],R3_hit=e3,archived_R3=archive['cov_R3_k2_kl_sim3']))
    save('frontier_KL_matrix',matrix)
    for k,x in group(matrix,'fit scan').items():
        err=max(r['width_error'] for r in x)
        changes=sum(a[src]!=a[tgt] for a in x for src,tgt in [('excl_R1','archived_R1'),('excl_both','archived_both'),('R3_hit','archived_R3')])
        print('KL',k,'max width error',err,'changed counts',changes)
        if k==('half','half'):assert err<1e-7 and changes==0
        else:assert err>1e-5
    def bounds(obs,scenario,i,B,method):
        a=data[obs,scenario,str(i),str(B)]
        truth=ref['truths'][obs][scenario];agree(truth,a['truth'],'truth')
        if method=='k2_kl_sim3':
            # Only this ancillary series is a numerical reconstruction.
            r=extra[scenario,str(i),'half','half',str(B)]
            return float(r['lo']),float(r['hi']),truth
        suffix=method[1:] if method.startswith('k') else '_fl'
        x,y=float(a['lo'+suffix]),float(a['hi'+suffix])
        assert x<=y and math.isfinite(x+y)
        return x,y,truth
    counts=[];summary=[];receipt=[];all_errors=[]
    for obs,model in ref['observations'].items():
        for k,target in model['null_simultaneous_cov_Bge0376'].items():
            scenario,method=k.split('_',1)
            v=[]
            for i in range(20):
                z=[bounds(obs,scenario,i,B,method) for B in grid]
                assert all(b[0]<=a[0]+1e-12 and a[1]<=b[1]+1e-12 for a,b in zip(z,z[1:]))
                v.append([a<=th<=b for a,b,th in z[3:]])
            hits=sum(all(q) for q in v)
            assert hits==target
            # Make trial zero miss at B=.376 by moving the upper endpoint.
            _,_,th=bounds(obs,scenario,0,.376,method)
            v[0][0]=0.<=th<=math.nextafter(th,-math.inf)
            miss=sum(all(q) for q in v)
            assert miss==hits-1
            counts.append(dict(obs=obs,scenario=scenario,method=method,trials=len(v),points=5,
                               source='KL_half_reconstruction' if method=='k2_kl_sim3' else 'retained_code',
                               recovered=hits,archive=target,forced_miss=miss))
        for B in grid:
            q=model['R4_by_B'][str(B)]
            a,b=ref['truths'][obs]['R1'],ref['truths'][obs]['R3']
            rec={}
            for m in ('k1_pw','k2_pw','fl','k2_sim1','k2_sim3','k1_sim1','k1_sim3','k2_kl_sim3'):
                key='w_'+('fl_sp' if m=='fl' else m)
                if key not in q:continue
                v=[bounds(obs,'R4',i,B,m) for i in range(20)]
                rec[key]=mean(y-x for x,y,_ in v)
                for tag in ['py8','both']:
                    name='excl_'+tag+'_'+m
                    if name in q:
                        rec[name]=sum(not (x<=a<=y) and (tag=='py8' or not (x<=b<=y)) for x,y,_ in v)
                for r in ('R1','R3','R4'):
                    k='cov_'+r+'_'+m
                    if k in q:rec[k]=sum(l<=t<=h for l,h,t in [bounds(obs,r,i,B,m) for i in range(20)])
            for k,val in rec.items():
                err=abs(q[k]-val)
                if not k.startswith('w_'):assert err==0,(obs,B,k,val,q[k])
                else:assert err<1e-7,(obs,B,k,val,q[k])
                all_errors.append(err)
                receipt.append(dict(obs=obs,B=B,key=k,recomputed=val,archived=q[k],absolute_difference=err,
                                    source='KL_half_reconstruction' if '_kl_' in k else 'retained_code'))
            summary.append(dict(obs=obs,B=B,k1=rec['w_k1_sim3'],k2=rec['w_k2_sim3'],k2_pw=rec['w_k2_pw'],
                overhead=100*(rec['w_k2_sim3']/rec['w_k2_pw']-1),single_anchor=100*(rec['w_k2_sim1']/rec['w_k2_pw']-1),
                gain=100*(1-rec['w_k2_sim3']/rec['w_k1_sim3'])))
    assert len(counts)==26 and len(summary)==32
    save('frontier_counts',counts);save('frontier_check',receipt);save('frontier_width',summary)
    print('Maximum change',max(all_errors))
if __name__=='__main__':
    assert __debug__
    scope();frontier()
