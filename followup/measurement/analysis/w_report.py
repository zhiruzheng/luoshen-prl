"""Offline reconstruction and comparisons. No detector files required."""
from pathlib import Path
import csv, argparse,math
import numpy as np
from scipy.stats import binomtest
from collections import Counter
job=Path(__file__).resolve().parents[1]
root=job.parents[1]
parent=root/'followup/confirmation/records/w'
def read(f):
    with f.open(encoding='utf-8-sig') as s:return list(csv.DictReader(s))
def save(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-11):raise AssertionError((a,b))
def phi(z,e):return max(z,0)**2/(2*e)
def F(z,a,e):return phi(a,e)+max(a,0)/e*(z-a)+(z-a)**2/(2*e)
def check_side(row):
    def v(k):return float(row[k])
    sign={'lower':-1,'upper':1}[row['side']]
    g0,g1,t,e=v('g_lo'),v('g_hi'),v('t'),v('eta')
    l,u=(-g1-t,1-g0-t) if sign>0 else (g0-1-t,g1-t)
    close(l,v('z_lo'));close(u,v('z_hi'))
    close(v('cap_q'),g1 if sign>0 else -g0)
    cap=max(F(u,l,e),F(l,u,e),phi((l+u)/2,e)) if row['method']=='k2' else phi(u,e)
    close(cap,v('cap_s'))
    assert v('max_s')<=cap+1e-10 and v('max_q')<=v('cap_q')+1e-10
    if row['method']=='k2':
        assert l-1e-12<=v('prop_min')<=v('prop_max')<=u+1e-12
        assert 0<=v('L_min')<=v('L_max')<=1/e+1.e-10
        assert v('proposal_n')==2400 and v('tuning_n')==1600
    assert v('groups')==(12000 if row['method']=='k2' else 24000)
    assert v('nq')==9000 and v('delta')==.02 and v('D')>0
    assert v('D')/v('groups')*(cap-v('c_s'))<=.95+1.e-10
    assert v('D')/9000*(v('cap_q')-v('c_q'))<=.95+1.e-10
    assert v('min_factor')>=.05-1e-10
    A=.376
    constant=t+.5*e*(1+A*A)
    close(constant,v('constant'));close(v('log_penalty'),math.log(1/.02)/v('D'))
    val=constant+sum(v(k) for k in ['mean_s','mean_g','bend_s','bend_q','log_penalty'])
    close(val,v('value'))
    return val,e
def stats(rows):
    def vec(k):return np.array([float(r[k]) for r in rows])
    lo,hi,y=vec('lo'),vec('hi'),vec('truth')
    mid=(lo+hi)/2;err=mid-y
    up=lo>vec('refhi');dn=hi<vec('reflo')
    loo=(y.sum()-y)/(len(y)-1)
    return dict(blocks=len(rows),width=100*(hi-lo).mean(),margin=100*(lo-vec('refhi')).mean(),
      midpoint=100*mid.mean(),bias=100*err.mean(),midpoint_sd=100*mid.std(ddof=1),
      error_sd=100*err.std(ddof=1),rmse=100*np.sqrt(np.mean(err**2)),
      loo_rmse=100*np.sqrt(np.mean((mid-loo)**2)),up=int(sum(up)),down=int(sum(dn)),
      exclusions=int(sum(up|dn)))
def confirm(a):
    for r in a:
        lo,hi,truth,rl,rh=[float(r[k]) for k in ['lo','hi','truth','reflo','refhi']]
        assert 0<=lo<=hi<=1
        for col,x in [('width',hi-lo),('margin',lo-rh),('midpoint_error',(lo+hi)/2-truth),
                      ('up',int(lo>rh)),('down',int(hi<rl)),('excluded',int(lo>rh or hi<rl))]:
            close(x,r[col])
def series(data,*keys):
    sel=[r for r in data if all(r[k]==value for k,value in keys)]
    assert len(sel)==32 and sorted(int(r['trial']) for r in sel)==list(range(100,132))
    return sorted(sel,key=lambda r:int(r['trial']))
def report(out):
    assert __debug__
    out.mkdir(exist_ok=True,parents=True)
    data=job/'records/w'
    rows=read(data/'intervals.csv')
    confirm(rows)
    def arm(d,h,m):return series(rows,('design',d),('hypothesis',h),('method',m))
    assert len(rows)==32*2*12
    estimates=read(data/'sides.csv')
    assert len(estimates)==512
    sides={(r['grid'],r['hypothesis'],r['method'],int(r['trial']),r['side']):check_side(r) for r in estimates}
    assert len(sides)==512
    primary=read(parent/'rows.csv')
    assert len(primary)==192
    report=[];contrast=[];moves=[];ranks=[];sensitivity=[];tests=[]
    for h in ['injected','null']:
        for design,methods in [('primary',['k1','k2','split_flci']),('union',['k1','k2']),
          ('first_only',['k1','split_flci']),('priority_both',['k1','k2','split_flci']),
          ('priority_first',['k1','split_flci'])]:
            for m in methods:
                r=arm(design,h,m);st=stats(r)
                report.append(dict(hypothesis=h,design=design,method=m,**st))
                for row,orig in zip(r,series(primary,('hypothesis',h),('method',m))):
                    close(row['truth'],orig['truth'])
                    for k in ['ref_sha','scale_ids','scale_sha','q_train','q_eval','q_strata','alpha','B','reflo','refhi','ref','n_obs','selected_reads']:
                        assert row[k]==orig[k],(design,k)
                    if design in ('primary','union'):
                        for k in ['coef_sha','ridge','sim_train','sim_eval']:assert row[k]==orig[k]
                    if design=='primary':
                        close(row['lo'],orig['lo']);close(row['hi'],orig['hi'])
                if design in ('primary','union') and m!='split_flci':
                    for B in [0,.2,.3,.376,.4,.465,.6]:
                        alt=[]
                        for z in r:
                            def U(s):
                                u,e=sides[design,h,m,int(z['trial']),s]
                                return u+.5*e*(B**2-.376**2)
                            lo=max(0.,-U('lower'));hi=min(1.,U('upper'))
                            if B==.376:close(lo,z['lo']);close(hi,z['hi'])
                            alt.append(dict(grid=design,hypothesis=h,method=m,trial=z['trial'],B=B,lo=lo,hi=hi,
                                  empty=int(lo>hi),margin=lo-float(z['refhi']),up=int(lo<=hi and lo>float(z['refhi'])),
                                  down=int(lo<=hi and hi<float(z['reflo']))))
                        sensitivity.extend(alt)
        for base,fresh,methods in [('primary','union',['k1','k2']),('primary','first_only',['k1','split_flci']),
                                    ('priority_both','priority_first',['k1','split_flci'])]:
            for m in methods:
                aa,bb=arm(base,h,m),arm(fresh,h,m);a=stats(aa);b=stats(bb)
                flip=[(x['trial'],int(x['excluded']),int(y['excluded'])) for x,y in zip(aa,bb) if x['excluded']!=y['excluded']]
                contrast.append(dict(hypothesis=h,base=base,new=fresh,method=m,
                    **{'delta_'+k:b[k]-a[k] for k in ('margin','midpoint','width','rmse','exclusions')},
                    n_flips=len(flip),gained=' '.join(t for t,i,j in flip if j),lost=' '.join(t for t,i,j in flip if i),
                    max_abs_margin_change=100*max(abs(float(x['margin'])-float(y['margin'])) for x,y in zip(aa,bb))))
                for x,y in zip(aa,bb):
                    moves.append(dict(hypothesis=h,base=base,new=fresh,method=m,trial=x['trial'],
                          old_excl=x['excluded'],new_excl=y['excluded'],changed=int(x['excluded']!=y['excluded']),
                          margin_shift=100*(float(y['margin'])-float(x['margin']))))
        for label,d1,d2 in [('primary','primary','primary'),('union','union','union'),
                              ('first_only','first_only','primary'),('priority_first','priority_first','priority_both')]:
            a,b=arm(d1,h,'k1'),arm(d2,h,'k2')
            x,y=stats(a),stats(b)
            n10=sum(int(u['excluded'])>int(v['excluded']) for u,v in zip(a,b))
            n01=sum(int(u['excluded'])<int(v['excluded']) for u,v in zip(a,b))
            tests.append(dict(hypothesis=h,comparison=label,paired_only=n01,single_only=n10,
                 p_exact=binomtest(n01,n10+n01).pvalue if n10+n01 else 1.,
                 d_margin=y['margin']-x['margin'],d_midpoint=y['midpoint']-x['midpoint'],
                 d_halfwidth=(x['width']-y['width'])/2))
            for k,(u,v) in enumerate(zip(sorted(a,key=lambda r:float(r['lo'])),sorted(b,key=lambda r:float(r['lo']))),1):
                ranks.append(dict(hypothesis=h,comparison=label,rank=k,single_trial=u['trial'],paired_trial=v['trial'],
                  single_lo=u['lo'],paired_lo=v['lo'],gap_pp=100*(float(v['lo'])-float(u['lo']))))
    for key,values in [('summary',report),('contrasts',contrast),('decisions',moves),('ranks',ranks),
                         ('comparisons',tests),('frozen_radius',sensitivity)]:
        save(out/(key+'.csv'),values)
    gram=read(job/'records/fit/gram_trials.csv')
    confirm(gram)
    diffs=[]
    for h in ['injected','null']:
        selection={m:series(gram,('hypothesis',h),('method',m)) for m in ['k2','within_fixed','cross_alt','within']}
        for m,g in selection.items():
            for raw,ref in zip(g,arm('primary',h,'k2')):
                for k in ['q_train','q_eval','sim_train','sim_eval','scale_ids','scale_sha','ref_sha','truth','alpha']:
                    assert raw[k]==ref[k]
                if m=='k2':close(raw['lo'],ref['lo']);close(raw['hi'],ref['hi'])
                if m in ['k2','within_fixed']:close(raw['ridge'],ref['ridge'])
            for row,orig in zip(g,selection['within']):
                if m in ['cross_alt','within']:close(row['ridge'],orig['ridge'])
            diffs.append(dict(hypothesis=h,method=m,**stats(g)))
    save(out/'gram.csv',diffs)
    print('Checked 192 primary intervals, 512 signed endpoints and caps, 256 Gram controls.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    report(parser.parse_args().out)
