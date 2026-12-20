"""Isolate the V7 auxiliary KL curve, which does not match the stored JSON.

This is a diagnostic reconstruction. Cross two standard KL conventions at
assignment of the training anchors and evaluation of the frozen score. Retain
all four combinations. Do not change either historical input.
"""
from second_frontier import setup,v,dst
from lab import *
import inspect,time
from threadpoolctl import threadpool_limits
def versions(fn,variable):
    text=inspect.getsource(fn)
    original='float(np.log(1.0 + '+variable+' ** 2))'
    assert text.count(original)==1
    tmp=dict(fn.__globals__)
    exec(text.replace(original,'0.5 * '+variable+' ** 2'),tmp)
    return {'log':fn,'half':tmp[fn.__name__]}
def main():
    setup();start=time.time()
    obs='W_2D_mSD_smooth'
    raw=read(dst/'frontier_endpoints.csv')
    prior={(x['scenario'],int(x['trial']),x['B']):x for x in raw if x['obs']==obs}
    a=versions(v._fit_frozen_kl_stream_k2,'B_anchor')
    b=versions(v._eval_kl_streams,'B_val')
    s=inspect.getsource(v._job_block_a)
    pre=s[:s.index('    # 1) Single-anchor')]
    mid=s[s.index('    # Optional 3-anchor'):s.index('    # Pointwise-tuned')]
    code=pre+mid.replace('_fit_frozen_kl_stream_k2(','_both(')+'    return kl_sim3,sc\n'
    def both(*args):return {k:f(*args) for k,f in a.items()}
    env=dict(v.__dict__,_both=both);exec(code,env)
    rows=[];fits=[]
    for scenario in ('R4','R1','R3'):
        for j in range(20):
            z,sc=env['_job_block_a']((obs,scenario,j))
            assert sc==1
            for k in a:
                g=[m[k] for m in z]
                for y,t in zip(v.B_ANC_3,g):
                    for sign,(u,h,c) in t.items():
                        fits.append(dict(scenario=scenario,trial=j,fit=k,anchor=y,sign=sign,t=u,eta=h,u_bet=c))
                for tag,rule in b.items():
                    for radius in v.B_GRID:
                        ref=prior[scenario,j,str(radius)]
                        l,h=rule(g,radius,sc)
                        if k==tag=='log':
                            assert max(abs(l-float(ref['lo2_kl_sim3'])),abs(h-float(ref['hi2_kl_sim3'])))<1e-10
                        assert 0<=l<=h<=1
                        rows.append(dict(scenario=scenario,trial=j,fit=k,scan=tag,B=radius,lo=l,hi=h,truth=ref['truth']))
        print(scenario,len(rows),round(time.time()-start,2),flush=True)
    assert len(rows)==1920 and len(fits)==720
    table(dst/'frontier_KL_trials.csv',rows);table(dst/'frontier_KL_terms.csv',fits)
if __name__=='__main__':
    with threadpool_limits(1):main()
