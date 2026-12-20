"""Audit the fixed-composition sensitivity of the S19 one-sided mSD counts.

These are historical V10.1 fits, with the original fixed reference. No event
files are changed. S22 has separately randomized mixture counts.
"""
from lab import *
import replay_history as history
from threadpoolctl import threadpool_limits
import gzip,inspect,time
sys.path.append(str(repo/'src'))
from stratified_betting import fixed_weights,fixed_endpoint
out8=out/'08'
ids={(r['det'],int(r['mu']),int(r['trial'])):r for r in read(out/'07/G4_splits.csv') if r['table']=='19'}
arms=['k1_24k','full_12k','pu_12k']
with gzip.open(out/'07/S19_history_intervals.csv.gz','rt',newline='') as f:
    old={(q['det'],int(q['mu']),int(q['trial']),q['method']):q for q in csv.DictReader(f)
        if q['reg']=='r4_excl' and q['obs']=='mean_mSD' and q['method'] in arms}
assert len(ids)==600 and len(old)==1800
logs=[];queue=[]
def identify(v):
    global tags,lab
    tags=(v['det'],v['mu'],v['t'])
    row=ids[tags]
    mix=np.r_[v['iq4_q'],100000+v['iq4_w']][v['p4']]
    assert digest(mix)==row['alt'] and digest(v['perm'][:24000]+2000)==row['nom24']
    lab=mix>=100000
    assert len(lab)==6000 and lab.sum()==900
def capture(v):
    if v['alpha']!=.10 or v['s']!=-1:return
    assert v['delta']==.05 and v['B']==.376 and v['prior']=='chi2_zeroslack'
    assert v['det_c']==0 and len(v['G_obs_ce'])==4500
    q=fixed_endpoint(v['S_ce'],v['G_obs_ce'],weights=fixed_weights(lab[1500:],.15),
        D=v['D'],c_s=v['c_S'],c_q=v['c_Q'],cap_s=v['M_S'],cap_q=v['M_Gs'],
        constant=.376**2/(4*v['a']),delta=.05)
    queue.append((v['U_raw'],q))
def record(scale,regs):
    assert len(queue)==len(arms)
    for method in arms:
        lo,hi,limit=regs[method]
        r=old[tags+(method,)]
        a,b,c,ref=map(float,[r['lo'],r['hi'],r['lo_one_sided'],r['py8']])
        plain,p=queue.pop(0)
        assert abs(max(0.,-plain)*scale-limit)<1e-9 and max(abs(lo-a),abs(hi-b),abs(limit-c))<1e-8
        new=max(0.,-p['value'])*scale
        logs.append(dict(det=tags[0],mu=tags[1],trial=tags[2],method=method,W_fit=int(lab[:1500].sum()),
            W_eval=int(lab[1500:].sum()),target=ids[tags]['alt'],lo_one_sided=c,ref=ref,original=int(c>ref),
            adjusted=new,adjusted_exclude=int(new>ref),change=new-c,move=abs(new-c),capped=p['capped'],
            min_factor=p['min_factor'],constant=p['constant'],mean_s=p['mean_s'],mean_g=p['mean_g'],
            bend_s=p['bend_s'],bend_q=p['bend_q'],log_penalty=p['log_penalty'],scale=scale))
def init():
    history.init();m=history.m
    for row in read(out/'07/source_identity.csv'):
        assert sha(history.snap/row['path'])==row['V10']
    for k in ['certify_unified_k2','certify_archival_s1_coupled']:
        fn=getattr(m,k);s=inspect.getsource(fn)
        # Insert a read-only score receipt inside a private function copy.
        end=next(z for z in s.splitlines() if z.strip().startswith('endpoints[sname] ='))
        assert s.count(end)==1
        env=dict(fn.__globals__,_capture=capture)
        exec(s.replace(end,'            _capture(locals())\n'+end),env)
        setattr(m,k,env[k])
    s=inspect.getsource(m._run_block3_chunk)
    s=s[:s.index('                for m, (lo, hi, lo1s) in res_t.items():')]
    s+='                _record(sc,res_t)\n'
    pos=s.index('    pu_specs = [')
    s=s[:pos]+'    pu_specs = [("pu_12k",12000)]\n'+s[s.index('    methods = ',pos):]
    marker='        p4 = rng.permutation(nq)'
    assert s.count(marker)==1
    s=s.replace(marker,marker+'\n        _identify(locals())')
    mark='                A0_qt, A1_qt, A0_qc, A1_qc = tgt_mats[tkey]'
    assert s.count(mark)==1
    s=s.replace(mark,'                if reg!="r4_excl":continue\n'+mark)
    env=dict(m.__dict__,OBS_CERT=['mean_mSD'],_identify=identify,_record=record)
    exec(s,env)
    return env['_run_block3_chunk']
def main():
    start=time.time();fn=init()
    for det in ('pf','calo'):
        for mu in (200,140,40):
            for j in range(0,100,20):
                fn((det,mu,j,j+20))
                print(det,mu,j,len(logs),round(time.time()-start,2),flush=True)
    assert not queue and len(logs)==1800
    table(out8/'S19_quota.csv',logs)
if __name__=='__main__':
    with threadpool_limits(1):main()
