"""Post hoc matched ablation of the normal matrix in the paired S7 fit.
Requires confirm.py, the pinned follow-up and its private 640 input shards.
All factorial comparisons use paired validation and paired certification.
"""
import os,csv,inspect,time,sys,math,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
repo=Path(__file__).resolve().parents[3]
os.environ['LS_SHIP']=str(repo)
sys.path.insert(0,str(repo/'followup/confirmation/analysis'))
import confirm as C
C.root=Path(os.environ['LS_RAW']).resolve()
C.out=repo/'followup/confirmation/records/w'
w=C.w
here=Path(sys.argv[1]);here.mkdir(exist_ok=True,parents=True)
original=w.analyze
def change(x,a,b):
    assert x.count(a)==1
    return x.replace(a,b)
def variant(gram,lock=None):
    src=inspect.getsource(original)
    assert gram in ('cross','within')
    if gram=='within':
        src=change(src,'gram=.5*(U[:nf].T@V[:nf]+V[:nf].T@U[:nf])/nf',
                        'gram=.5*(U[:nf].T@U[:nf]+V[:nf].T@V[:nf])/nf')
    if lock is not None:
        src=change(src,'for lam in (1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1):','for lam in (lock,):')
    src=change(src,'two=tensor(2);one=tensor(1);','two=tensor(2);')
    src=change(src,'if extra_mode:return p',"return [('k2',p,key2,pen2)]")
    ns=dict(original.__globals__,lock=lock);exec(src,ns);return ns['analyze']
within=variant('within')
def combined(*args):
    base=original(*args)
    assert base[0][0]=='k2'
    alt=within(*args)[0]
    def label(name,x):return (name,*x[1:])
    fixed=alt if alt[-1]==base[0][-1] else variant('within',base[0][-1])(*args)[0]
    at_alt=base[0] if alt[-1]==base[0][-1] else variant('cross',alt[-1])(*args)[0]
    return [base[0],label('within',alt),label('within_fixed',fixed),label('cross_alt',at_alt)]
# Preserve training, validation and evaluation row identities for every variant.
src=inspect.getsource(C.batch)
src=change(src,"m=16000 if method=='k2' else 32000","m=16000")
src=change(src,"assert len(rows)==6 and len(sides)==10","assert len(rows)==8 and len(sides)==16")
ns=dict(C.__dict__);exec(src,ns)
def write(fn,rs):
    with (here/fn).open('w', newline='') as f:
        cw=csv.DictWriter(f,list(rs[0]),lineterminator='\n');cw.writeheader();cw.writerows(rs)
def run():
    ref={(int(z['trial']),z['hypothesis']):z for z in w.rows(C.repo/'followup/confirmation/records/w/rows.csv') if z['method']=='k2'}
    assert len(ref)==64
    start=time.perf_counter();r=[];s=[]
    w.analyze=combined
    try:
        for i in range(100,132):
            a,b=ns['batch'](i)
            for z in a:
                old=ref[i,z['hypothesis']]
                for k in ('q_train','q_eval','sim_train','sim_eval','scale_ids','scale_sha','ref_sha'):assert z[k]==old[k]
                if z['method']=='k2':
                    assert z['coef_sha']==old['coef_sha']
                    for k in ('lo','hi','truth','width','margin','ridge'):assert abs(z[k]-float(old[k]))<1e-12
            r.extend(a);s.extend(b)
            if (i-99)%4==0 or i==100:print(i,len(r),round(time.perf_counter()-start,1),flush=True)
    finally:w.analyze=original
    write('gram_trials.csv',r);write('gram_sides.csv',s)
if __name__=='__main__':
    with threadpool_limits(1):run()
