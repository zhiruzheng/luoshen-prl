"""Complete a fixed subset of the already scheduled fits while the original drivers advance.
No additional replicates, changes of estimator or new event generation. Each file is keyed
by the original job. The sequential drivers validate and reuse it for aggregation.
"""
from pathlib import Path
import os,sys,time
def b5_tail():
    import b5_replay as B
    data,bundles,truth=B.materials()
    fn=B.numerical_worker(bundles)
    k='wb_ucb_m'
    assert B.roles[-1]==k
    for j in range(8):
        dst=B.dst/'refits'/f'{k}_{j}.json'
        job=B.task(10000+97*j+sum(map(ord,k))%500,k,j)
        if dst.exists():
            prior=B.load(dst);assert prior['job']==list(job) and prior['data']==data[k]
            continue
        t=time.time()
        key,inc,z=fn(job)
        assert key==k and inc==(j==0) and len(z)==10+int(j==0) and B.np.isfinite(z).all()
        if dst.exists():assert B.np.allclose(B.load(dst)['est'],z,atol=1e-10,rtol=0)
        else:B.emit(dst,dict(job=job,est=z,data=data[k],source=B.sha(B.src),core=B.sha(B.core.__file__)))
        print(k,j,round(time.time()-t,2),flush=True)
def modern_tail():
    import refit_modern as M
    for j in range(10,15):
        t=time.time()
        out=M.fit(4,j)
        assert out['trial']==4 and out['code_b']==60+j
        print(4,j,round(time.time()-t,2),flush=True)
if __name__=='__main__':
    if os.name=='nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    {'b5':b5_tail,'modern':modern_tail}[sys.argv[1]]()
