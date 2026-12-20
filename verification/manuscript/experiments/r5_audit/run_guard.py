from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,os
from threadpoolctl import threadpool_limits
import json
def one(job):
    cache,path,out,view,mu=job
    sys.path.insert(0,str(path/'experiments'))
    sys.path.insert(0,str(path/'src'))
    import run_inpac_v10_selective_pu as runner
    runner.MERGED_DIR=cache
    with threadpool_limits(limits=1):
        meta=runner._load_globals()
        key,data=runner._run_block4b_combo((view,mu))
        out.mkdir(exist_ok=True,parents=True)
        runner.write_json(out/(key+'.json'),dict(meta=meta,results=data))
        return key,data['mean_mSD']['bet1_guard']['full_12k']
if __name__=='__main__':
    if os.environ.get('LUOSHEN_CORE_DIR'):raise ValueError('unset LUOSHEN_CORE_DIR')
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs=[(Path(sys.argv[1]),Path(sys.argv[2]).resolve(),Path(sys.argv[3]),view,mu) 
              for mu in (200,140,40) for view in ('pf','calo')]
        for x in pool.map(one,jobs):print(x,flush=True)
