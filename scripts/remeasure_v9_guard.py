"""V9 replay, single-process shards. No generation, no timing substitution."""
from pathlib import Path
import sys,os,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
if os.environ.get('LUOSHEN_CORE_DIR'):raise ValueError('clear LUOSHEN_CORE_DIR')
from threadpoolctl import threadpool_limits
import numpy as np
import run_inpac_v9_geant4_closure as v
from luoshen_checks import write_json,require,audit_pools,load_cache,cache_digest

def run(a):
    names=dict(nom='g4_py8_nom_32k',r1='g4_py8_r1_10k',r2='g4_py8_a14_5k',
               r3='g4_hw7_pair_10k',zw='g4_py8_zw_5k')
    paths={k:a.cache/(name+'.npz') for k,name in names.items()}
    pools={k:load_cache(f,k in ('nom','r3')) for k,f in paths.items()}
    provenance=audit_pools(pools)
    source={f.name:cache_digest(f) for f in list(paths.values())+[Path(__file__),Path(v.__file__),
        ROOT/'src/inpac_certifier_core.py',ROOT/'src/luoshen_checks.py',ROOT/'experiments/run_inpac_step1_autopsy_and_obs_k2.py']}
    v._G.update(pools,n_pilot=2000)
    for j,(view,mu) in enumerate((d,n) for d in ['pf','calo'] for n in [0,40,140,200]):
        if j%a.workers!=a.index:continue
        dst=a.out/f'{view}_mu{mu}.json'
        require(not dst.exists(),'choose a new destination')
        rows=[]
        for t in range(20):
            t_id,det,m,row=v._run_blind_trial((t,view,view[0],mu))
            require((t_id,det,m)==(t,view,mu),'mismatched trial')
            n=0
            for key,values in row.items():
                if key=='crn_meta':continue
                for obs,data in values.items():
                    for method in ('k1','k2','fl'):
                        lo,hi,w=(data[method+'_'+s] for s in ('lo','hi','w'))
                        require(0<=lo<hi and np.isclose(hi-lo,w),'invalid interval')
                    n+=1
            require(n==25,'missing observable')
            row['trial']=t
            rows.append(row)
        write_json(dst,dict(source=source,provenance=provenance,det=det,mu=m,trials=rows))
        print('completed',dst,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--index',type=int,default=0)
    a=p.parse_args()
    require(0<=a.index<a.workers<=8 and ROOT/'results' not in [a.out.resolve(),*a.out.resolve().parents],'invalid partition or output')
    with threadpool_limits(limits=1):run(a)
