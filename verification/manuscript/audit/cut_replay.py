from lab import *
import argparse,time
from concurrent.futures import ProcessPoolExecutor
dst=out/'03'
def init(ver):
    global R,N,A,oldref,version
    select_version(ver);version=ver
    import run2_methods as R
    n,a=inputs()
    n['uid']=np.arange(len(n['X']))
    z=pool('nom');z['Y1']=z['Y']
    N=[n,z];A=[a[0],pool('r1')]
    oldref={t:R.H(np.vstack([n['X'],a[0]['X']]) if t==7 else a[0]['X'],t).mean() for t in [7,10]}
def job(p):
    sim,bg,case,t=p
    f=dst/'splits'/f'{version}_{sim}_{bg}_{case}_{t}.csv'
    if f.exists():return
    n=N[sim];b=A[bg];w=R.get_signal(case)
    R.setup(n);target=R.mixture(b,w,t)
    ref=R.H(np.vstack([n['X'],b['X']]) if t==7 else b['X'],t).mean()
    rows=[]
    for i in range(20):
        r=R.evaluate(t,i,target,oldref[t],n['uid'])
        r.update(version=version,mc_regenerated=sim,bg_regenerated=bg,case=case,own_ref=float(ref),margin_own=r['lower']-ref,
                 exclude_own=int(r['lower']>ref or r['upper']<ref))
        if t==7 and i==0 and sim==bg==1 and case=='zw180w':
            z=R.evaluate(t,i,target,oldref[t],n['uid'],slow=True)
            assert z['lower']==r['lower'] and z['upper']==r['upper']
        rows.append(r)
    table(f,rows)
    print(p,sum(a['exclude'] for a in rows),sum(a['exclude_own'] for a in rows),flush=True)
def summarize(complete=False):
    s=[]
    for f in sorted((dst/'splits').glob('*.csv')):
        a=read(f)
        assert len(a)==20
        q={k:a[0][k] for k in ('version','mc_regenerated','bg_regenerated','case','tab','ref','own_ref','truth','shift','pool_merged')}
        for col in ['margin','width','margin_own']:q[col]=np.mean([float(r[col]) for r in a])
        for col in ['exclude','exclude_own']:q[col]=sum(int(r[col]) for r in a)
        s.append(q)
    table(dst/('component_full.csv' if complete else 'old_and_regenerated.csv'),s)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--version',choices=['historical','release'],default='release');ap.add_argument('--jobs',type=int,default=2)
    ap.add_argument('--complete',action='store_true')
    args=ap.parse_args()
    jobs=[(sim,bg,c,t) for sim,bg in [(1,1),(1,0),(0,1),(0,0)] for c in ['zw180w','zw180','fresh','zw210','zw210w','hard'] for t in [7,10] if args.complete or sim==bg or c in ['zw180','zw180w','fresh']]
    if args.jobs==1:
        init(args.version)
        for task in jobs:job(task)
    else:
        with ProcessPoolExecutor(args.jobs,initializer=init,initargs=(args.version,)) as ex:list(ex.map(job,jobs))
    summarize(args.complete)
