"""Run the nonlinear sensitivity study as a separate frozen algorithm."""
from data import *
import certificate as cert
import quadratic
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import argparse,csv,json

def job(arg):
    root,det,mu=arg
    cert.select=quadratic.select
    cert.apply=quadratic.apply
    p,q,_=inputs(root)
    rows=[]
    for t in range(20):
        X,Y,A,R,F,Q,V,c,i,iq=get(p,q,det,mu,t)
        for paired in (False,True):
            N=12000 if paired else 24000
            h=X[:N,3].clip(0,160)/160.
            L,U=[cert.certify(h,Y[:N],A[:N],R if paired else Y,F if paired else A,
                              Q,V,c,paired,s) for s in (-1,1)]
            truth=float(q['X'][:,3].astype(float).clip(0,160).mean())
            lo=max(0.,-L['readout']);hi=min(1.,U['readout'])
            empty=lo>hi
            if empty:lo,hi=0.,1.
            rows.append(dict(view=det,mu=mu,obs='mean_mSD',k=int(paired)+1,trial=t,
                        method='quadratic',radius=c['eps2'],p_bad=c['exception_hi'],target=truth,lo=160*lo,
                        hi=160*hi,width=160*(hi-lo),covered=int(160*lo<=truth<=160*hi),empty=int(empty),
                        selected_lo=L['amplitude'],selected_hi=U['amplitude'],
                        gap_lo=L['training_gap'],gap_hi=U['training_gap']))
    return rows

def task(arg):
    with threadpool_limits(limits=1):return job(arg)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('cache',type=Path)
    cli.add_argument('--dest',type=Path,default=Path('retest/quadratic.csv'))
    cli.add_argument('--workers',type=int,default=3)
    args=cli.parse_args()
    jobs=[(args.cache,v,mu) for mu in (200,0,140,40) for v in ('pf','calo')]
    with args.dest.open('x',newline='') as f,ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer=None
        for group in pool.map(task,jobs):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(group[0]))
                writer.writeheader()
            writer.writerows(group)
            print(group[0]['view'],group[0]['mu'],flush=True)
            f.flush()
