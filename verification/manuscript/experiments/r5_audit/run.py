"""Run with python run.py /path/to/merged_npz. Never read hidden HW truth for fitting."""
from data import *
from certificate import certify
from pathlib import Path
import argparse,json,csv
from threadpoolctl import threadpool_limits

def run(root,out,trials):
    p,q,audit=inputs(root)
    out.mkdir(exist_ok=False,parents=True)
    manifest={'audit':audit,'B':B,'alpha_CI':.04,'alpha_cal':.01,'trials':trials}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with (out/'trials.csv').open('w',newline='') as stream:
        writer=None
        for det in ('pf','calo'):
            for mu in (200,140,40,0):
                for t in range(trials):
                    X,Y,A,R,F,Q,V,c,i,iq=get(p,q,det,mu,t)
                    for col,name in ((3,'mean_mSD'),(0,'mean_mass')):
                        for paired in (False,True):
                            N=12000 if paired else 24000
                            h=X[:N,col].clip(0,160)/160.
                            L,U=[certify(h,Y[:N],A[:N],R if paired else Y,F if paired else A,
                                         Q,V,c,paired,s) for s in (-1,1)]
                            truth=float(q['X'][:,col].astype(float).clip(0,160).mean())
                            for key in ('positive','readout','online_prior','online_readout'):
                                lo=max(0.,-L[key]);hi=min(1.,U[key])
                                empty=lo>hi
                                if empty:lo,hi=0.,1.
                                d=dict(view=det,mu=mu,obs=name,k=int(paired)+1,trial=t,method=key,
                                       radius=c['eps2'],p_bad=c['exception_hi'],target=truth,lo=160*lo,
                                       hi=160*hi,width=160*(hi-lo),covered=int(160*lo<=truth<=160*hi),empty=int(empty),
                                       selected_lo=L['amplitude'] if 'readout' in key else 0.,
                                       selected_hi=U['amplitude'] if 'readout' in key else 0.,
                                       gap_lo=L['training_gap'],gap_hi=U['training_gap'])
                                if writer is None:
                                    writer=csv.DictWriter(stream,fieldnames=list(d))
                                    writer.writeheader()
                                writer.writerow(d)
                stream.flush()
                print(det,mu,'done',flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('cache',type=Path)
    cli.add_argument('--out',type=Path,default=Path('retest'))
    cli.add_argument('--trials',type=int,default=20)
    args=cli.parse_args()
    with threadpool_limits(limits=1):run(args.cache,args.out,args.trials)
