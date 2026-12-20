"""Independent histogram and Bayes checks plus a finite-pool calculation."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.stats import binom
import ibu_transfer as test

def inverse_count(n,p):
    k=np.arange(1,n+1)
    logp=binom.logpmf(k,n,p)
    pmf=np.exp(logp-logp.max())
    return np.sum(pmf/k)/pmf.sum()

def check():
    # Known truth after efficiency correction, including a lost category.
    a=np.array([[.8,.0,.2],[.0,.25,.75]])
    np.testing.assert_allclose(test.ibu(a,np.array([.7,.3]),np.array([80.,25.])),[.5,.5])
    a=np.array([[.4,.3,.3],[.2,.6,.2]])
    truth=np.array([.36,.64])
    np.testing.assert_allclose(test.ibu(a,truth,truth@a[:,:2]),truth)
    for matrix in (np.array([[.5,0.,.5],[.7,0.,.3]]),np.array([[.5,.5,0.],[0.,0.,1.]])):
        try:test.ibu(matrix,truth,np.ones(2))
        except ValueError:pass
        else:raise AssertionError('unidentified bin')
    assert np.array_equal(test.bins(np.array([-1.,0.,10.,20.,30.,40.,60.,80.,160.,999.])),[0,0,1,2,3,4,5,6,6,6])

def posterior(counts,observations):
    # Columns are truth. Form posterior probabilities explicitly on each step.
    col=counts.sum(axis=0)
    passed=counts[:7]/col[None,:]
    p=col/col.sum()
    for _ in range(4):
        joint=passed*p
        post=joint/joint.sum(axis=1)[:,None]
        mass=(observations[:,None]*post).sum(0)/passed.sum(0)
        p=mass/mass.sum()
    return p

def verify(cache,out):
    z=np.load(cache/'g4_py8_nom_32k.npz')
    q=np.load(cache/'g4_py8_r1_10k.npz')
    x=np.clip(z['X'][2000:,3].astype('f8'),0,160)
    edges=np.array([10,20,30,40,60,80])
    truth=np.digitize(x,edges)
    mid=np.array([5,15,25,35,50,70,120])
    p=np.bincount(truth)/len(truth)
    data=np.load(out/'aggregate_draws.npz')
    resp=data['response'];values=data['estimates']
    with (out/'budget.csv').open() as f:
        ns={(int(x['mu']),x['arm']):int(x['hard_events']) for x in csv.DictReader(f)}
    g=np.random.default_rng(20261220)
    m=max(ns.values())
    samples=[(g.integers(24497,size=m),g.integers(4,size=m),g.integers(8329,size=6000)) for i in range(8)]
    entries=[]
    def digitize(d,key,offset=0):
        return np.where(d[key+'_has'][offset:],np.digitize(d[key][offset:,3],edges),7)
    v_error=0; r_error=0
    for j,(v,mu) in enumerate(test.SETTINGS):
        key=v[0]+str(mu)+'_'
        cells=np.column_stack([digitize(z,key+tag,2000) for tag in ['1','fhs','fpu','ind']])
        obs=digitize(q,key+'1')
        for k,arm in enumerate(test.ARMS):
            n=ns[mu,arm]
            partner={'full':[3,2,1,0],'overlay':[1,0,3,2],'overlay12':[1,0,3,2],'single':[0,1,2,3]}[arm]
            for b,(idx,o,d) in enumerate(samples):
                ix,ori=idx[:n],o[:n]
                second=np.take(partner,ori)
                yy=np.concatenate([cells[ix,ori],cells[ix,second]])
                c=np.histogram2d(yy,np.tile(truth[ix],2),bins=[np.arange(9),np.arange(8)])[0]/2
                measured=(c/c.sum(0)).T
                r_error=max(r_error,np.max(abs(measured-resp[j,k,b])))
                cond=np.array([x[ix][truth[ix]==i].mean() for i in range(7)])
                for condition,qq in enumerate((obs,obs[d])):
                    result=posterior(c,np.bincount(qq,minlength=8)[:7])
                    v_error=max(v_error,np.max(abs(np.array([result@mid,result@cond])-values[j,k,b,condition])))
            # Conditional on truth bin, Z is a cluster average of two one-hot
            # vectors, or just one one-hot vector (identical partner).
            exact=0.
            for i,w in enumerate(p):
                h=cells[truth==i]
                mean=np.bincount(h.ravel(),minlength=8)/h.size
                e_norm2=.5+.5*(h==h[:,partner]).mean()
                exact+=w*(e_norm2-mean@mean)*inverse_count(n,w)
            centered=resp[j,k]-resp[j,k].mean(0)
            tr=np.sum(centered**2*p[None,:,None],axis=(1,2))*len(centered)/(len(centered)-1)
            mc=tr.std(ddof=1)/np.sqrt(len(tr))
            entries.append(dict(view=v,mu=mu,arm=arm,analytic=exact,bootstrap=tr.mean(),mcse=mc,z=(tr.mean()-exact)/mc))
    print('Independent matrix and mass errors',r_error,v_error)
    print('Max |MC z|',max(abs(row['z']) for row in entries))
    assert r_error<1e-12 and v_error<1e-11
    assert max(abs(row['z']) for row in entries)<5
    test.write(out/'analytic_check.csv',entries)
if __name__=='__main__':
    check()
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    verify(args.cache,args.out)
