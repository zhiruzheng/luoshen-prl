"""Primary and S14 index contracts for R4. Keep both truth conventions explicit."""
from lab import *
def initialize():
    global N,B,alt,primary,T,permuted
    N,V=inputs();B=V[0]
    primary=mix(B,V[3])
    g=np.random.default_rng(777)
    a=g.choice(len(B['X']),10200,False);b=g.choice(len(V[3]['X']),1800,False)
    alt={k:np.concatenate([B[k][a],V[3][k][b]]) for k in ['X','Y','uid']}
    permuted=g.permutation(12000)
    T=data('k2_delphes_showdown')
def grab(label,tr):
    if label=='S4':
        s,mc,ids=pick(cases[3],tr,N,primary);q=primary
    elif label in ['S14','S14P']:
        s=51000+97*tr;mc=np.random.default_rng(s).permutation(len(N['X']))[:32000]
        q=alt;ids=np.arange(len(q['Y'])) if label=='S14' else permuted
    else:raise ValueError(label)
    assert len(np.unique(mc))==32000 and len(np.unique(q['uid'][ids]))==12000
    d=dict(protocol=label,trial=tr,sim_seed=s,mc=digest(mc),obs=digest(q['uid'][ids]),**folds(mc,q['uid'][ids]))
    return N['X'][mc],N['Y1'][mc],N['Y2'][mc[:16000]],q['Y'][ids],q['X'],d
def target_vectors(x,bins=(0,20,28,36,44,52,62,72,84,98)):
    m=x[:,0]
    a=np.maximum(np.searchsorted(bins,m,side='right')-1,0)
    return np.column_stack([np.eye(10)[a],((m>=68)&(m<=92)).astype(float),np.clip(m,0,160)])
def hashweights(b):
    return digest(np.asarray(b),'<f8')
