from lab import *
fresh=Path(os.environ.get('LS_FRESH','secondary/fresh'))
def load_group(prefix,kind='nominal'):
    d=fresh/kind
    lines=(out/'plans'/('independent.jobs' if kind=='nominal' else 'variation.jobs')).read_text().strip().splitlines()
    needed=[l for l in lines if l.startswith(prefix+'_')]
    if not needed:raise ValueError(prefix)
    full=[];notes=[]
    for uncut in needed:
        key=uncut.split()[0]
        note=load(d/(key+'.json'));f=d/(key+'.npz')
        assert note['command']==uncut and note['features']==sha(f)
        with np.load(f,allow_pickle=False) as hdr:x=dict(hdr)
        n=note['n']
        assert len(x['X'])==n and all(np.isfinite(x[k]).all() for k in ('X','Y','ptHat'))
        x['uid']=note['gen']*10000+np.arange(n,dtype=np.int64)
        full.append(x);notes.append(note)
    a={k:np.concatenate([v[k] for v in full]) for k in full[0]}
    assert len(a['uid'])==len(np.unique(a['uid']))
    mask=a['has'][:,:2].all(axis=1)&a.get('has2',True)
    assert mask.sum()==sum(z['kept'] for z in notes)
    obs={k:(v[mask].astype('f8') if k in ['X','Y','Y2','var'] else v[mask]) for k,v in a.items()}
    if kind=='nominal':
        # The intervention is the generator setting. A few reported event-level
        # pTHat values lie just under it. Retain them and report a separate count.
        threshold=float(prefix.split('_')[1])
        assert all(tuple(map(float,z['actual_cut']))==(threshold,66.,116.) for z in notes)
        assert np.min(obs['ptHat'])>0
    return obs,notes
