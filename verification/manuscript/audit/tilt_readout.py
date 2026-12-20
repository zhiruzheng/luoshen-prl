"""Symmetrized mass comparisons on the separate threshold study. Descriptive follow-up only."""
from confirm_discrimination import where, W, fresh, np, table, read, sha, threadpool_limits
def run():
    reg=W.get_model()
    chosen=read(where/'new_shards.csv')
    truth=[];one=[];two=[];x=[];y=[];row=[]
    for i,z in enumerate(chosen):
        path=fresh/'confirmation'/(z['name']+'.npz')
        assert sha(path)==z['features']
        with np.load(path,allow_pickle=False) as f:
            ok=f['has'][:,:2].all(1)&f['has2']
            a,b,c=[f[k][ok].astype('f8') for k in ('X','Y','Y2')]
        truth.append(np.clip(a[:,0],0,160));one.append(b[:,0]);two.append(c[:,0])
        x.append(W.apply(reg,a,b));y.append(W.apply(reg,a,c));row.append(np.full(len(a),i))
    h,p,q,j,k,shard=[np.concatenate(x) for x in (truth,one,two,x,y,row)]
    assert len(h)==sum(int(r['kept']) for r in chosen)
    results=[];ledger=[]
    older=read(where.parent/'population_180.csv')
    for row in read(where/'gap.csv'):
        label=row['tilt'];st=float(row['c'])
        prev,=[z for z in older if z['tilt']==label]
        for mode in ('residual','mass_control'):
            data=[]
            for sign in (1,-1):
                if mode=='residual':a,b,w,_=W.response(j,k,st,sign)
                else:
                    t=float(prev['control_strength'])
                    a=b=w=np.exp(sign*t*h/160.)
                raw=(a*q+b*p)/2;tr=w*h
                tm=tr.sum()/w.sum();dm=raw.sum()/w.sum()
                it=(tr-tm*w)/w.mean();iy=(raw-dm*w)/w.mean()
                data.append((tm,dm,it,iy))
                for l in range(60):
                    r=shard==l
                    ledger.append(dict(tilt=label,mode=mode,sign=sign,shard=l,n=r.sum(),sum_w=w[r].sum(),
                            sum_truth=tr[r].sum(),sum_readout=raw[r].sum()))
            tm,dm,it,iy=[a-b for a,b in zip(*data)]
            if mode=='residual':assert abs(tm-float(row['gap']))<1.e-10
            def se(vec):return vec.std(ddof=1)/np.sqrt(len(vec))
            rec=dict(tilt=label,mode=mode,n=len(h),truth_GeV=tm,reco_GeV=dm,delta_GeV=tm-dm,
                  truth_se=se(it),reco_se=se(iy),delta_se=se(it-iy))
            print(label,mode,round(tm,5),round(dm,5),round(se(iy),6),flush=True)
            results.append(rec)
    table(where/'mass_receipts.csv',ledger);table(where/'mass_comparison.csv',results)
if __name__=='__main__':
    with threadpool_limits(1):run()
