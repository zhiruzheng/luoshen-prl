"""Same binned truth spectrum as each frozen tilt, uniform within each cell."""
from confirm_discrimination import where,W,fresh,np,table,read,sha,threadpool_limits
d=where.parents[1]/'08'
def cohort():
    reg=W.get_model();rows=[]
    for i,row in enumerate(read(where/'new_shards.csv')):
        p=fresh/'confirmation'/(row['name']+'.npz')
        assert sha(p)==row['features']
        with np.load(p,allow_pickle=False) as z:
            keep=z['has'][:,:2].all(1)&z['has2']
            x,y,v=[z[k][keep].astype(float) for k in ('X','Y','Y2')]
        assert len(x)==int(row['kept'])
        rows.append((x,y[:,0],v[:,0],W.apply(reg,x,y),W.apply(reg,x,v),np.full(len(x),i)))
    assert len(rows)==60 and sum(len(r[0]) for r in rows)==179992
    return [np.concatenate(a) for a in zip(*rows)]
def bins(x,h):
    levels=[]
    for size in (.5,1,2,5):levels.append(('mass_'+str(size),np.floor(h/size).astype('i8')))
    keys=[np.floor(h),np.floor(x[:,1]/25),np.floor(np.abs(x[:,5])/.4)]
    for k in (3,6):
        if k==6:keys.extend([np.floor(x[:,2]/.25),np.floor(x[:,3]/10),np.floor(x[:,4]/15)])
        z=np.unique(np.column_stack(keys),axis=0,return_inverse=True)[1].reshape(-1)
        levels.append(('coarse_'+str(k),z))
    return levels
def project(label,idx,values,cell_report=None):
    h,p,q,w,raw,clip=values
    m=idx.max()+1
    cnt=np.bincount(idx,minlength=m)
    if label=='different_event':
        use=cnt[idx]>=2
        idx=idx[use]
        h,p,q=h[use],p[use],q[use]
        w,raw,clip=w[:,use],raw[:,use],clip[:,use]
    else:assert label=='all'
    def group(y):return np.bincount(idx,weights=y,minlength=m)
    n=group(np.ones(len(h)));mass=group(h)
    r=group((p+q)*.5);rc=group((np.minimum(p,160)+np.minimum(q,160))*.5)
    a=[];maxerr=0.
    for side,z in enumerate(w):
        s=group(z)
        if label=='all':
            new=s[idx]/n[idx]
        else:
            new=(s[idx]-z)/(n[idx]-1)
        assert new.min()>0
        drift=np.abs(s-group(new)).sum()/(2*z.sum())
        assert drift<5.e-12
        maxerr=max(drift,maxerr)
        if cell_report is not None:
            ct,cr,cc=group(z*h),group(raw[side]),group(clip[side])
            for j in np.flatnonzero(n):
                cell_report.append(dict(sign=1-2*side,bin_low=int(j),n=int(n[j]),sum_w=s[j],
                    sum_h=mass[j],sum_y=r[j],sum_y_clip=rc[j],sum_wh=ct[j],sum_wy_cross=cr[j],sum_wy_clip_cross=cc[j]))
        a.append(np.array([np.sum(z*h),raw[side].sum(),clip[side].sum(),np.sum(new*h),
                np.sum(new*(p+q)*.5),np.sum(new*(np.minimum(p,160)+np.minimum(q,160))*.5)])/z.sum())
    t,y,yc,t0,y0,y0c=a[0]-a[1]
    return dict(fold=label,n=len(idx),cells=int(np.sum(n>0)),singleton=int(np.sum(cnt==1)),hist_tv=maxerr,
        truth=t,reco=y,truth_matched=t0,reco_matched=y0,truth_change=t0-t,reco_change=y0-y,
        clipped_reco=yc,clipped_matched=y0c,clipped_change=y0c-yc)
def main():
    x,p,q,j,k,group=cohort()
    h=np.clip(x[:,0],0,160);cells=bins(x,h)
    params=read(where.parent/'population_180.csv')
    base={(r['tilt'],r['mode']):r for r in read(where/'mass_comparison.csv')}
    hyp=[];reports=[];deletions=[]
    for row in read(where/'gap.csv'):
        tilt=row['tilt'];c=float(row['c'])
        t=float(next(s['control_strength'] for s in params if s['tilt']==tilt))
        for mode in ('residual','mass_control'):
            sides=[]
            for s in (1,-1):
                if mode=='residual':a,b,w,_=W.response(j,k,c,s)
                else:a=b=w=np.exp(s*t*h/160.)
                sides.append((w,(a*q+b*p)*.5,(a*np.minimum(q,160)+b*np.minimum(p,160))*.5))
            values=[h,p,q,*[np.stack(v) for v in zip(*sides)]]
            for label,idx in cells:
                key=dict(tilt=tilt,mode=mode,grid=label)
                for mapping in ('all','different_event'):
                    rec=[];primary=label=='mass_1' and mapping=='all'
                    data=project(mapping,idx,values,rec if primary else None)
                    if mapping=='all':
                        for s in ('truth','reco'):
                            assert abs(data[s]-float(base[tilt,mode][s+'_GeV']))<1.e-9
                    if primary:
                        reports+=[dict(**key,**z) for z in rec]
                        delete=[]
                        for b in range(60):
                            mask=group!=b
                            qd=project('all',idx[mask],[u[...,mask] for u in values])
                            delete.append(qd);deletions.append(dict(**key,omitted=b,**qd))
                        for name in ('reco','truth','truth_matched','reco_matched','truth_change','reco_change','clipped_change'):
                            u=np.array([r[name] for r in delete])
                            data[name+'_se']=np.sqrt(59.*np.var(u))
                        print(tilt,mode,'truth, reco, matched truth, matched reco, change, paired jackknife SE',
                              *[round(data[s],6) for s in ('truth','reco','truth_matched','reco_matched','reco_change','reco_change_se')],flush=True)
                    hyp.append(dict(**key,**data))
    assert len(hyp)==48 and len(deletions)==240
    table(d/'projection.csv',hyp);table(d/'projection_1GeV_cells.csv',reports);table(d/'projection_drop_shard.csv',deletions)
if __name__=='__main__':
    with threadpool_limits(1):main()
