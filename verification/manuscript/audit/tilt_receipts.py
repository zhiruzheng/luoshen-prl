"""Build compact, test-block moment receipts for the two frozen tilt experiments."""
from witness_blocks import *
def run():
    model=get_model();results=[]
    for cut in (180,210):
        recorded=read(rootw/f'population_{cut}.csv')
        for j in range(13,18):
            h,z1,z2,y2,uid,_=cohort(cut,[j],model)
            for label,c in targets.items():
                r=next(x for x in recorded if x['tilt']==label)
                assert float(r['c'])==c
                for s in (+1,-1):
                    first,second,weight,emp=response(z1,z2,c,s)
                    prod=first*second;key='plus' if s==1 else 'minus'
                    threshold=float(r['plus_lower'])/160 if s==1 else 1-float(r['minus_upper'])/160
                    log=np.log1p(.95*weight*((h if s==1 else 1-h)-threshold))
                    results.append(dict(cut=cut,block=j,tilt=label,sign=key,n=len(h),c=c,uid=digest(uid),
                        V=float(weight.sum()),VV=float(weight@weight),U=float(prod.sum()),UU=float(prod@prod),
                        Vh_GeV=float(160*weight@h),first=float(first.sum()),first_h_GeV=float(160*first@h),
                        first_m_reco=float(first@y2[:,0]),log_at_limit=float(log.sum()),h_min=h.min(),h_max=h.max()))
            print('reduced',cut,j,len(h),flush=True)
    assert len(results)==40
    table(rootw/'moments_by_block.csv',results)
if __name__=='__main__':
    with threadpool_limits(1):run()
