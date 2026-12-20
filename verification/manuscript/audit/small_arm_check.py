"""Check the smaller arm definitions against existing cache inputs before production.
No values from this shape and equivalence test enter the tracking comparison.
"""
from transport_widths import *
from retention import summarize
def check():
    regression()
    records=[]
    for c in ('p','c'):
        def view_(d,name):return np.column_stack([d[name+'_has'],d[name]])[:3250]
        with np.load(base/'merged_npz/g4_py8_nom_32k.npz') as a,np.load(base/'merged_npz/g4_py8_r1_10k.npz') as b:
            y=np.stack([view_(a,c+'200_'+s) for s in ['1','fhs','ind','fpu']])
            pilot={'X':a['X'][:250],'Y':y[None,:,:250]}
            x=a['X'][250:3250];z=view_(b,c+'200_1')[:750]
        w=pilot_rows(pilot)
        assert len(w)==4 and all(r['n_train']==75 and r['n_eval']==175 for r in w)
        a=estimate(x,y[:3,250:],z)
        assert len(a)==24 and all(q['data_fit']==187 and q['data_cert']==563 for q in a)
        t=[v for v in a if v['obs']=='mean_mSD']
        u={v['method']:v['width'] for v in t}
        ans=summarize(next(v for v in w if v['obs']=='mean_mSD'),u['k1_24k'],u['full_12k'],u['pu_12k'])
        assert all(ans[k]>=0 for k in ('full','single','overlay'))
        records.append(dict(channel=c,pilot=len(w),certified=len(a),fit=187,evaluation=563))
        print('small arm shape passed',c,flush=True)
    emit(out/'06/native/preflight.json',dict(controls=records,estimator=sha(code/'transport_widths.py')))
if __name__=='__main__':check()
