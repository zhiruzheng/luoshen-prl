"""S19 auxiliary-fold audit under the original core and a fresh disjoint-data comparison.
Recreate S22 two-fold keys independently of the separate 100-resplit ledger.
"""
from lab import *
from split_lineage import load_uids
import inspect,contextlib,io,collections
import replay_history as legacy
d=out/'07'
def overlap(u,v):return int(np.intersect1d(u,v).size)
def common(mu,j,n,trial):
    if trial=='disjoint':
        return np.random.default_rng(77000+10*mu+2).permutation(8329)[j*n:(j+1)*n]
    return np.random.default_rng(77000+10*mu+j).choice(8329,6000,False)[:n]
def decode22(mu,f,by):
    m=by[1][2000+12000*f:2000+12000*(f+1)]
    ref=by[3][4164*f:4164*f+1664];q=by[3][4164*f+1664:4164*(f+1)]
    w=by[4][2000*f:2000*f+2000]
    rng=np.random.default_rng(88000+10*mu+f)
    a=rng.binomial(625,.15);b=rng.binomial(1875,.15)
    alt=np.r_[np.r_[q[:625-a],w[:a]][rng.permutation(625)],
        np.r_[q[625-a:2500-a-b],w[a:a+b]][rng.permutation(1875)]]
    assert len(m)==12000 and len(ref)==1664 and len(q)==len(alt)==2500
    assert not overlap(q,ref) and not overlap(alt,ref)
    return dict(mc=m,reference=ref,null=q,alternative=alt)
def control22(by):
    a=load(release/'results/independent_qcd_ref/summary.json')['zero_overlap_twofold']
    b=load(base/'replay22/summary.json')['zero_overlap_twofold']
    rows=[];mx=0;nf=0
    for key,h in a.items():
        det,mu=key.split('_mu');mu=int(mu)
        folds=[decode22(mu,f,by) for f in range(2)]
        assert not overlap(np.concatenate(list(folds[0].values())),np.concatenate(list(folds[1].values())))
        for obs,rr in h.items():
            for v in rr:
                f=v['fold'];used=folds[f]
                for k in ['null_py8','alt_py8']:
                    q=used['null' if k=='null_py8' else 'alternative']
                    r=v[k];u=b[key][obs][f][k]
                    assert set(u)==set(r)
                    for col in r:
                        mx=max(mx,abs(float(u[col])-float(r[col])));nf+=1
                    rows.append(dict(det=det,mu=mu,fold=f,obs=obs,scenario=k,Q=digest(q),Q_tr=digest(q[:625]),Q_ce=digest(q[625:]),
                              mc=digest(used['mc']),ref=digest(used['reference']),between_overlap=0,within_ref_q=overlap(used['reference'],q),
                              **r))
    assert len(rows)==48 and mx<1.e-6 and set(a)==set(b)
    table(d/'S22_auxiliary_folds.csv',rows)
    print('S22 auxiliary',len(rows),nf,'maximum difference',mx)
    return dict(S22_rows=len(rows),S22_numeric_fields=nf,S22_max_abs_diff=mx)
def make_protocol(m,source,name,n):
    assert 'nQ_cert=4500' in source
    start=source.index('    # Also run zero-overlap')
    body=source[start:]
    assert body.count('nQ_cert=4500')==3 and body.count('Yq[:1500]')==1
    line='iq = rng_f.choice(len(X_r1), size=6000, replace=False)'
    assert body.count(line)==1
    newq=line
    if name=='disjoint':newq='iq = _disjoint[mu,f_i]'
    elif n==4164:newq=line+'[:4164]'
    body=body.replace(line,newq+'\n                _used.append((mu,obs,f_i,iq.copy()))')
    if n<6000:
        assert n==4164
        body=body.replace('nQ_cert=4500','nQ_cert=3123')
        for x in ('Hq','Yq'):
            for u,v in [(':1500',':1041'),('1500:','1041:')]:
                assert body.count(x+'['+u+']')==1
                body=body.replace(x+'['+u+']',x+'['+v+']')
    ns=dict(m.__dict__,_disjoint={(mu,j):common(mu,j,n,'disjoint') for j in [0,1] for mu in [40,140,200]},_used=[])
    src=source[:start]+body
    exec(compile(src,'<replayed_two_folds>','exec'),ns)
    return ns['_run_block3_chunk'],ns['_used']
def control19(by):
    legacy.init();m=legacy.m
    rawsrc=(legacy.snap/'experiments/run_inpac_v10_selective_pu.py').read_text(encoding='utf8')
    import ast
    ast1=next(v for v in ast.parse(rawsrc).body if isinstance(v,ast.FunctionDef) and v.name=='_run_block3_chunk')
    src=ast.get_source_segment(rawsrc,ast1)
    h=data('v10_selective_resimulation')['block3_phase3_4_100tr_budget']
    report=[];mx=0
    for name,n in [('original',6000),('shared',4164),('disjoint',4164)]:
        f,seen=make_protocol(m,src,name,n)
        for det in ['pf','calo']:
            for mu in [40,140,200]:
                with contextlib.redirect_stdout(io.StringIO()):
                    g=f((det,mu,0,0))['disjoint_folds']
                assert len(seen)==4
                idx=[common(mu,j,n,name) for j in range(2)]
                for k,obs,j,z in seen:assert k==mu and np.array_equal(z,idx[j])
                seen.clear()
                mcs=np.split(by[1][2000:26000],2)
                assert not overlap(*mcs)
                a,b=[by[3][order] for order in idx];nt=n//4
                pair=dict(shared_mc=overlap(*mcs),shared_target=overlap(a,b),
                          shared_training=overlap(a[:nt],b[:nt]),shared_cert=overlap(a[nt:],b[nt:]),
                          fit0_cert1=overlap(a[:nt],b[nt:]),fit1_cert0=overlap(b[:nt],a[nt:]))
                assert pair['shared_target']==sum(pair[k] for k in ('shared_training','shared_cert','fit0_cert1','fit1_cert0'))
                if name=='disjoint':assert not pair['shared_target']
                for obs,measure in g.items():
                    for r in measure:
                        j=r['fold']
                        if name=='original':
                            ref=h[f'{det}_mu{mu}']['disjoint_2fold_12k'][obs][j]
                            mx=max(mx,max(abs(ref[k]-v) for k,v in r.items()))
                        q=by[3][idx[j]]
                        report.append(dict(protocol=name,n=n,det=det,mu=mu,obs=obs,mc=digest(mcs[j]),target=digest(q),
                              tr=digest(q[:nt]),ce=digest(q[nt:]),**pair,**r))
        print(name,len(report),mx,flush=True)
    assert len(report)==72 and mx<1.e-7
    table(d/'S19_auxiliary_folds.csv',report)
    return dict(S19_max_width_diff=mx,S19_rows_per_protocol=len(report)//3,version=legacy.V)
if __name__=='__main__':
    by=load_uids()
    q=control22(by);q.update(control19(by))
    emit(d/'auxiliary_folds.json',q)
