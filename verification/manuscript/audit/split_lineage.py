"""Resolve the 1,200 S19/S22 resplits down to recovered batch/shard/event UIDs.
The split recipe plus seeds and per-fold hashes avoid duplicating ~1.4 GB of IDs.
"""
from lab import *
import gzip,collections
d=out/'07'
def load_uids():
    by=[[] for _ in range(6)]
    with gzip.open(d/'row_lineage.csv.gz','rt') as fp:
        for r in csv.DictReader(fp):
            j,k,i=int(r['batch']),int(r['shard']),int(r['ev_id'])
            uid=int(r['uid']);assert uid==j*10**6+k*1000+i
            if int(r['cache_row'])<0:continue
            assert int(r['cache_row'])==len(by[j])
            by[j].append(uid)
    assert list(map(len,by))==[0,26497,8081,8329,4015,4184]
    allids=np.concatenate(by[1:])
    assert np.unique(allids).size==51106
    return list(map(lambda x:np.asarray(x,dtype=np.int64),by))
def resolve(t,det,mu,i,by):
    seed=(220000+173*i if t==19 else 660000+211*i)+1000*mu+500*(det=='calo')
    rng=np.random.default_rng(seed);ix=rng.permutation(24497)[:24000]+2000
    assert np.unique(ix).size==24000 and ix.min()>=2000
    nom=by[1][ix]
    if t==19:
        r1=rng.choice(8329,6000,False);r3=rng.choice(8081,6000,False)
        a=rng.choice(8329,5100,False);b=rng.choice(4015,900,False);order=rng.permutation(6000)
        mix=np.r_[a,b+100000][order]
        ind={'r3':r3};targets={'r3':by[2][r3]}
        ref=by[3]
        h=1500
    else:
        p=rng.permutation(8329);ref=by[3][p[:3329]];r1=p[3329:]
        tr,ce=rng.binomial(1250,.15),rng.binomial(3750,.15);w=rng.permutation(4015)+100000
        mix=np.r_[np.r_[r1[:1250-tr],w[:tr]][rng.permutation(1250)],np.r_[r1[1250-tr:5000-tr-ce],w[tr:tr+ce]][rng.permutation(3750)]]
        ind={'ref':p[:3329]};targets={};h=1250
    alt=np.empty_like(mix);sel=mix>=100000
    alt[sel]=by[4][mix[sel]-100000];alt[~sel]=by[3][mix[~sel]]
    ind.update(nom24=ix,nom12=ix[:12000],r1=r1,alt=mix)
    targets.update(r1=by[3][r1],alt=alt)
    return seed,nom,ref,targets,ind,h
def budget(mu):
    q=data('v10_selective_resimulation')['cb_timing_benchmark']
    h=q['hard_scatter_g4_sec_stageB_mean'];b=q['by_mu'][str(mu)]['cb_ms_mean']/1000;g=q['pythia8_gen_ms_per_event']/1000
    return [int(12000*(2*h+2*b+z)/(h+2*b+z)) for z in (0,g)]
def main():
    by=load_uids();pilot=by[1][:2000];prev={};records=[];overlaps=[];hashes=0
    file=prior/'event_replay'/'G4_splits.csv'
    budgets={m:budget(m) for m in [40,140,200]}
    b=data('v10_selective_resimulation')['cb_timing_benchmark']['by_mu']
    hist={m:[b[str(m)][k] for k in ('equal_cpu_m_pu_det_only','equal_cpu_m_pu_incl_py8')] for m in budgets}
    assert hist=={40:[23843,23780],140:[23511,23452],200:[23281,23225]}
    results={}
    for z in read(file):
        t,det,mu,i=int(z['table']),z['det'],int(z['mu']),int(z['trial'])
        seed,nom,ref,targets,indices,h=resolve(t,det,mu,i,by)
        assert str(seed)==z['seed']
        for k,v in indices.items():assert digest(v)==z[k];hashes+=1
        if t==22:
            assert int(z['W_fit'])==(indices['alt'][:h]>=100000).sum()
            assert int(z['W_eval'])==(indices['alt'][h:]>=100000).sum()
        A=dict(table=t,det=det,mu=mu,trial=i,seed=seed,pilot=digest(pilot),ref_r1=digest(ref),n_ref=len(ref))
        m1,m2=budgets[mu]
        A.update(release_eqcpu=m1,historical_eqcpu=hist[mu][0] if t==19 else m1)
        if t==19:A.update(release_eqtot=m2,historical_eqtot=hist[mu][1])
        for n in ([12000,16000,18000,20000,22000,m1,m2,*hist[mu],24000] if t==19 else [12000,m1,24000]):
            A[f'n{n}_fit']=digest(nom[:n//4]);A[f'n{n}_cert']=digest(nom[n//4:n])
        overlap={}
        for k,x in targets.items():
            assert len(x)==4*h==len(np.unique(x))
            A[k+'_fit']=digest(x[:h]);A[k+'_cert']=digest(x[h:])
            n=np.intersect1d(ref,x,assume_unique=True).size;overlap[k+'_ref']=n
            assert n==({19:{'r3':0,'r1':6000,'alt':5100},22:{'r1':0,'alt':0}}[t][k])
        for k,x in dict(nom24=nom,nom12=nom[:12000],**targets).items():
            key=(t,det,mu,k)
            if key in prev:overlap[k+'_prev']=np.intersect1d(prev[key],x,assume_unique=True).size
            prev[key]=x
        overlaps.append(dict(table=t,det=det,mu=mu,trial=i,**overlap))
        records.append(A)
    assert len(records)==len({(x['table'],x['det'],x['mu'],x['trial']) for x in records})==1200
    table(d/'splits_by_uid_both_versions.csv',records);table(d/'overlaps.csv',overlaps)
    for t in [19,22]:
        rows=[z for z in overlaps if z['table']==t]
        results[str(t)]={}
        for k in rows[1]:
            if '_' not in k:continue
            x=[r[k] for r in rows if k in r]
            results[str(t)][k]=dict(n=len(x),lo=min(x),mean=np.mean(x),hi=max(x))
    print(hashes,'index hashes verified',results['19']['nom24_prev'],results['22']['nom24_prev'])
    emit(d/'split_both_versions.json',dict(source_sha=sha(file),verified_hashes=hashes,splits=len(records),overlap=results,release_and_S22=budgets,original_S19=hist))
if __name__=='__main__':main()
