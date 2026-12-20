"""Verify and compact the new detector runs. The analysis reads the predeclared prefix only."""
from lab import *
from stage_b_evidence import seeds,splitmix
from g4_jobs import jobs
import collections,tarfile,gzip,struct,io
root2=Path(os.environ.get('LS_SECONDARY','secondary'))
def tier(n):
    if n not in (1,2,4,8):raise ValueError(n)
    return out/'06'/'native'/f'tier_{n}'
def domain(key,i,tag,draw):
    return splitmix(key^splitmix((i<<24)^(tag<<12)^draw))
FIELDS=('has','m','pt','tau21','msd','nconst','abseta')
def vector(r,name):
    z=np.asarray([r[name+'_'+a] for a in FIELDS],dtype=float)
    assert z[0] in (0,1) and np.isfinite(z).all()
    return z
def view(r):
    return tuple(int(r[x]) for x in ['event','mu','shower','overlay','model'])
def draw_list(b):
    z=np.frombuffer(b,dtype='<u4')
    i=0;a={}
    while i<len(z):
        n=int(z[i])
        if n<3 or i+1+n>len(z):raise ValueError('draw length')
        k=tuple(map(int,z[i+1:i+4]))
        p=z[i+4:i+1+n]
        assert k not in a and np.all((p>>8)<20000) and np.all((p&255)<72)
        a[k]=p;i+=n+1
    assert i==len(z)
    return a
def readfile(j):
    name=j['name']
    src=(root/'compute' if j['i']>=320 else root2)/'transport'/'tracking'
    note=load(src/(name+'.json'))
    assert note['storage']==('local' if j['i']>=320 else 'secondary')
    p=src/(name+'.tar.xz')
    assert note['plan']==j and note['sha']==sha(p)
    assert note['det']['accepted']==j['keep'] and note['det']['nmb']==20000
    assert note['det']['calls']==j['draws']*j['keep']
    with tarfile.open(p,'r:xz') as f:
        a={m.name:f.extractfile(m).read() for m in f if m.isfile()}
    assert set(a)==set(note['component_hashes']) and all(hashlib.sha256(v).hexdigest()==note['component_hashes'][k] for k,v in a.items())
    truth=list(csv.DictReader(io.StringIO(a['obs.tsv'].decode()),delimiter='\t'))
    rows=list(csv.DictReader(io.StringIO(a['obs.tsv.views'].decode()),delimiter='\t'))
    selected=sorted(set(int(row['event']) for row in rows))
    assert len(selected)==j['keep'] and len(truth)==note['det']['n_read']
    assert min(selected)>=0 and max(selected)==len(truth)-1
    # Transport is selected at native double precision. The TSV rounds to 5 places.
    for i,q in enumerate(truth):
        ok=q['g_has']=='1';pt=float(q['g_pt']);eta=float(q['g_abseta'])
        if i in selected:assert ok and pt>=150 and eta<=2
        else:assert not ok or pt<=150 or eta>=2
    assert len(rows)==note['nviews']
    mapping={view(r):r for r in rows};assert len(mapping)==len(rows)
    heps=[a['event.sha'][k:k+32] for k in range(0,len(a['event.sha']),32)]
    assert len(heps)==j['generate']
    return note,truth,selected,mapping,draw_list(a['obs.tsv.draws']),heps
def extract(n):
    folder=tier(n);folder.mkdir(exist_ok=True,parents=True)
    wanted=jobs()[:80*n]
    batches=collections.defaultdict(list)
    for p in wanted:batches[p['arm']].append(p)
    stats=collections.defaultdict(collections.Counter);ids=set();pairs=set();keys=set();versions=set()
    costs=[];per_job=[]
    def key(v):
        if v in keys:raise ValueError('duplicate generated key')
        keys.add(v)
    with gzip.open(folder/'uid_keys.csv.gz','wt',encoding='utf8',newline='') as fh:
        report=csv.writer(fh)
        report.writerow('uid arm ordinal h_digest word1 word2 tracker1 word3 word4 tracker2 overlay1 loss1 overlay2 loss2'.split())
        for arm,shards in batches.items():
            size=sum(x['keep'] for x in shards);pilot=arm=='pilot'
            y=np.full((6 if pilot else 4,4 if pilot else 3 if arm=='double' else 2 if arm=='single' else 1,size,7),np.nan,dtype='f4')
            calo=np.full_like(y[:1],np.nan)
            slots=[(1,1),(1,2),(2,2),(2,1)][:y.shape[1]]
            uid=np.zeros(size,dtype='<i8');truth=np.zeros((size,6),dtype='f4')
            t=0
            for j in shards:
                note,x,good,r,draws,events=readfile(j)
                versions.add(note['version']);a=note['det'];b=note['gen'];S=j['shower']
                assert not ids.intersection(events) and len(set(events))==len(events)
                ids.update(events)
                costs.append(dict(arm=arm,job=j['name'],storage=note['storage'],gen=j['gen'],shower=S,gen_events=b['n_gen'],used=a['accepted'],
                     calls=a['calls'],hard_wall=a['g4_s'],event_wall=a['event_wall'],process_wall=a['wall'],cpu=a['usr']+a['sys'],
                     gen_wall=b['wall'],gen_cpu=b['usr']+b['sys'],nviews=note['nviews'],bytes=note['bytes'],
                     hepmc_sha=b['hepmc'],tar=note['sha'],draws_sha=note['component_hashes']['obs.tsv.draws']))
                assert len(draws)==sum((7 if pilot and ii<5 else 2 if arm!='data' else 1) for ii in range(len(good)))
                part=collections.defaultdict(collections.Counter)
                for z,ie in enumerate(good):
                    assert int(x[ie]['ev_id'])==ie
                    uid[t]=j['gen']*10000+ie
                    truth[t]=vector(x[ie],'g')[1:]
                    assert truth[t,5]<=2.00001
                    codes=[]
                    for q in range(1,3):
                        if q>j['draws']:codes+=['','',''];continue
                        w1,w2,h=seeds(S,2*ie+q)
                        assert (w1,w2) not in pairs;pairs.add((w1,w2));key(h)
                        tr=domain(S,ie,0x41,q);key(tr)
                        codes.extend([w1,w2,tr])
                    for q in range(1,3):
                        if q==2 and arm=='data':codes+=['',''];continue
                        po=domain(S,ie,0x50+200,q);ko=domain(S,ie,0x180+200,q)
                        codes.extend([po,ko])
                    report.writerow([uid[t],arm,ie,events[ie].hex(),*codes])
                    for mu in ([0,40,140,200] if pilot and z<5 else [200]):
                        extra=mu>0 and arm!='data'
                        for k in [1,2] if extra else [1]:
                            key(domain(S,ie,0x50+mu,k));key(domain(S,ie,0x180+mu,k))
                        for v,(sh,ov) in enumerate(slots):
                            if mu==0 and ov==2:continue
                            particles=draws[ie,mu,ov]
                            tr0=domain(S,ie,0x41,sh)
                            w1,w2,_=seeds(S,2*ie+sh)
                            nominal=r[ie,mu,sh,ov,0]
                            central=vector(nominal,'calo')
                            if mu==200:calo[0,v,t]=central
                            priorloss=(-1,-1)
                            for model in range(y.shape[0]):
                                h=r.pop((ie,mu,sh,ov,model))
                                assert int(h['word1'])==w1 and int(h['word2'])==w2 and int(h['track_seed'])==tr0
                                assert int(h['view_seed'])==domain(S,ie,0x50+mu,ov)
                                assert int(h['occ_seed'])==domain(S,ie,0x180+mu,ov)
                                assert len(particles)==int(h['actual_mu'])
                                assert np.array_equal(vector(h,'calo'),central)
                                pf=vector(h,'pf')
                                if mu==200:y[model,v,t]=pf
                                loss=(int(h['hs_loss']),int(h['pu_loss']))
                                if model in (0,3) or mu==0:assert loss==(0,0)
                                if model<=2:
                                    assert all(l>=p for l,p in zip(loss,priorloss));priorloss=loss
                                if model==2:assert loss==(int(h['hs_colliding']),int(h['pu_colliding']))
                                if mu==0:assert np.array_equal(vector(nominal,'pf'),pf)
                                # Only the same first shower and overlay enter the response summary.
                                if sh!=1 or ov!=1:continue
                                g=part[mu,model];g['events']+=1;g['draws']+=len(particles)
                                g['accepted']+=int(pf[0]>0 and pf[2]>=150)
                                g['pf_sd_sum']+=pf[4];g['pf_m_sum']+=pf[1]
                                for group in ['hs','pu']:
                                    for k in ('n','colliding','loss','pt','lost_pt','neighbors'):
                                        name=group+'_'+k
                                        g[name]+=float(h[name])
                    t+=1
                assert not r
                for (mu,model),a in part.items():
                    stats[arm,mu,model].update(a)
                    per_job.append(dict(job=j['name'],arm=arm,mu=mu,model=model,**a))
            assert t==len(uid) and np.isfinite(y).all() and np.isfinite(calo).all()
            np.savez_compressed(folder/(arm+'.npz'),X=truth,Y=y,calo=calo,uid=uid)
            print('verified',arm,size,'first',uid[0],flush=True)
    assert len(versions)==1 and len(pairs)==5750*n and len(ids)==8000*n
    summary=[]
    for (arm,mu,model),g in stats.items():
        z=dict(arm=arm,mu=mu,model=model,**g,pass_fraction=g['accepted']/g['events'])
        for ig in ['hs','pu']:
            for f,e,h in [('loss_frac','loss','n'),('lost_pt_frac','lost_pt','pt')]:
                if g[ig+'_'+h]>0:z[ig+'_'+f]=g[ig+'_'+e]/g[ig+'_'+h]
        summary.append(z)
    table(folder/'response.csv',summary);table(folder/'response_jobs.csv',per_job)
    table(folder/'timings.csv',costs)
    emit(folder/'verification.json',dict(plan_hash=sha(code/'g4_jobs.py'),applied_shower_tuples=len(pairs),
         event_digests=len(ids),distinct_draw_keys=len(keys),version=versions.pop(),jobs=len(wanted),units=n,
         total_cpu_h=sum(q['gen_cpu']+q['cpu'] for q in costs)/3600,hard_total=sum(q['calls'] for q in costs)))
if __name__=='__main__':extract(int(sys.argv[1]))
