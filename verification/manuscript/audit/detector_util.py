"""Standalone Linux Geant4 runs with per-process resource accounting."""
from lab import *
import concurrent.futures,subprocess,resource,time,tempfile,shutil,gzip,struct,io,lzma,re,tarfile
inputs=Path(os.environ['BASE'])
BIN=root/'compute'/'bin'
E=Path(os.environ.get('LS_SECONDARY','secondary'))
SEALED=E/'sealed'/load(root/'sealed'/'MB'/'transfer.json')['key']
dest=out/'06'/'native'
dest.mkdir(exist_ok=True,parents=True)
M=read(out/'07'/'minbias.csv')
S=read(out/'07'/'shards.csv')
library=read(out/'07'/'library_inputs.csv')
def read_tsv(path):
    with Path(path).open(encoding="utf-8-sig",newline='') as stream:
        reader=csv.DictReader(stream,delimiter='\t')
        assert 'ev_id' in reader.fieldnames or 'event' in reader.fieldnames
        data=list(reader)
        assert data and all(None not in r and None not in r.values() for r in data)
        return data
def restore(name,temp):
    path=temp/name
    with lzma.open(SEALED/(name+'.xz')) as source,path.open('xb') as f:
        shutil.copyfileobj(source,f,512*1024)
    assert sha(path)==next(i['sha256'] for i in library if i['name']==name)
    return path
def invoke(tag,command,work,env=None):
    envvar=dict(os.environ)
    for k in ('LS_STOP','LS_STUDY','LD_PRELOAD'):envvar.pop(k,None)
    if env:envvar.update(env)
    start=time.monotonic()
    path=work/(tag+'.log')
    with path.open('xb') as fd:
        p=subprocess.Popen(command,stdout=fd,stderr=subprocess.STDOUT,cwd=work,env=envvar)
        pid,code_,r=os.wait4(p.pid,0)
        p.returncode=os.waitstatus_to_exitcode(code_)
    text=path.read_text(errors='ignore')
    if p.returncode:
        raise RuntimeError((tag,p.returncode,text[-850:]))
    note=dict(tag=tag,wall=time.monotonic()-start,usr=r.ru_utime,sys=r.ru_stime,maxrss_kb=r.ru_maxrss,log_sha=sha(path))
    match=re.search(r'DONE mode=(\w+) cut_mm=([\d.]+) events=(\d+) g4_calls=(\d+) g4_sec=([\d.]+) sec_per_g4_call=([\d.]+) total_wall_sec=([\d.]+)',text)
    if match:
        mode,cut,n,calls,g4,rounded,total=match.groups()
        note.update(mode=mode,cut=float(cut),n_read=int(n),calls=int(calls),g4_s=float(g4),event_wall=float(total))
        m=re.search(r'OCCUPANCY accepted=(\d+) calo_checks=(\d+) nmb=(\d+)',text)
        if m:note.update(accepted=int(m[1]),calo_checks=int(m[2]),nmb=int(m[3]))
    return note
def generate(work,tag,mode,n,seed,mev=False):
    path=work/(tag+'.hepmc')
    if mode=='minbias':args=[BIN/('mb_mev' if mev else 'minbias'),str(n),str(seed),path]
    elif mev:args=[BIN/'monash_mev',mode,str(n),str(seed),path]
    else:args=[inputs/'generator',mode,str(n),str(seed),path,'default','default',work/(tag+'.truth')]
    q=invoke('gen_'+tag,args,work,{'LD_PRELOAD':str(inputs/'lib/libpythia8.so')})
    q.update(mode=mode,n_gen=n,seed=seed,hepmc=sha(path),hepmc_unit=('MEV' if mev else 'GEV'))
    return path,q
def make_mb(work,hepmc,n,seed,tag='mb',exe='transport'):
    f=work/(tag+'.bin')
    q=invoke('sim_'+tag,[BIN/exe,'minbias',hepmc,f,str(n),str(seed),'130.0475','1.0'],work)
    q.update(exe=exe,calls=n,g4_seed=int(seed),mb_sha=sha(f),bytes=f.stat().st_size)
    if exe=='transport':q['occ_sha']=sha(Path(str(f)+'.occ'))
    return f,q
def detector(work,tag,prog,mode,hepmc,lib,n,gseed,C,option='stock',stop=None,cut='1.0'):
    path=work/(tag+'.tsv')
    env={'LS_STUDY':option}
    if stop is not None:env['LS_STOP']=str(stop)
    q=invoke(tag,[BIN/prog,mode,hepmc,lib,path,str(n),str(gseed),str(C),str(cut)],work,env)
    q.update(program=prog,protocol=option,detector_base=int(gseed),calibration=float(C),tsv_sha256=sha(path))
    return path,q
def wall(ledger):
    return dict(cpu_s=sum(z['usr']+z['sys'] for z in ledger),sum_process_wall_s=sum(z['wall'] for z in ledger),
             hard_calls=sum(z.get('calls',0) for z in ledger if z.get('mode') in ['pair_pu','single_pu']))
def diff(a,b,tag):
    x,y=read_tsv(a),read_tsv(b);assert len(y)>=len(x)
    # The early pilot has the second shower before the zero-PU JES copy
    # and predates the JES copies at positive pileup. Align by field name.
    cols=list(y[0])
    added={f'{p}{mu}_j_{f}' for mu in (40,140,200) for p in 'cp'
           for f in ('has','m','pt','tau21','msd','nconst','abseta')} if tag=='historical_pilot' else set()
    assert set(x[0])==set(cols)|added and not (added&set(cols))
    assert all(u['ev_id']==v['ev_id'] for u,v in zip(x,y))
    mat=np.array([[float(u[k])-float(v[k]) for k in cols]for u,v in zip(x,y)])
    result=[]
    for p in ['g']+[k.rsplit('_',1)[0] for k in cols if k.endswith('_has') and not k.startswith('g_')]:
        chosen=[cols.index(p+'_'+k) for k in ['has','m','pt','tau21','msd','nconst','abseta']]
        err=np.abs(mat[:,chosen])
        result.append(dict(tag=tag,view=p,n=len(x),equal_rows=int(np.all(err==0,axis=1).sum()),
            exact_fields=int(np.sum(err==0)),fields=err.size,**{f'max_{k}':v for k,v in zip(('has','m','pt','tau21','msd','nconst','abseta'),err.max(0))}))
    return result
def store_small(p,tag):
    target=dest/'replay'/tag
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(p)==sha(target)
    else:shutil.copyfile(p,target)
def validate():
    ledger=[];comp=[]
    marker=dest/'control_check.json'
    if marker.exists():
        r=load(marker)
        if r['instrumentation_pass'] and r['binary']==sha(BIN/'transport') and r['stock']==sha(BIN/'geant'):return r
        raise ValueError('Nonmatching prior validation')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='detector_smoke_') as tmp:
        work=Path(tmp)
        pilot=restore('pilot_monash_20.hepmc',work)
        regen,note=generate(work,'regen','monash',20,99001);ledger.append(note)
        print('pilot original/recreated SHA equal:',sha(pilot)==sha(regen),flush=True)
        mb,gen=generate(work,'min','minbias',200,88001,mev=True);ledger.append(gen)
        lib,sim=make_mb(work,mb,200,88101);ledger.append(sim)
        snapshot=Path(str(lib)+'.occ')
        print('200 minimum bias',sim,flush=True)
        stock,ss=detector(work,'stock','geant','pair_pu',pilot,lib,5,91001,130.0475);ledger.append(ss)
        probe,ps=detector(work,'instrumented','transport','pair_pu',pilot,lib,5,91001,130.0475);ledger.append(ps)
        # This equality compares two fresh runs. No archived value enters the gate.
        assert stock.read_bytes()==probe.read_bytes()
        comp.extend(diff(stock,inputs/'server/geant4_fullsim/smoke_pair_pu5.tsv','historical_pilot'))
        linked,ls=detector(work,'linked','transport','pair_pu',pilot,snapshot,5,91001,130.0475,'linked');ledger.append(ls)
        ctrl=read_tsv(stock);obs=read_tsv(str(linked)+'.views')
        ncompare=0
        for r in obs:
            if r['model']!='0':continue
            idx=int(r['event']);j,k=int(r['shower']),int(r['overlay'])
            mu=int(r['mu'])
            view=({(1,1):'1',(2,1):'2'} if mu==0 else {(1,1):'1',(2,2):'ind',(1,2):'fhs',(2,1):'fpu'})[j,k]
            for name,container in [('pf','p'),('calo','c')]:
                for c in ['has','m','pt','tau21','msd','nconst','abseta']:
                    a=float(r[name+'_'+c]);b=float(ctrl[idx][f'{container}{mu}_{view}_{c}'])
                    assert abs(a-b)<=5.2e-6,(idx,mu,j,k,name,c,a,b)
                    ncompare+=1
        assert ncompare==5*(2+3*3)*14
        print('matched packed-vs-original at native storage precision',ncompare,flush=True)
        fresh,fs=detector(work,'new_keys','transport','pair_pu',pilot,snapshot,5,65098721,126.4436,'smoke',5);ledger.append(fs)
        assert fs['accepted']==5 and fs['calo_checks']>0 and fs['calls']==10
        views=read_tsv(str(fresh)+'.views')
        assert len(views)==5*(2+3*4)*6
        assert all(float(r['hs_loss'])==float(r['pu_loss'])==0 for r in views if r['mu']=='0')
        aux,ax=detector(work,'aux','transport','single_pu',pilot,snapshot,20,65098721,126.4436,'aux',2);ledger.append(ax)
        auxrows=read_tsv(str(aux)+'.views')
        assert len(auxrows)==2*2*4 and set(t['overlay'] for t in auxrows)=={'1','2'}
        assert all(t['shower']=='1' for t in auxrows)
        for path in (stock,probe,linked,Path(str(linked)+'.views'),Path(str(fresh)+'.views')):store_small(path,path.name)
        q=dict(instrumentation_pass=True,stock=sha(BIN/'geant'),binary=sha(BIN/'transport'),pilot_original=sha(pilot),pilot_regenerated=sha(regen),
               packed_stock_fields=ncompare,stock_instrumented_identical=True,n_new_views=len(views),all_0pu_pass=True,
               held_legacy_mb=False,calo_checks=fs['calo_checks'],pilot_comparison=comp,ledger=ledger)
        emit(marker,q)
        print('GATE passed',ncompare,fs,flush=True)
        return q
def archive_replay():
    # Independent of the fresh tracking extension. The real archived library is restored only here.
    res=[];jobs=[]
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='legacy_') as temporary:
        tmp=Path(temporary)
        saved=restore('shared_ev_0.hepmc',tmp)
        logdir=inputs/'server/geant4_fullsim/condor_a1/logs'
        a='\n'.join(k for f in logdir.glob('cut*.out') for k in f.read_text(errors='ignore').splitlines() if k.startswith('CUT='))
        for cut,C in [('0.5',130.8276),('1.0',125.5906),('2.0',122.4017)]:
            assert f'CUT={cut} SHARD=0 CHCAL={C}' in a
            lab='matched_cut_'+cut
            f=dest/'replay'/(lab+'.tsv')
            receipt=f.with_suffix('.json')
            if receipt.exists():
                z=load(receipt);assert sha(f)==z['tsv_sha256']
            else:
                fresh,z=detector(tmp,lab,'geant','pair_pu',saved,'NONE',20,81000,C,cut=cut)
                assert z['calls']==40
                store_small(fresh,f.name);emit(receipt,z)
            jobs.append(z)
            res+=diff(f,inputs/'server/geant4_fullsim/cut_audit_shards'/f'cut_{cut}_s0.tsv',lab)
            print('same-file transport',cut,round(z['g4_s'],2),'s',flush=True)
        table(dest/'paired_control_same_hepmc.csv',res)
        library=restore('mb_lib_20k.bin',tmp)
        for b,j,mev in [(1,0,True),(1,151,True),(1,319,True),(3,0,True),(4,0,True),(5,0,True),(1,0,False)]:
            key=f'b{b}_{j:03d}'
            label=key+('_mev' if mev else '_gev')
            row=next(z for z in S if int(z['batch'])==b and int(z['shard'])==j)
            local=dest/'replay'/(label+'.tsv')
            receipt=dest/'replay'/(label+'.json')
            if local.exists() and receipt.exists():
                a=load(receipt);assert sha(local)==a[1]['tsv_sha256'];jobs+=a;continue
            with tempfile.TemporaryDirectory(dir=temporary,prefix=label) as scratch:
                wk=Path(scratch)
                inp,r=generate(wk,'hs',row['generator'].lower(),int(row['n_raw']),int(row['gen_seed']),mev=mev)
                ref=out/'07'/'explicit_mev' if mev else out/'07'
                assert r['hepmc']==load(ref/'truth_replay'/(key+'.json'))['hepmc']
                path,z=detector(wk,label,'geant',row['mode'],inp,library,4,int(row['detector_base']),126.4436)
                assert z['calls']==4*(2 if b==1 else 1)
                store_small(path,local.name);emit(receipt,[r,z]);jobs.extend([r,z])
                print('Stock subset',label,z['calls'],z['g4_s'],flush=True)
    emit(dest/'historical_stock_run.json',dict(binary=sha(BIN/'geant'),jobs=jobs,**wall(jobs)))
