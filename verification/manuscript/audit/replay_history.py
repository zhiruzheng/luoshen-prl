"""Reconstruct S19 with the earliest public V10.1 code before the later guard changes."""
from lab import *
import subprocess,inspect,operator,gzip,concurrent.futures,time,io,collections
V='2986fbbb78c735148bfc59227d2a661c81c1f42c'
here=out/'07';snap=root/'compute'/'v10_orig'
def stage():
    records=[]
    files=['src/inpac_certifier_core.py']+['experiments/'+f+'.py' for f in ['run_inpac_v9_geant4_closure','run_inpac_v10_selective_pu','run_inpac_step1_autopsy_and_obs_k2','run_inpac_q4_info_limit_audit']]
    for f in files+['results/real_cpp_v10_selective_resimulation.json','results/real_cpp_v9_geant4_closure.json']:
        b=subprocess.check_output(['git','-C',str(release),'show',V+':'+f])
        path=snap/f
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert path.read_bytes()==b
        else:path.write_bytes(b)
        records.append(dict(path=f,V10=sha(path),V112=sha(release/f),saved_server=sha(old/path.name) if (old/path.name).is_file() else None))
        if f.startswith('results/'):assert b==(release/f).read_bytes()
    table(here/'source_identity.csv',records)
def init():
    global m
    os.environ['LUOSHEN_G4_RUN_ROOT']=str(base)
    sys.path[:0]=[str(snap/'experiments'),str(snap/'src')]
    import run_inpac_v10_selective_pu as m
    for z in ['inpac_certifier_core','run_inpac_v9_geant4_closure','run_inpac_v10_selective_pu']:
        assert snap in Path(sys.modules[z].__file__).resolve().parents
    m._load_globals()
    src=inspect.getsource(m._run_block3_chunk)
    before='                    sl_r["w"].append(hi - lo)'
    assert src.count(before)==1
    src=src.replace(before,before+'\n                    _rows.append((det,mu,t,reg,obs,m,th,th_py8,lo,hi,lo1s if reg=="r4_excl" else None))')
    exec(src.replace('def _run_block3_chunk','def _observed_chunk'),m.__dict__)
def work(j):
    key=f'{j[0]}_{j[1]}_{j[2]:02d}'
    path=here/'historical_chunks'/(key+'.json')
    if path.exists():return str(path)
    start=time.time();m._rows=[]
    r=m._observed_chunk(j)
    assert len(m._rows)==(j[3]-j[2])*176
    assert len(set(x[:6] for x in m._rows))==len(m._rows)
    checked=collections.defaultdict(lambda:[[],0,0,0])
    for d,mu,i,reg,obs,arm,t,p,l,h,o in m._rows:
        assert np.all(np.isfinite([t,p,l,h])) and l<=h
        z=checked[obs,reg,arm]
        z[0].append(h-l);z[1]+=int(l<=t<=h)
        if reg=='r4_excl':
            z[2]+=int(o>p);z[3]+=int(p<l or p>h)
    for (obs,reg,arm),values in checked.items():
        assert values==[r['rec'][obs][reg][arm][k] for k in ('w','cov','excl_1s','excl_2s')]
    emit(path,{'rows':m._rows,'chunk':r})
    print(j,len(m._rows),round(time.time()-start,1),flush=True)
    return str(path)
def compare(a):
    arc=data('v10_selective_resimulation')['block3_phase3_4_100tr_budget']
    rel=load(prior/'event_replay'/'S19.json')
    rows=[]
    for k,x in a.items():
        for obs,u in x['by_obs'].items():
            for reg,g in u.items():
                for arm,y in g.items():
                    q=arc[k]['by_obs'][obs][reg][arm];r=rel[k]['by_obs'][obs][reg][arm]
                    z=dict(dataset=k,obs=obs,reg=reg,method=arm)
                    for v in ['w_mean','w_sd','cov','excl_1s','excl_2s','eta_cert_vs_k1_pct']:
                        if v in q:
                            z[v]=q[v];z['history_'+v]=y[v];z['release_'+v]=r[v]
                    rows.append(z)
    assert len(rows)==1056
    table(here/'S19_threeway.csv',rows)
    for run in ['history','release']:
        s={k:max(abs(a[k]-a[run+'_'+k]) for a in rows if k in a) for k in ['w_mean','w_sd','cov','excl_1s','excl_2s','eta_cert_vs_k1_pct']}
        s['changed_exclusion_cells']=sum(any(a[z]!=a[run+'_'+z] for z in ['excl_1s','excl_2s']) for a in rows)
        print(run,s);emit(here/f'S19_{run}_max.json',s)
if __name__=='__main__':
    stage()
    jobs=[(d,mu,i,i+10) for i in range(0,100,10) for mu in [200,140,40] for d in ['pf','calo']]
    if 'smoke' in sys.argv:
        init();work(jobs[0]);sys.exit(0)
    with concurrent.futures.ProcessPoolExecutor(int(sys.argv[1]),initializer=init) as ex:
        paths=list(ex.map(work,jobs))
    init()
    a=m._merge_block3_chunks([load(f)['chunk'] for f in paths])
    with gzip.open(here/'S19_history_intervals.csv.gz','wt',encoding='utf-8',newline='') as fh:
        wr=csv.writer(fh);wr.writerow('det mu trial reg obs method truth py8 lo hi lo_one_sided'.split())
        for f in paths:wr.writerows(load(f)['rows'])
    compare(a)
