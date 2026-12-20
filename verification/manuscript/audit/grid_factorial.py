"""Factor S19 into integer budget and training-only multiplier grid on the same release code.
No changes to any paper files, inputs, core modules on disk, or archived results.
"""
from lab import *
import concurrent.futures,inspect,time,collections,gzip
os.environ['LUOSHEN_G4_RUN_ROOT']=str(base)
select_version('release')
import inpac_certifier_core as core
import run_inpac_v10_selective_pu as m
d=out/'07'/'factorial'
stamp=':'.join(sha(p) for p in [__file__,core.__file__,m.__file__])
old_sizes={40:(23843,23780),140:(23511,23452),200:(23281,23225)}
def initial_grid(r1,r2,center,B,half_range,m,delta):
    if r1 is r2:
        v=max(float(np.var(r1,ddof=1)),1e-6)
    else:
        v=max(float(np.mean((r1-center)*(r2-center))),1e-5)
    base=B/(2*np.sqrt(v))
    return tuple(max(1e-4,base*c) for c in (.5,.75,1.,1.35,1.8))
buffer=[]
def both(fn):
    def check(*a,**kw):
        assert a[0]=='chi2_zeroslack'
        released=fn(*a,**kw)
        prev=core._quadratic_candidates
        try:
            core._quadratic_candidates=initial_grid
            orig=fn(*a,**kw)
        finally:core._quadratic_candidates=prev
        buffer.append((orig,released))
        return released
    return check
def collect(t,obs,reg,sc,target,ref,ans):
    def bounds(vals):
        return max(0.,vals[.05]['lo'])*sc,min(1.,vals[.05]['hi'])*sc,max(0.,vals.get(.10,vals[.05])['lo'])*sc
    assert len(buffer)==len(ans)-1
    for tag,v in ans.items():
        if tag=='flci_24k':old=v
        else:
            a,b=buffer.pop(0);old=bounds(a);assert v==bounds(b)
        m._matrix.append((t,obs,reg,tag,target,ref,*old,*v))
    assert not buffer
def init():
    m._load_globals()
    for k in ('certify_unified_k2','certify_archival_s1_coupled'):
        setattr(m,k,both(getattr(m,k)))
    s=inspect.getsource(m._run_block3_chunk)
    s=s[:s.index('    # Also run zero-overlap')]
    s=s[:s.index('                for m, (lo, hi, lo1s) in res_t.items():')]
    s+='                _collect(t,obs,reg,sc,th,th_py8,res_t)\n'
    s=s.replace('("pu_24k", 24000),','("pu_24k", 24000),\n        ("pu_ocpu", _sizes[mu][0]), ("pu_otot", _sizes[mu][1]),')
    assert 'pu_ocpu' in s
    m._sizes=old_sizes;m._collect=collect
    exec(s.replace('def _run_block3_chunk','def _factors'),m.__dict__)
def job(j):
    det,mu,start,stop=j;path=d/f'{det}_{mu}_{start}.gz'
    if path.exists():
        with gzip.open(path,'rt') as f:assert f.readline().strip()==stamp
        return str(path)
    tm=time.time();m._matrix=[]
    m._factors(j)
    assert len(m._matrix)==(stop-start)*4*4*13 and not buffer
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.gz')
    with gzip.open(tmp,'wt',newline='') as f:
        f.write(stamp+'\n');csv.writer(f).writerows(m._matrix)
    tmp.replace(path)
    print(j,round(time.time()-tm,1),flush=True)
    return str(path)
def analyze():
    from aggregate_stage_b import originals
    _,scr=originals()
    history=data('v10_selective_resimulation')['block3_phase3_4_100tr_budget']
    groups=collections.defaultdict(list);release_err=[];archive_err=[]
    for det in ('pf','calo'):
        for mu in (40,140,200):
            for start in range(0,100,10):
                path=d/f'{det}_{mu}_{start}.gz'
                release_chunk=load(base/'S19'/f'{det}_{mu}_{start}_{start+10}.json')
                with gzip.open(path,'rt') as f:
                    assert f.readline().strip()==stamp
                    for row in csv.reader(f):
                        t,obs,reg,arm=row[:4];t=int(t)
                        target,ref,l0,h0,b0,l1,h1,b1=map(float,row[4:])
                        for old_budget in (0,1):
                            if old_budget and arm in ('pu_eqcpu','pu_eqtot'):continue
                            if not old_budget and arm in ('pu_ocpu','pu_otot'):continue
                            tag={'pu_ocpu':'pu_eqcpu','pu_otot':'pu_eqtot'}.get(arm,arm)
                            v=(det,mu,obs,reg,tag)
                            for cand,l,h,b in [('old',l0,h0,b0),('release',l1,h1,b1)]:
                                assert l<=h
                                width=h-l
                                groups[v,old_budget,cand].append((t,width,l<=target<=h,reg=='r4_excl' and b>ref,reg=='r4_excl' and (l>ref or h<ref)))
                                if old_budget and cand=='old':archive_err.append(abs(width-scr[v][t]))
                                if not old_budget and cand=='release':release_err.append(abs(width-release_chunk['rec'][obs][reg][arm]['w'][t-start]))
    assert len(archive_err)==len(release_err)==105600
    assert len(groups)==1056*4
    records=[];totals=collections.Counter()
    for v in sorted(scr):
        det,mu,obs,reg,arm=v
        ref=history[f'{det}_mu{mu}']['by_obs'][obs][reg][arm]
        row=dict(det=det,mu=mu,obs=obs,reg=reg,method=arm)
        for tag,old,cand in [('A',1,'old'),('B',1,'release'),('C',0,'old'),('D',0,'release')]:
            x=groups[v,old,cand]
            assert [e[0] for e in x]==list(range(100))
            row[tag+'_w']=np.mean([e[1] for e in x])
            for i,k in enumerate(['cov','excl_1s','excl_2s'],2):
                row[tag+'_'+k]=sum(e[i] for e in x)
                if tag=='A':totals['historical_count_mismatches']+=int(row[tag+'_'+k]!=ref[k])
        for name,k1,k2 in [('grid_only','A','B'),('budget_only','A','C'),('both','A','D'),('budget_after_grid','B','D')]:
            totals[name+'_changed_counts']+=int(any(row[k1+'_'+e]!=row[k2+'_'+e] for e in ['excl_1s','excl_2s']))
            totals[name+'_changed_widths']+=int(abs(row[k1+'_w']-row[k2+'_w'])>1e-7)
        records.append(row)
    table(d.parent/'S19_factors.csv',records)
    z=dict(design='A historical grid and budget; B release grid; C release budget; D both release',
        rows_per_arm=len(archive_err),max_width_error_vs_historical=max(archive_err),max_width_error_vs_release=max(release_err),**totals)
    emit(d.parent/'S19_factors.json',z);print(z)
if __name__=='__main__':
    if sys.argv[1]=='analyze':analyze()
    elif sys.argv[1]=='smoke':
        init();m._matrix=[];m._factors(('pf',200,0,1));assert len(m._matrix)==208;print(len(m._matrix))
    else:
        jobs=[(det,mu,i,i+10) for i in range(0,100,10) for mu in (200,140,40) for det in ('pf','calo')]
        with concurrent.futures.ProcessPoolExecutor(int(sys.argv[1]),initializer=init) as e:list(e.map(job,jobs))
        analyze()
