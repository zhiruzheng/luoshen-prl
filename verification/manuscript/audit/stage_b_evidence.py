"""Read-only reconstruction from the retrieved production files, preserving raw row ordinals."""
from lab import *
import re,io,tarfile,gzip,collections,statistics,math,ast,time
dest=out/'07'
src=root/'sealed/INPAC'
sets={1:('py8_nom_32k','nom',320,100,2,'Monash'),2:('hw7_pair_10k','hw7',100,100,2,'Herwig7'),
      3:('py8_r1_10k','r1',50,200,1,'Monash'),4:('py8_zw_5k','zw',25,200,1,'ZW'),5:('py8_a14_5k','a14',25,200,1,'A14')}
def archive():
    a=load(src/'pull_status.json');f=src/a['file']
    if a['stage']!='received' or sha(f)!=a['sha256']:raise ValueError('sealed archive integrity')
    inventory={q['path']:q for q in load(src/'inventory.json') if q['chosen']}
    seen=set()
    with tarfile.open(f,'r|gz') as tf:
        for mem in tf:
            assert mem.isfile()
            body=tf.extractfile(mem).read()
            if mem.name=='inventory.json':
                assert body==(src/'inventory.json').read_bytes()
                continue
            assert mem.name.startswith('raw/')
            name=mem.name[4:];m=inventory[name]
            assert name not in seen and m['size']==len(body) and hashlib.sha256(body).hexdigest()==m['sha256']
            seen.add(name);yield name,body,m
    assert seen==set(inventory)
def splitmix(x):
    mask=(1<<64)-1
    x=(x+0x9e3779b97f4a7c15)&mask
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
    x=((x^(x>>27))*0x94d049bb133111eb)&mask
    return x^(x>>31)
def seeds(base,n):
    h=splitmix(base^splitmix(n))
    g=splitmix(h^0x243f6a8885a308d3)
    return (h&0x7fffffff)+1,(g&0x7fffffff)+1,h
def six(mat,columns,k):
    has=(mat[:,columns[k+'_has']]==1)&(mat[:,columns[k+'_pt']]>=150.)
    y=mat[:,[columns[k+'_'+c] for c in ('m','pt','tau21','msd','nconst','abseta')]].astype(np.float32)
    return has,y
def stats(x):
    return dict(n=len(x),mean=float(np.mean(x)),sd=float(np.std(x,ddof=1)),minimum=float(np.min(x)),maximum=float(np.max(x)),total=float(sum(x)))
def get_formula(text,key):
    match=re.search(r'(?m)^'+key+r'_SEED=\$\(\((\d+) \+ SHARD \* (\d+) \+ (\d+)\)\)',text)
    if not match:raise ValueError('Unexpected worker seed expression')
    return list(map(int,match.groups()))
def parse_time(s):
    fields=re.findall(r'Usr (\d+) (\d+):(\d+):(\d+), Sys (\d+) (\d+):(\d+):(\d+)\s+-\s+Run Remote Usage',s)
    assert len(fields)==1
    return sum(int(t)*w for t,w in zip(fields[0],[86400,3600,60,1]*2))
def condor(k,roll,blob):
    ar=[]
    for block in blob.strip().split('\n...\n'):
        h=re.match(r'(?m)^(\d+)\s+\((\d+)\.(\d+)\.(\d+)\)\s+(\d+/\d+\s+\d+:\d+)',block.strip())
        if not h:continue
        code,cluster,proc,sub,stamp=h.groups()
        if code not in ('004','005'):continue
        ok=code=='005'
        if ok:assert 'Normal termination (return value 0)' in block
        ar.append(dict(batch=k,rolling=roll,cluster=int(cluster),process=int(proc),stamp=stamp,success=int(ok),
            remote_cpu_s=parse_time(block),phase='completed' if ok else 'evicted'))
    return ar
def ast_eq(code,other,names):
    def tree(s):
        return {a.name:ast.dump(a) for a in ast.parse(s).body if isinstance(a,ast.FunctionDef)}
    u=tree(code);v=tree(other)
    return {k:(k in u and k in v and u[k]==v[k]) for k in names}
def analyze():
    dest.mkdir(exist_ok=True,parents=True)
    work={};log={};files={};npz={};cond=[];rawv10=[];metadata={};times=[]
    for name,z,m in archive():
        if name.startswith('stage_b/'):
            if name.endswith('.sh'):
                k=int(re.search(r'w_b(\d)_',name).group(1));t=z.decode()
                label,prefix,ns,n,v,kind=sets[k]
                assert f"{label}/{prefix}_" in t
                assert ('pair_pu ' if v==2 else 'single_pu ') in t and '126.4436 1.0 0 20000' in t
                work[k]=(get_formula(t,'HW' if k==2 else 'PY'),get_formula(t,'G4'),m['sha256'])
            elif name.endswith('.log'):
                k=int(re.search(r'b([1-5])',Path(name).name).group(1))
                cond+=condor(k,int('roll_' in name),z.decode(errors='ignore'))
            elif name.endswith('.out'):
                k,j=map(int,re.search(r'b(\d+)_(\d+)\.out',name).groups())
                t=z.decode(errors='ignore')
                matches=re.findall(r'DONE mode=(pair_pu|single_pu) cut_mm=([0-9.]+) events=(\d+) g4_calls=(\d+) g4_sec=([0-9.]+) sec_per_g4_call=([0-9.]+) total_wall_sec=([0-9.]+)',t)
                assert len(matches)==1,(k,j,len(matches));mode,cut,num,calls,sec,rounded,total=matches[0]
                assert int(num)==sets[k][3] and int(calls)==sets[k][3]*sets[k][4] and float(cut)==1
                assert 'Loaded Geant4 MinBias library: 20000 events' in t
                gen=re.findall('PYTHIA8_100_SEC=([0-9.]+)',t)
                assert (k,j) not in log
                log[k,j]=dict(out_sha=m['sha256'],g4_s=float(sec),printed_s_per_call=float(rounded),g4_calls=int(calls),event_loop_s=float(total),
                     gen_s=float(gen[0]) if len(gen)==1 else None,cut_mm=float(cut),mode=mode,mb_records=20000)
            elif name.endswith('.tsv'):
                label=Path(name).parts[1];k=next(k for k,s in sets.items() if s[0]==label)
                j=int(Path(name).stem.split('_')[-1])
                assert (k,j) not in files
                # Stream temporary compressed blocks, never write a second raw dataset.
                import zlib
                files[k,j]=(zlib.compress(z,1),m['sha256'])
        elif name.startswith('merged_npz/') and name.endswith('.npz'):
            assert sha(base/name)==m['sha256']
            npz[Path(name).stem]=m['sha256']
        elif name.startswith('v10_shards/') and name.endswith('.json'):
            raw= json.loads(z)
            if raw['kind']=='b3':
                r=raw['data'];spec=raw['spec']
                assert spec==['b3',r['det'],r['mu'],r['t_start'],r['t_end']]
                rawv10.append((raw['idx'],r,m['sha256']))
        elif name in ('run_inpac_v10_selective_pu.py','run_inpac_v9_geant4_closure.py'):
            p=root/'compute'/'v10_orig'/'experiments'/name
            metadata[name]=dict(sha=m['sha256'],byte_equal_old=sha(p)==m['sha256'],
                function_equal=ast_eq(z.decode(),p.read_text(encoding='utf-8'),['df_extract_6d','absorbing_design_mats','safe_g_range'] if 'v9' in name else ['_run_block3_chunk','_merge_block3_chunks']))
        elif name.startswith('real_cpp_v') and name.endswith('.json') and (release/'results'/name).is_file():
            metadata[name]=dict(sha=m['sha256'],byte_equal_archive=m['sha256']==sha(release/'results'/name))
    assert len(work)==len(npz)==5 and len(files)==len(log)==520 and set(files)==set(log)
    assert len(rawv10)==60
    emit(dest/'production_versions.json',metadata)
    table(dest/'attempts.csv',cond)
    totals=[];traces=[];keys=[];proof=[]
    with gzip.open(dest/'production_trials.csv.gz','wt',encoding='utf8',newline='') as fo:
        wr=csv.writer(fo);wr.writerow('det mu trial reg obs method width'.split())
        for idx,r,h in sorted(rawv10):
            for obs,regs in r['rec'].items():
                for reg,arms in regs.items():
                    for arm,a in arms.items():
                        assert len(a['w'])==10
                        for i,w in enumerate(a['w']):
                            wr.writerow((r['det'],r['mu'],r['t_start']+i,reg,obs,arm,w))
                        proof.append(dict(shard=idx,sha=h,det=r['det'],mu=r['mu'],start=r['t_start'],reg=reg,obs=obs,method=arm,
                           n=len(a['w']),hit=a['cov'],exclude1=a['excl_1s'],exclude2=a['excl_2s'],sum_width=sum(a['w'])))
    table(dest/'production_chunks.csv',proof)
    energy=[];jobs=[];identity=[];uv=set();showers=set();tracks=set();pile=set();heads=set()
    for k,(label,pfx,numsh,sz,v,kind) in sets.items():
        F,G,script=work[k]
        fname='g4_'+label
        with np.load(base/'merged_npz'/(fname+'.npz'),allow_pickle=False) as cache:
            orig={q:cache[q] for q in cache.files}
        expected=npz[fname]
        assert int(orig['n_raw'])==numsh*sz
        n=0;cross=0;firstword_collisions=0;unrounded=[]
        for j in range(numsh):
            buf,hh=files.pop((k,j))
            raw=zlib.decompress(buf);tab=raw.split(b'\n',1)
            cols=tab[0].decode().rstrip().split('\t');ci={key:t for t,key in enumerate(cols)}
            mat=np.loadtxt(io.BytesIO(tab[1]),delimiter='\t',ndmin=2)
            assert mat.shape==(sz,len(ci)) and np.isfinite(mat).all() and np.array_equal(mat[:,0],np.arange(sz))
            mask,xx=six(mat,ci,'g');tot=int(mask.sum())
            micro=mat[:,[ci[c] for c in ('f_ch','f_gam','f_nh','f_lep','f_nu','n_ch','n_gam','n_nh')]].astype('f4')
            o={'X':xx,'micro':micro}
            for tag in 'cp':
                for mu in [0,40,140,200]:
                    for suff in (['1','j']+(['2'] if mu==0 else ['ind','fpu','fhs']) if v==2 else ['1','j']):
                        a=f'{tag}{mu}_{suff}'
                        o[a+'_has'],o[a]=six(mat,ci,a)
            assert set(o)==set(orig)-{'n_raw','n_fid'}
            for field,a in o.items():
                value=orig[field][n:n+tot]
                if value.dtype!=a.dtype or not np.array_equal(value,a[mask]):
                    raise ValueError((label,j,field,str(value.dtype),str(a.dtype),float(np.max(abs(value.astype(float)-a[mask])))))
            gen=F[0]+F[1]*j+F[2];base_seed=G[0]+G[1]*j+G[2];state=log[k,j]
            baseidx=n;seen_m=0
            assert gen not in uv;uv.add(gen)
            for i in range(sz):
                uid=k*10**6+j*1000+i
                cache_row=n if mask[i] else -1
                if mask[i]:n+=1
                xyz=np.r_[xx[i],micro[i]].astype('<f4')
                row=[k,j,i,uid,cache_row,gen,base_seed,hashlib.sha256(xyz.tobytes()).hexdigest()]
                codes=[]
                for w in (1,2):
                    if w>v:codes+=['','',''];continue
                    a,b,h=seeds(base_seed,2*i+w)
                    ts=splitmix(base_seed^splitmix(2*i+w+0x1111))
                    if (a,b) in showers:raise ValueError('duplicate Geant4 seed tuple')
                    if ts in tracks:raise ValueError('duplicate track seed')
                    if a in heads:firstword_collisions+=1
                    heads.add(a);showers.add((a,b));tracks.add(ts);codes+=[a,b,ts]
                for ipu in range(3):
                    for w in (1,2):
                        if w>v:codes+=[''];continue
                        key=17*i+3*ipu+w
                        if key<=2*sz and (v==2 or key%2==1):cross+=1
                        ps=splitmix(base_seed^splitmix(key))
                        if ps in pile:raise ValueError('duplicate overlay draw seed')
                        pile.add(ps);codes+=[ps]
                identity.append(row+codes)
            jobs.append(dict(batch=k,cohort=label,shard=j,command_source_sha=script,generator=kind,gen_seed=gen,detector_base=base_seed,
                n_raw=sz,n_pass=tot,cache_first=baseidx,cache_stop=n,tsv_sha=hh,**state))
            unrounded.append(state['g4_s']/state['g4_calls'])
        assert n==int(orig['n_fid'])==len(orig['X'])
        matches=[z for z in cond if z['batch']==k]
        success=sum(r['success'] for r in matches);evicted=len(matches)-success
        assert success==numsh
        def cpu(flag):return sum(r['remote_cpu_s'] for r in matches if r['success']==flag)
        totals.append(dict(batch=k,cohort=label,cache_sha256=expected,n_shards=numsh,n_raw=sz*numsh,n_fid=n,arrays_checked=len(orig),
              completed=success,evicted=evicted,completed_cpu_s=cpu(1),extra_evicted_cpu_s=cpu(0),n_G4=sum(log[k,i]['g4_calls'] for i in range(numsh)),
              mean_G4_wall_s=np.mean(unrounded),sd_G4_wall_s=np.std(unrounded,ddof=1),cross_role_common_input_indices=cross,
              repeated_first_seed_word=firstword_collisions))
        print(label,n,len(orig),'arrays verified',success,evicted,flush=True)
    assert len(identity)==62000 and len(showers)==104000 and len(pile)==312000
    assert len({r[3] for r in identity})==len(identity)
    with gzip.open(dest/'row_lineage.csv.gz','wt',encoding='utf8',newline='') as file:
        w=csv.writer(file)
        w.writerow('batch shard ev_id uid cache_row generator_seed detector_base truth_descriptor_sha256 shower1a shower1b track1 shower2a shower2b track2 pu40_1 pu40_2 pu140_1 pu140_2 pu200_1 pu200_2'.split())
        w.writerows(identity)
    table(dest/'batches.csv',totals);table(dest/'shards.csv',jobs)
    b1=[j for j in jobs if j['batch']==1]
    t=dict(words_complete=len(showers),track_seeds=len(tracks),overlay_seeds=len(pile),total_rows=len(identity),
           duplicate_fid_descriptors=len([r for r in identity if r[4]>=0])-len({r[7] for r in identity if r[4]>=0}),
           declared_g4_s=stats([j['printed_s_per_call'] for j in b1]),exact_g4_s=stats([j['g4_s']/j['g4_calls'] for j in b1]),
           generation_ms=stats([1000*j['gen_s']/j['n_raw'] for j in b1 if j['gen_s']!=None]),
           rest_ms_per_view=stats([1000*(j['event_loop_s']-j['g4_s'])/j['n_raw']/18 for j in b1]))
    emit(dest/'stageB_timing.json',t);print(t)
if __name__=='__main__':analyze()
