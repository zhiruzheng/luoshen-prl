from detector_util import *
import itertools
def serialized(a):
    return a.split(b'HepMC::IO_GenEvent-END_EVENT_LISTING')[0].split(b'\nE ')[1:]
def compare(oldfile,newfile):
    older=serialized(oldfile.read_bytes());newer=serialized(newfile.read_bytes())
    assert len(older)==len(newer)==20
    rows=[]
    for i,(u,v) in enumerate(zip(older,newer)):
        x=[r.split() for r in u.splitlines() if r.startswith(b'P ')]
        y=[r.split() for r in v.splitlines() if r.startswith(b'P ')]
        same_ids=all(q[1:3]==r[1:3] for q,r in zip(x,y)) and len(x)==len(y)
        row=dict(i=i,old_particles=len(x),new_particles=len(y),same_pdg_order=int(same_ids),identical=int(u.strip()==v.strip()))
        if same_ids:
            p,q=[np.array([t[3:7] for t in z],dtype='f8') for z in [x,y]]
            row.update(max_abs_p=np.abs(p-q).max(),exact_p_rows=np.all(p==q,axis=1).sum())
        rows.append(row)
    table(dest/'old_pilot_hepmc.csv',rows)
    print('pilot n identical event/PDG',sum(q['identical'] for q in rows),sum(q['same_pdg_order'] for q in rows),flush=True)
def main():
    diffs=read(out/'07'/'truth_alignment.csv')
    todo=[]
    for batch in [1,3,4,5]:
        pool=[r for r in diffs if int(r['batch'])==batch]
        todo+=sorted(pool,key=lambda r:-int(r['n_large']))[:1]
        todo+=sorted(pool,key=lambda r:-int(r['exact_descriptor_ordinal']))[:1]
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='stock_gen_') as td:
        tmp=Path(td);src=inputs/'server/gen_zjets_hepmc.cc'
        assert sha(src)==next(x['sha256'] for x in library if x['name']=='gen_zjets_hepmc.cc')
        build=[os.environ.get('CXX','g++'),'-O2','-std=c++17','-I'+str(inputs/'p8310/include'),str(src),'-L'+str(inputs/'lib'),'-lpythia8','-l:libHepMC.so.4','-ldl','-o',str(tmp/'stock_gen')]
        subprocess.run(build,check=True)
        stock=tmp/'stock_gen';historical=restore('pilot_monash_20.hepmc',tmp)
        rows=[]
        for rec in [dict(batch=0,shard=0)]+todo:
            b,j=int(rec['batch']),int(rec['shard'])
            with tempfile.TemporaryDirectory(dir=tmp) as wd:
                w=Path(wd)
                if b==0:
                    mode,n,seed='monash',20,99001
                    gen,info=generate(w,'anno',mode,n,seed)
                else:
                    record=next(z for z in S if int(z['batch'])==b and int(z['shard'])==j)
                    mode,n,seed=record['generator'].lower(),int(record['n_raw']),int(record['gen_seed'])
                    info=load(out/'07'/'truth_replay'/f'b{b}_{j:03}.json')
                raw=w/'stock.hepmc'
                log=invoke('compile_original',[stock,mode,str(n),str(seed),raw],w,{'LD_PRELOAD':str(inputs/'lib/libpythia8.so')})
                if b==0:compare(historical,raw)
                z=dict(batch=b,shard=j,mode=mode,n=n,seed=seed,n_large_diff_from_archive=rec.get('n_large'),
                     stock_hepmc=sha(raw),instrumented_hepmc=info['hepmc'],same=int(sha(raw)==info['hepmc']),source=sha(src),
                     native_lib=sha(inputs/'lib/libpythia8.so'))
                print(b,j,n,'same',z['same'],flush=True);rows.append(z)
        table(dest/'generator_control.csv',rows)
if __name__=='__main__':main()
