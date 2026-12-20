"""Compare the actual pilot serialized units with local default and explicit units on the same seed."""
from detector_util import *
def event_bytes(path):
    return path.read_bytes().split(b'HepMC::IO_GenEvent-END_EVENT_LISTING')[0].split(b'\nE ')[1:]
def units(ev):
    u=next(l for l in ev.splitlines() if l.startswith(b'U ')).split()[1:]
    if u not in [[b'MEV',b'MM'],[b'GEV',b'MM']]:raise ValueError(u)
    return u[0].decode(),(.001 if u[0]==b'MEV' else 1.)
def particle(ev):
    a,k=units(ev)
    fields=[r.split() for r in ev.splitlines() if r.startswith(b'P ')]
    x=np.array([r[3:7] for r in fields],dtype=float)
    return dict(unit=a,ids=[(r[1],r[2],r[8]) for r in fields],raw=x,phys=x*k)
def build(tmp):
    src=inputs/'server'
    for name,source in [('monash_mev',src/'gen_zjets_hepmc.cc'),('mb_mev',src/'geant4_fullsim/gen_minbias_hepmc.cc')]:
        text=source.read_text()
        assert text.count('new HepMC::GenEvent();')==1
        text=text.replace('new HepMC::GenEvent();','new HepMC::GenEvent();\n        hepmcevt->use_units(HepMC::Units::MEV,HepMC::Units::MM);')
        cc=tmp/(name+'.cc');cc.write_text(text)
        target=tmp/name
        build=[os.environ.get('CXX','g++'),'-O2','-std=c++17','-I'+str(inputs/'p8310/include'),str(cc),'-L'+str(inputs/'lib'),'-lpythia8','-l:libHepMC.so.4','-ldl','-o',str(target)]
        subprocess.run(build,check=True)
        if (BIN/name).is_file():assert sha(BIN/name)==sha(target)
        else:shutil.copy2(target,BIN/name)
        print(name,sha(source),sha(cc),sha(target),flush=True)
def main():
    clock=[]
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='mev_') as td:
        tmp=Path(td)
        build(tmp)
        h=restore('pilot_monash_20.hepmc',tmp)
        f,info=generate(tmp,'default','monash',20,99001)
        g=tmp/'units.hepmc'
        log=invoke('unit',[BIN/'monash_mev','monash','20','99001',g],tmp,{'LD_PRELOAD':str(inputs/'lib/libpythia8.so')})
        rows=[]
        sets=[event_bytes(p) for p in (h,f,g)]
        assert all(len(s)==20 for s in sets)
        for i,(x,y,z) in enumerate(zip(*sets)):
            a=particle(x)
            for tag,ev in [('default',y),('explicit',z)]:
                b=particle(ev)
                u=dict(trial=i,arm=tag,archive_unit=a['unit'],local_unit=b['unit'],same_ids=int(a['ids']==b['ids']),
                       n_old=len(a['ids']),n_local=len(b['ids']),byte_equal=int(x.strip()==ev.strip()))
                if u['same_ids']:
                    q=np.abs(a['phys']-b['phys'])
                    den=np.maximum(1.,np.abs(a['phys']))
                    u.update(max_abs_GeV=q.max(),scaled_error=np.max(q/den),reproduced_four_vectors=np.all(q==0,axis=1).sum())
                rows.append(u)
        table(dest/'old_pilot_all_units.csv',rows)
        for arm in ['default','explicit']:
            rr=[q for q in rows if q['arm']==arm]
            print(arm,sum(z['same_ids'] for z in rr),sum(z['byte_equal'] for z in rr),max(z['max_abs_GeV'] for z in rr),flush=True)
        emit(dest/'pilot_units.json',dict(original_sha=sha(h),default_sha=sha(f),mev_sha=sha(g),default=info,mev=log))
if __name__=='__main__':main()
