"""Single fresh validation pass of one retained Delphes shard (Linux). No changes to selected observations."""
from run_delphes import *
parts=sys.argv[1:]
assert len(parts)==2
plan,j=parts[0],int(parts[1])
line=(PL/(plan+'.jobs')).read_text().splitlines()[j]
name=line.split()[0];kind=line.split()[-1]
source=DATA/kind/(name+'.npz')
prior=json.loads(source.with_suffix('.json').read_bytes())
assert prior['command']==line and sha(source)==prior['features']
import run_delphes as producer
with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='recheck') as tmp:
    producer.DATA=Path(tmp)
    producer.run(line)
    f=Path(tmp)/kind/source.name
    now=json.loads(f.with_suffix('.json').read_bytes())
    for k in ['command','version','actual_cut','n','branches','particles','hepmc_sha256','card_hashes','features','gen','detector','calls','kept']:
        assert prior[k]==now[k],(k,prior[k],now[k])
    with np.load(source,allow_pickle=False) as a,np.load(f,allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        sizes={}
        for key in a.files:
            assert np.array_equal(a[key],b[key])
            sizes[key]=a[key].size
    where=TOP/'evidence'/'witness'/'rechecks'
    where.mkdir(exist_ok=True,parents=True)
    out=where/(name+'.json')
    with out.open('x') as fd:
        json.dump(dict(key=name,plan=plan,ordinal=j,n=prior['n'],calls=now['calls'],elements=sizes,
                source=prior['features'],rerun=now['features'],same_hepmc=now['hepmc_sha256'],
                matched=sorted(sizes),secs=now['wall']),fd,indent=2)
    print('Confirmed',name,sizes,flush=True)
