"""Compare recovered files to the frozen manifests. Does not write to any source tree."""
from lab import *
import subprocess,platform,importlib.metadata
def verify():
    def git(*args):return subprocess.check_output(['git','-C',str(release),'--no-optional-locks',*args]).decode().strip()
    stated='fb101e7dde8e9c13232e8f8deb654628190c24b2'
    assert git('rev-parse','HEAD')==stated and not git('status','--porcelain')
    dest=out/'00'
    source=prior/'pristine_manifest.csv'
    if (dest/'pristine_manifest.csv').exists():assert sha(dest/'pristine_manifest.csv')==sha(source)
    else:(dest/'pristine_manifest.csv').write_bytes(source.read_bytes())
    records=[]
    def match_file(group,n,f,size,digest):
        assert f.is_file() and f.stat().st_size==int(size),(group,n)
        actual=sha(f)
        assert actual==digest.lower(),(group,n)
        records.append(dict(group=group,name=n,sha256=actual,n=int(size)))
    for item in read(source):
        n=item['path'].replace('\\','/')
        match_file('pristine',n,release/n,item['bytes'],item['sha256'])
    for item in read(dest/'input_ids.csv'):
        n=item['id']
        match_file('production',n,old/n,item['size'],item['sha256'])
    for item in read(dest/'pool_ids.csv'):
        n=item['name']
        opt=[p/n for p in [base,base/'merged_npz',base/'pool'] if (p/n).is_file()]
        assert len(opt)==1,n
        match_file('pool',n,opt[0],item['size'],item['sha256'])
    part=root/'sealed'/'INPAC';h=load(part/'pull_status.json')
    file_=part/h['file']
    match_file('recovery','hard-scatter tables and job logs',file_,file_.stat().st_size,h['sha256'])
    raw=Path(os.environ.get('LS_MB_STORE','secondary/sealed'))/load(root/'sealed'/'MB'/'transfer.json')['key']
    missing=[]
    for item in read(out/'07/library_inputs.csv'):
        name=item['name']
        if item['available']!='True':
            missing.append(name);continue
        file_=raw/(name+'.xz')
        match_file('pileup',name+'.xz',file_,file_.stat().st_size,item['xz_sha256'])
    table(dest/'verified_sources.csv',records)
    counts={group:sum(q['group']==group for q in records) for group in sorted({a['group'] for a in records})}
    packages={}
    for package in ['numpy','scipy','scikit-learn','torch','matplotlib','threadpoolctl','xgboost']:
        try:packages[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:packages[package]=None
    emit(dest/'verified_sources.json',dict(baseline=stated,counts=counts,untransferred=missing,sha=sha(dest/'verified_sources.csv'),
         clean=True,python=sys.version.split()[0],system=platform.system(),packages=packages))
    print(counts,'hash checks passed','untransferred',missing)
if __name__=='__main__':verify()
