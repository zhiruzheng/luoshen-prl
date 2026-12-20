"""Inventory original evidentiary objects. No user directories or contents exported."""
from lab import *
import re,subprocess,zipfile
def signature(a,path=()):
    if isinstance(a,dict):
        keys=set(a)
        pairs={('lo','hi'),('low','high'),('lower','upper'),('lo_k2','hi_k2'),('k2_lo','k2_hi')}
        if any(set(p)<=keys for p in pairs) or any('meanM' in k and ('lo' in k or 'hi' in k) for k in keys):
            yield '/'.join(map(str,path)),sorted(keys)[:12]
        for k,b in a.items():yield from signature(b,(*path,k))
    if isinstance(a,list):
        for n,b in enumerate(a):yield from signature(b,(*path,n))
def git(*args):return subprocess.check_output(['git','-C',str(release),*args])
def main():
    scope=[]
    for commit in git('rev-list','--all').decode().splitlines():
        for obj in git('ls-tree','-r',commit).decode().splitlines():
            meta,name=obj.split('\t',1)
            if not name.startswith('results/'):continue
            if not name.lower().endswith(('.json','.csv','.npz','.zip','.h5','.gz','.pkl','.xlsx')):continue
            b=meta.split()[-1]
            scope.append((commit,b,name))
    blobs={b:n for _,b,n in scope}
    rows=[]
    def add(src,filename,h,b):
        signs=[];typ=Path(filename).suffix
        if typ=='.json':
            try:signs=list(signature(json.loads(b)))
            except (ValueError,UnicodeError):typ='unparsed'
        if typ=='.csv':signs=[(b.split(b'\n',1)[0].decode('utf8','replace')[:200],[])]
        rows.append(dict(source=src,file=filename,sha256=h,format=typ,endpoint_candidates=len(signs),example=str(signs[0])[:240] if signs else ''))
    for oid,n in blobs.items():
        data=git('cat-file','blob',oid)
        add('git',n,hashlib.sha256(data).hexdigest(),data)
    for f in (old/'results_real_cpp_k2').rglob('*.json'):add('production',f.relative_to(old).as_posix(),sha(f),f.read_bytes())
    local=base/'local_private.zip'
    if local.is_file():
        with zipfile.ZipFile(local) as z:
            for n in z.namelist():
                if not n.endswith(('.json','.csv')):continue
                data=z.read(n)
                add('working_snapshot',Path(n).name,hashlib.sha256(data).hexdigest(),data)
    table(out/'01'/'archive_objects.csv',rows)
    server_paths=[r.split('\t')[-1].removeprefix('./') for r in (old/'inventory.tsv').read_text(encoding='utf8').splitlines()]
    names=[n for n in server_paths if n.startswith('results_real_cpp_k2/')]
    jsn=[n for n in names if n.endswith('.json')]
    summary=dict(git_revisions=sorted(set(r[0] for r in scope)),git_results_distinct_blobs=len(blobs),inventory_count=len(server_paths),
                 production_results=len(names),production_json=len(jsn),unretrieved=[n for n in names if not (old/n).exists()],
                 files_containing_serialized_numeric_endpoints=sorted(set(r['file'] for r in rows if r['endpoint_candidates'] and r['format']=='.json')),
                 local_snapshot_sha256=sha(local) if local.is_file() else None,
                 scope_note='Inventory and recursive field search are bounded by the accessible snapshots. No inference about deleted files.')
    emit(out/'01'/'availability.json',summary);print(summary)
if __name__=='__main__':main()
