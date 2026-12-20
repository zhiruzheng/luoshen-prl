"""Copy selected prior numerical artifacts and release CSVs without altering the sources."""
from lab import *
import gzip,shutil
def copy_as(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.is_file():shutil.copyfile(src,dst)
    assert sha(dst)==sha(src)
def collect():
    rows=[]
    for k,src,dst in [
        ('S5/S6 sources','historical/S56_check.csv','01/S56_source_audit.csv'),
        ('legacy calibration','sensitivity/S5_comparison.csv','01/S5_versions.csv'),
        ('old beam cuts','regenerated/JES_selection.json','06/JES_selection.json'),
        ('legacy JES response','event_replay/JES.csv','06/jet_response.csv'),
        ('coarse event replacement','sensitivity/PF_Calo_stress.csv','06/legacy_event_stress.csv'),
        ('pilot analysis','event_replay/pilot_replay.json','07/historical_pilot.json'),
        ('composition study','sensitivity/witness_extended.json','witness/historical_audit.json')]:
        f=prior/src
        copy_as(f,out/dst);rows.append(dict(type=k,file=dst,size=f.stat().st_size,sha256=sha(f)))
    for tag,name in [('archive',release/'results/independent_qcd_ref/trials.csv'),('replay',base/'replay22/trials.csv')]:
        p=out/'07'/f'S22_{tag}.csv.gz'
        if not p.is_file():
            with name.open('rb') as g,gzip.GzipFile(filename=str(p),mode='xb',mtime=0) as z:shutil.copyfileobj(g,z)
        with gzip.open(p,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==sha(name)
        rows.append(dict(type=f'S22 {tag}',file=p.relative_to(out).as_posix(),size=p.stat().st_size,sha256=sha(p),uncompressed_sha256=sha(name)))
    table(out/'00'/'additional_sources.csv',rows)
    print(len(rows),'files, bytes',sum(x['size'] for x in rows))
if __name__=='__main__':collect()
