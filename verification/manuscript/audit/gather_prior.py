"""Read-only inclusion of earlier reports and trial ledgers, verified against the prior pass."""
from lab import *
import re,shutil
pairs={'00':['historical/input_ids.csv','historical/pool_ids.csv'],
       '02':['historical/v6_fixed_000.csv','historical/v6_refresh_all.csv','sensitivity/v6_shuffle_all.csv','sensitivity/v6_wfirst_000.csv','event_replay/V6_comparison.csv'],
       '03':['regenerated/W_controls.csv','regenerated/W_generation.csv'],
       '04':['historical/Fig1_fit_and_boxes.csv','historical/Fig1_trial0.png'],
       '07':['event_replay/rank40.csv','event_replay/G4_splits.csv','event_replay/S19_comparison.csv','event_replay/S22_comparison.json']}
def gather():
    manifest=[]
    for k,v in pairs.items():
        target=out/k
        target.mkdir(exist_ok=True)
        for a in v:
            f=prior/a
            if f.suffix=='.csv':
                b=f.read_text(encoding='utf8',errors='ignore')
                if re.search(r'(?i)/lustre/|sjtu\.edu|\\Users\\|credential|password|/home/',b):raise ValueError(a)
            assert f.is_file()
            p=target/f.name
            if not p.exists():shutil.copyfile(f,p)
            assert f.read_bytes()==p.read_bytes()
            manifest.append(dict(original=a,pack=f'{k}/{f.name}',size=f.stat().st_size,sha256=sha(p)))
    table(out/'00'/'prior_extracts.csv',manifest)
    print(len(manifest),'prior files matched byte for byte')
if __name__=='__main__':gather()
