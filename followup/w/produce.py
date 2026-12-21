"""Use the deposited Delphes producer. Outputs are separate from the historical records."""
import sys,os,concurrent.futures
from pathlib import Path
here=Path(__file__).resolve().parent
os.environ.setdefault('LS_FRESH_LINUX',str(here/'private'))
sys.path.insert(0,str(here.parents[1]/'verification'/'manuscript'/'audit'))
from run_delphes import run
jobs=(here/sys.argv[1]).read_text().splitlines()
assert len(set(x.split()[0] for x in jobs))==len(jobs)
with concurrent.futures.ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
    for item in pool.map(run,jobs):pass
