"""Rebuild public comparisons in temporary storage. The event files are unnecessary."""
import sys, os, tempfile, subprocess, hashlib, json
from pathlib import Path
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
repo=here.parents[1]
rec=here/'records'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return pd.read_csv(path,keep_default_na=False)
def compare(path,reference):
    a,b=read(path),read(reference)
    pd.testing.assert_frame_equal(a,b,check_exact=False,check_dtype=False,atol=2e-9,rtol=2e-9,obj=path.name)
def run(script,*args,quiet=False):
    r=subprocess.run([sys.executable,'-B',str(here/'analysis'/script),*map(str,args)],
                     stdout=subprocess.PIPE if quiet else None)
    if r.returncode:
        if quiet: print(r.stdout.decode(errors='replace'))
        raise RuntimeError(script)
def provenance():
    for row in (here/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        code,path=row.split('  ',1)
        assert sha(here/path)==code,path
    ids=json.loads((rec/'inputs.json').read_text())
    for path,code in ids['inputs'].items():
        assert sha(repo/path)==code,path
    print('Verified file digests and inputs from',ids['base'])
def selection():
    a=read(rec/'w/accounting.csv').set_index('trial')
    f=read(rec/'w/failures.csv')
    shards=read(repo/'followup/confirmation/records/w/shards.csv')
    assert len(shards)==640 and shards.calls.sum()==3079680
    nominal=shards[shards.name.str.contains('_sim_')]
    assert len(nominal)==384 and sum(nominal.calls)==2304000
    assert len(a)==32 and (a.produced==36000).all() and a.production_calls.sum()==2304000
    assert set(zip(f.shard,f.row))=={(r.name,int(i)) for r in nominal.itertuples()
        for i in str(r.failed_indices).split() if i}
    assert f.groupby(['first','second']).size().to_dict()=={(0,0):13,(0,1):4,(1,0):9}
    for k,r in a.iterrows():
        sub=f[f.trial==k]
        assert r.n_truth==r.produced and r.n_both==r.produced-len(sub)
        assert r.n_first==r.n_both+sum(sub['first'])
        assert r.priority_train_changes==0 and r.priority_set_changes==r.eligible_added
    assert a.scale_first_attempts.sum()==64001 and a.scale_both_attempts.sum()==128002
    assert a.priority_single_first_attempts.sum()==1024013 and a.priority_pair_attempts.sum()==1024018
    print('Checked 640 shards, 26 failed rows and the separate calibration budget.')
def decisions():
    d=read(rec/'results/summary.csv')
    assert not d[d.hypothesis=='null'].exclusions.any()
    e=d[d.hypothesis=='injected'].set_index(['design','method']).exclusions
    for name,want in [('primary',[17,31,16]),('union',[17,31]),('first_only',[16,15]),
                      ('priority_both',[16,28,18]),('priority_first',[16,18])]:
        assert e.loc[name].tolist()==want
    x=read(rec/'results/decisions.csv')
    f=x[x.changed==1]
    assert set(f.hypothesis)=={'injected'}
    assert set(f[f.new=='union'].trial)=={113,116}
    assert not f.new.str.contains('priority').any()
    assert x[x.new=='priority_first'].margin_shift.abs().max()<.00056
    g=read(rec/'results/gram.csv')
    assert g[g.hypothesis=='injected'].exclusions.tolist()==[31,18,4,6]
    assert not g[g.hypothesis=='null'].exclusions.any()
    print('Injection, background, common-grid, normal-matrix and eligibility decisions agree.')
def measured():
    ibu=repo/'revision/ibu'
    with np.load(ibu/'aggregate_draws.npz',allow_pickle=False) as f:
        R,E,y,w=[f[key] for key in ['response','estimates','reference','pop']]
    a=read(ibu/'summary.csv').set_index(['view','mu','arm'])
    public=read(rec/'allocation/measured.csv').set_index(['mu','design'])
    assert len(a)==24 and R.shape==(6,4,2000,7,8)
    for j,(v,m) in enumerate((v,m) for v in ['pf','calo'] for m in [40,140,200]):
        for k,arm in enumerate(['single','full','overlay','overlay12']):
            # Include category 7 (lost) and weight each truth bin by the fixed nominal population.
            var=(R[j,k].var(0,ddof=1).sum(1)*w).sum()
            err=E[j,k]-y
            obs=[var,err[:,0,0].std(ddof=1),np.sqrt(np.mean(err[:,1,0]**2))]
            r=a.loc[v,m,arm]
            np.testing.assert_allclose(obs,[r.trace,r.fixed_binned_sd,r.fresh_binned_rmse],atol=1e-11,rtol=0)
            if v=='pf' and arm!='overlay12':
                r=public.loc[m,arm]
                np.testing.assert_allclose(obs,[r.measured_T/1e4,r.fixed_SD_GeV,r.resampled_RMSE_GeV],atol=1e-11,rtol=0)
    print('Recomputed all 24 migration traces, fixed-data SDs and resampled RMSEs from the original draws.')
def allocation():
    z=read(rec/'allocation/grid.csv')
    u=z[~z.scenario.str.startswith('local')].sort_values(['mu','c','j','b'])
    p=read(rec/'studies/tables/migration_grid.csv').sort_values(['mu','c','showers','overlays_per_shower'])
    assert len(p)==len(u)==750
    np.testing.assert_allclose(u[['mu','c','j','b','n','calls','pilot_T','heldout_T']].values,
         p[['mu','c','showers','overlays_per_shower','events','views','pilot','test']].values,rtol=1e-10,atol=1e-11)
    assert len(z)==1650 and z.groupby(['mu','scenario']).selected.sum().eq(1).all()
    freq=read(rec/'allocation/pilot_draws.csv')
    assert freq[freq.mu==200].groupby(['j','b']).size().to_dict()=={(1,5):493,(1,6):1507}
    print('All 750 figure allocations agree. Checked 900 timing variants and 6,000 grouped pilot draws.')
def main():
    if not __debug__: raise RuntimeError('Enable Python assertions.')
    provenance()
    selection()
    with tempfile.TemporaryDirectory() as t:
        t=Path(t)
        for script,sub in [('w_report.py','results'),('allocation.py','allocation')]:
            run(script,'--out',t/sub)
            for p in (rec/sub).glob('*.csv'):
                if p.name!='patterns.csv': compare(t/sub/p.name,p)
        decisions()
        measured()
        allocation()
        run('check_studies.py')
        for sample in ['delphes','pu']:
            run('scan_tables.py',sample,t/'scans',quiet=True)
        for p in (t/'scans').glob('*.csv'): compare(p,rec/'studies/tables'/p.name)
        assert len(list((t/'scans').glob('*.csv')))==7
    print('All public measurement checks passed. No detector production was run.')
if __name__=='__main__':main()
