"""Verification from public derived records. Does not run generators or rewrite data."""
from pathlib import Path
import argparse,sys,os,runpy,csv,json,math,statistics
if not __debug__:raise SystemExit("Run without -O, which would disable assertions.")
sys.dont_write_bytecode=True
base=Path(__file__).resolve().parent
os.chdir(base)
sys.path.insert(0,str(base/'manuscript'/'audit'))
import check_ledger as a, verify_extensions as b, verify_S56 as c
import second_counts, second_tables as d, second_gaussian, pooled_controls
a.d=base/'evidence'
def read(name):return d.read(a.d/name)
def number(i):
    print('\nCheck',i,flush=True)
    if i==1:
        c.verify(a.d/'01');a.coverage()
        d.attempts()
        for g in read('08/attempt_summary.csv'):
            print(g['cut'],g['scenario'],g['wins']+'/20 narrower. Reduction %.3f percent'%float(g['gain_pct']))
    if i==2:
        a.ordering()
        for x in read('02/V6_comparison.csv'):
            print(x['mode'],x['k'],'fallback',x['fallback']+'/'+x['n'],'binned W1 %.5f GeV'%float(x['W1']),x['hp_counts'])
    if i==3:
        a.controls();b.blocks();b.radii();b.default_check();b.bracket();d.quotas();pooled_controls.go()
        for r in read('08/pooled_controls.csv'):
            if r['source']=='ZW'+r['cut']:print('S'+r['tab'],r['cut'],'mean lower contrast %.4f pp'%float(r['lower_pp']),'exclusions',r['exclusions']+'/20')
    if i==4:
        a.spectra();b.fits();b.additional();b.b5();second_counts.frontier()
        for r in read('04/complete_box_summary.csv'):
            if r['protocol']=='S4' and r['method']=='KL_0.0979':
                print(r['inputs'],'width %.3f pp'%float(r['mean_bin_width_pp']),'R4 and R1',r['sim_target'],r['sim_R1'])
    if i==5:
        a.dual();b.supports();second_gaussian.run(True);d.projection();b.witness();b.confirm()
        for q in read('08/figure3.csv'):
            if q['panel']=='c':print(q['label'],q['metric'],q['value_GeV'])
    if i==6:
        a.detector();b.instruments();b.stock_control();second_counts.scope()
        for r in read('06/jet_response.csv'):
            if r['test']=='original_JES':print(r['observable'],'median ratio',r['median_ratio'],'bin changes',r['bin_migrations'])
        assert a.info('06/native/tracking_scope.json')['gain_with_occupancy'] is None
        print('Occupancy-dependent track loss: interval-width effect unmeasured.')
    if i==7:
        a.stageB();a.cost();b.factorial();b.auxiliary();b.decision('07');d.s19();d.designs()
        cell={x['method']:float(x['history_w_mean']) for x in read('07/S19_threeway.csv')
              if (x['dataset'],x['reg'],x['obs'])==('pf_mu200','r1','mean_mSD')}
        s,f,p=[cell[k] for k in ['k1_24k','full_12k','pu_12k']]
        print('S19 production means, PF, pileup 200:',s,f,p,'GeV. Retention %.6f percent'%(100*(s-p)/(s-f)))
        for r in read('07/cost_both_versions.csv'):
            if r['basis']=='preselected' and r['mu']=='200' and r['method'] in ['pu12','full']:
                print(r['method'],'marginal, with pilot %.2f %.2f core-hours'%(float(r['marginal_h']),float(r['with_pilot_h'])))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('items',type=int,nargs='*')
    args=parser.parse_args();items=args.items or list(range(1,8))
    if not all(1<=k<=7 for k in items):parser.error('expected 1 to 7')
    sys.argv=[sys.argv[0],'--check']
    for k in items:number(k)
    print('\nCompleted public numerical checks for',items)
