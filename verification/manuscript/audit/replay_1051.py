"""Replay the pinned, reviewed numerical part of recovered project step 1051 only.
The distribution of the original package did not include this replacement step.
Neither the old write operation nor any orchestration/connection code is executed.
"""
from lab import *
import ast,io,contextlib
receipt=code/'receipts'
src=(receipt/'V3_1051_math.txt').read_text(encoding='utf8')
assert hashlib.sha256(src.encode()).hexdigest()=='cfec8d75a2e915cd230e4515091924b8bd7fcfc340b5d00731aa7ce47721840a'
math,appendix=src.split('\nv3p = ')
assert 'write(' not in math and 'v3d["paired_width_20tr"] = out' in appendix
tree=ast.parse(math)
for n in ast.walk(tree):
    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='open':
        assert len(n.args)==1 and not n.keywords
        assert str(n.args[0].value).startswith('results_real_cpp_k2/real_cpp_')
select_version('historical')
import inpac_certifier_core as core
assert Path(core.__file__).resolve()==(old/'inpac_certifier_core.py').resolve()
history=old/'results_real_cpp_k2'/'real_cpp_v3_final_audit.json'
h=sha(history)
direct={(r['case'],int(r['trial']),r['method']):r for r in read(out/'01'/'paired_direct.csv')}
raw=load(history)['paired_width_20tr']
codeobj=compile(tree,'<recovered_step_1051_math>','exec')
# A trace restricted to the single width aggregation line. No alteration to fits.
line=next(i+1 for i,s in enumerate(math.splitlines()) if s.strip().startswith('w1s.append('))
rows=[]
def capture(frame,event,arg):
    if frame.f_code is not codeobj:return None
    if event=='line' and frame.f_lineno==line:
        z=frame.f_locals
        for m in (1,2):
            key,tr=z['key'],z['tr']
            q=z['c'+str(m)]
            lo,hi=q['lo']*160,q['hi']*160
            rec=direct[key,tr,'k'+str(m)]
            common=key!=cases[-1]
            rows.append(dict(case=key,trial=tr,method=f'k{m}',alpha=z['apw'],lo=lo,hi=hi,mc_order=digest(z['idx32']),
                target_index_order=digest(z['idxQ']),final_protocol=int(common),
                max_change_vs_direct=max(abs(float(rec[n])-v) for n,v in [('lo',lo),('hi',hi)]) if common else None))
    return capture
cwd=os.getcwd(); env={}; sink=io.StringIO()
try:
    os.chdir(old)
    sys.settrace(capture)
    with contextlib.redirect_stdout(sink):exec(codeobj,env)
finally:
    sys.settrace(None)
    os.chdir(cwd)
assert len(rows)==240 and sha(history)==h
actual=env['out']
print(sink.getvalue())
obs=load(receipt/'receipts.json')['steps']['1051']['output']
assert sink.getvalue().strip().splitlines()==obs[:6]
check=[]
for k,d in actual.items():
    assert set(d)==set(raw[k])
    for f,v in d.items():
        delta=np.max(np.abs(np.asarray(v)-raw[k][f]))
        check.append(dict(case=k,field=f,raw=raw[k][f],replayed=v,delta=delta))
a=max(x['delta'] for x in check);b=max(r['max_change_vs_direct'] for r in rows if r['final_protocol'])
assert a<1e-8 and b<1e-7
table(out/'01'/'V3_1051_replay.csv',rows)
table(out/'01'/'V3_1051_fields.csv',check)
emit(out/'01'/'V3_1051_summary.json',dict(archive_sha256=h,core_sha256=sha(core.__file__),n_fields=len(check),
        max_delta=a,max_vs_P0P1=b,rows=240,rows_matching_final_protocol=200,native_endpoints_preserved=False))
print('fields',len(check),'max',a,'max vs P0/P1',b)
