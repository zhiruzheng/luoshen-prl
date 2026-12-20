"""One fixed permutation of the exact V7 data, generated after the two sample selections."""
from lab import *
import subprocess
import baseline_data as D
def check():
    D.initialize()
    g=[]
    for l,idx in [('S14',np.arange(12000)),('S14P',D.permuted)]:
        isw=idx>=10200
        for i in range(5):
            a=D.grab(l,i);meta=a[-1]
            assert np.array_equal(a[3],D.alt['Y'][idx])
            assert np.array_equal(np.sort(idx),np.arange(12000))
            g.append(dict(meta,obs_unordered=digest(np.sort(D.alt['uid'][idx])),fit_W_first3000=int(isw[:3000].sum()),
                 cert_W_last9000=int(isw[3000:].sum()),fit_W_first9000=int(isw[:9000].sum()),val_W_last3000=int(isw[9000:].sum())))
    assert all(g[i]['obs_unordered']==g[i+5]['obs_unordered'] and g[i]['mc']==g[i+5]['mc'] and g[i]['obs']!=g[i+5]['obs'] for i in range(5))
    table(out/'04'/'V7_same_ids.csv',g)
    print('W counts',[(r['fit_W_first3000'],r['cert_W_last9000'],r['fit_W_first9000'],r['val_W_last3000']) for r in g[::5]],flush=True)
def run(args):
    print('Starting',args,flush=True)
    subprocess.run([sys.executable,'-u',str(code/args[0])]+args[1:],check=True)
if __name__=='__main__':
    check()
    if 'main' in sys.argv:
        for file in ['refit_main.py','matched_cert.py','matched_refits.py','baseline_systematics.py']:run([file,'S14P'])
    if 'tuned' in sys.argv:run(['refit_tuned.py','--permuted','--workers','1'])
