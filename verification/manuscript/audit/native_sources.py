"""Identify only the scientific programs and datasets in the native build."""
from lab import *
import re
def main():
    records=[]
    for receipt in sorted((root/'provenance').glob('upstream_*.json')):
        m=load(receipt)
        n=receipt.name[len('upstream_'):-5];f=root/'compute/downloads'/n
        assert f.is_file() and m['sha256']==sha(f)
        records.append(dict(kind='upstream',name=n,source=m['retrieved'],bytes=f.stat().st_size,sha256=m['sha256']))
    assert len(records)==12
    paths={'run2':(base,['annotated.cc','generator','reader','lib/libpythia8.so','lib/libHepMC.so.4','lib/libDelphes.so']),
           'local-build':(root/'compute/bin',['geant','transport','monash_mev','mb_mev','minbias','skim','fj.tgz']),
           'source':(repo,['simulation/geant4_fullsim/g4_cms_sim_v2.cc','simulation/geant4_fullsim/gen_minbias_hepmc.cc',
                           'audit/instrument_g4.py','audit/occupancy.hpp','audit/skim.cc','audit/g4_env.sh','audit/build_exact.sh']),
           'run2-original':(release/'simulation/run2_cms',['card_cms_prod.tcl'])}
    for tag,(directory,files) in paths.items():
        for n in files:
            f=directory/n
            records.append(dict(kind=tag,name=n,source='local',bytes=f.stat().st_size,sha256=sha(f)))
    table(out/'00/native_sources.csv',records)
    print('Verified',len(records),'build and data objects.')
if __name__=='__main__':main()
