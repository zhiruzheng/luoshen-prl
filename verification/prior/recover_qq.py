"""Generate a second, disconnected parton annotation. Do not replace the first one."""
from common import *
c=(BASE/'annotated.cc').read_text()
assert c.count('if(iw>0) for')==1
c=c.replace('if(iw>0) for', '''int wcopy=iw;
        // A radiating W can have a photon and a W among its immediate daughters.
        for(int step=0; step<30 && wcopy>0; ++step) {
           int next=-1;
           for(int k:ev[wcopy].daughterList()) if(ev[k].idAbs()==24 && k!=wcopy)next=k;
           if(next<=0)break;
           wcopy=next;
        }
        if(wcopy>0) for''').replace('for(int k:ev[iw].daughterList())','for(int k:ev[wcopy].daughterList())')
(BASE/'qq.cc').write_text(c)
