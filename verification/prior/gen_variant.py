import os
from pathlib import Path
base=Path(os.environ['LUOS_AUDIT'])
p=(base/'original/simulation/run2_cms/gen_zjets_hepmc.cc').read_text()
p=p.replace('#include <iostream>', '#include <iostream>\n#include <fstream>\n#include <iomanip>')
p=p.replace('    pythia.init();','''    if(argc != 8) return 2;
    if(std::string(argv[5])!="default") pythia.readString("PhaseSpace:pTHatMin = "+std::string(argv[5])+".");
    if(std::string(argv[6])=="window") {
        pythia.readString("23:mMin = 66.");
        pythia.readString("23:mMax = 116.");
    }
    std::ofstream audit(argv[7]);audit<<std::setprecision(14);
    if (!pythia.init() || !audit) return 3;
    std::cout<<"AUDIT "<<PYTHIA_VERSION<<" "<<pythia.settings.parm("PhaseSpace:pTHatMin")<<" "<<pythia.particleData.mMin(23)<<" "<<pythia.particleData.mMax(23)<<std::endl;''')
p=p.replace('        delete hepmcevt;', '''        int iz=-1,iw=-1,q1=-1,q2=-1;auto &ev=pythia.event;
        for(int j=1;j<ev.size();++j) {
           if(ev[j].idAbs()==23 && ev[j].statusAbs()==22)iz=ev[j].iBotCopy();
           if(ev[j].idAbs()==24 && ev[j].statusAbs()==22)iw=ev[j].iBotCopy();
        }
        if(iw>0) for(int k:ev[iw].daughterList())if(ev[k].idAbs()<=5){if(q1<0)q1=k;else q2=k;}
        audit<<written<<" "<<pythia.info.pTHat();
        for(int j:{iz,iw,q1,q2}){
            if(j>0)audit<<" "<<ev[j].pT()<<" "<<ev[j].eta()<<" "<<ev[j].phi()<<" "<<ev[j].m();
            else audit<<" nan nan nan nan";
        }
        audit<<"\\n";
        delete hepmcevt;''')
(base/'annotated.cc').write_text(p,encoding='utf8')
