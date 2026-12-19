#include <iostream>
#include <string>
#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: gen_minbias_hepmc <n_events> <seed> <out.hepmc>\n";
        return 1;
    }
    int n_target = std::stoi(argv[1]);
    int seed = std::stoi(argv[2]);
    std::string out_path = argv[3];

    Pythia8::Pythia pythia;
    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 14000.");
    pythia.readString("Tune:pp = 14");
    // Full inelastic LHC minimum-bias mixture (ND + SD + DD + CD)
    pythia.readString("SoftQCD:inelastic = on");
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 2000");

    pythia.init();
    HepMC::Pythia8ToHepMC toHepMC;
    HepMC::IO_GenEvent ascii_io(out_path, std::ios::out);

    int written = 0;
    for (int i = 0; i < n_target; ++i) {
        if (!pythia.next()) continue;
        HepMC::GenEvent* hepmcevt = new HepMC::GenEvent();
        toHepMC.fill_next_event(pythia, hepmcevt);
        ascii_io << hepmcevt;
        delete hepmcevt;
        ++written;
    }
    std::cout << "DONE minbias_inelastic seed=" << seed << " written=" << written << std::endl;
    return 0;
}
