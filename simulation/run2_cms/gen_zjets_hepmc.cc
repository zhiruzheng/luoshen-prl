#include <iostream>
#include <string>
#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cerr << "Usage: gen_zjets <mode: monash|a14|zw> <n_events> <seed> <out.hepmc>\n";
        return 1;
    }
    std::string mode = argv[1];
    int n_target = std::stoi(argv[2]);
    int seed = std::stoi(argv[3]);
    std::string out_path = argv[4];

    Pythia8::Pythia pythia;
    pythia.readString("Beams:idA = 2212");
    pythia.readString("Beams:idB = 2212");
    pythia.readString("Beams:eCM = 14000.");
    pythia.readString("Random:setSeed = on");
    pythia.readString("Random:seed = " + std::to_string(seed));
    pythia.readString("Next:numberShowInfo = 0");
    pythia.readString("Next:numberShowProcess = 0");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Next:numberCount = 5000");

    if (mode == "monash" || mode == "a14") {
        // Real LHC pp -> Z(->nunu) + jets at pTHat >= 180 GeV (sqrt(s)=14 TeV, zero prompt lepton contamination!)
        pythia.readString("WeakBosonAndParton:qqbar2gmZg = on");
        pythia.readString("WeakBosonAndParton:qg2gmZq = on");
        pythia.readString("23:onMode = off");
        pythia.readString("23:onIfAny = 12 14 16");
        pythia.readString("23:mMin = 66.");
        pythia.readString("23:mMax = 116.");
        pythia.readString("PhaseSpace:pTHatMin = 180.");
        pythia.readString(mode == "a14" ? "Tune:pp = 21" : "Tune:pp = 14");
    } else if (mode == "zw") {
        // Real LHC pp -> Z(->nunu) + W(->qq) boosted hadronic W-boson jet (m_W = 80.4 GeV, 2-prong!)
        pythia.readString("WeakDoubleBoson:ffbar2ZW = on");
        pythia.readString("23:onMode = off");
        pythia.readString("23:onIfAny = 12 14 16");
        pythia.readString("24:onMode = off");
        pythia.readString("24:onIfAny = 1 2 3 4 5");
        pythia.readString("PhaseSpace:pTHatMin = 210.");
        pythia.readString("Tune:pp = 14");
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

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
    std::cout << "DONE mode=" << mode << " seed=" << seed << " written=" << written << std::endl;
    return 0;
}
