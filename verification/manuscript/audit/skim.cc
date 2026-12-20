#include "classes/DelphesClasses.h"
#include "TFile.h"
#include "TTree.h"
#include "TClonesArray.h"
#include <array>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <vector>
using Row = std::array<float, 9>;
Row get(TClonesArray* jets){
  if(!jets || !jets->GetEntriesFast())return {};
  Jet *j=static_cast<Jet*>(jets->At(0));
  const auto& sd=j->SoftDroppedP4[0];
  double ms=sd.E()*sd.E()-(sd.Px()*sd.Px()+sd.Py()*sd.Py()+sd.Pz()*sd.Pz());
  Row r={1.f,std::max(0.f,j->Mass),j->PT,float(std::clamp(double(j->Tau[1])/std::max(double(j->Tau[0]),1.e-6),0.,1.5)),
          float(std::sqrt(std::max(0.,ms))),float(j->NCharged+j->NNeutrals),std::abs(j->Eta),j->Eta,j->Phi};
  return r;
}
int main(int argc,char**argv){
  if(argc<5)return 2;
  TFile f(argv[1],"READ");if(f.IsZombie())return 3;
  TTree *tree=static_cast<TTree*>(f.Get("Delphes"));if(!tree)return 4;
  std::ofstream out(argv[2],std::ios::binary);if(!out)return 5;
  std::vector<TClonesArray*> arrays(argc-3,nullptr);
  for(int i=3;i<argc;++i){
    if(!tree->GetBranch(argv[i])){std::cerr<<"missing "<<argv[i]<<"\n";return 6;}
    if(tree->SetBranchAddress(argv[i],&arrays[i-3])<0)return 7;
  }
  for(Long64_t j=0;j<tree->GetEntries();++j){
    if(tree->GetEntry(j)<=0)return 8;
    for(auto a:arrays){Row r=get(a);out.write((char*)r.data(),sizeof(r));}
  }
  if(!out.good())return 9;
  std::cout<<tree->GetEntries()<<" entries, "<<arrays.size()<<" branches\n";
}
