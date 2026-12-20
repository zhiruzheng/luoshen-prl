"""Deterministically instrument the unmodified release source in a temporary build tree."""
import pathlib,sys
code=pathlib.Path(__file__).resolve().parent
src=code.parent/'simulation/geant4_fullsim/g4_cms_sim_v2.cc'
body=src.read_text(encoding='utf8')
def edit(a,b):
    global body
    if body.count(a)!=1:raise ValueError((a[:100],body.count(a)))
    body=body.replace(a,b)
def after(a,b):edit(a,a+'\n'+b)
body=r'''
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
'''+body
after('struct SiTrackBuilder {','    int o_cell=-1;')
after('struct ShowerSnapshot {','    std::vector<int> cells,accepted;')
edit('class CMSSteppingAction : public G4UserSteppingAction {','int seed_cell(int,double,double);\nclass CMSSteppingAction : public G4UserSteppingAction {')
after('tb.r3_min = r3;','                            tb.o_cell=seed_cell(layer_id,pos.eta(),pos.phi());')
after('        const auto& tb = kv.second;','        if(tb.n_layers>0 && tb.o_cell>=0)snap.cells.push_back(tb.o_cell);')
after('        snap.tracks.push_back({px, py, pz, e, eta_imp, phi_imp});','        snap.accepted.push_back(tb.o_cell);')
edit('Jet6D& pf_jet) {','Jet6D& pf_jet, bool pf_only=false) {\n    if(!pf_only){')
after('    calo_jet = clusterLeadingJet(calo_inputs);','    }')
edit('} // namespace',(code/'occupancy.hpp').read_text()+'\n} // namespace')
edit('    runManager->Initialize();\n\n    g_em_sat = G4LossTableManager::Instance()->EmSaturation();',r'''
    // Only the PDG charge lookup is needed for generator-level comparisons.
    if(std::getenv("LS_STUDY") && std::string(std::getenv("LS_STUDY"))=="truth"){
        physList->ConstructParticle();
        G4ParticleTable::GetParticleTable()->SetReadiness();
    }else{
        runManager->Initialize();
        g_em_sat = G4LossTableManager::Instance()->EmSaturation();
    }''')
# Optional binary format accompanies an unchanged production-format library.
after('        std::ofstream ofs(out_bin, std::ios::binary);',r'''
        std::ofstream aux(out_bin+".occ",std::ios::binary);
        if(!aux)throw std::runtime_error("Cannot create marker library");''')
after('            auto rec = buildMinBiasRecord(snap, c_hcal);','            put_snap(aux,snap);')
# Four modes. With no LS_STUDY this preserves the stock detector and the stock keys.
after('    bool is_pair = (mode == "pair_pu");',r'''
    std::string option=std::getenv("LS_STUDY")?std::getenv("LS_STUDY"):"stock";
    bool truth_only=option=="truth";
    bool stress=option=="stress" || option=="pilot" || option=="smoke" || option=="linked" || option=="aux";
    bool pilot=option=="pilot"||option=="smoke";
    bool linked=option=="linked";
    if(!truth_only&&!stress&&option!="stock")throw std::runtime_error("unrecognized study");
    int stop_after=std::getenv("LS_STOP")?std::stoi(std::getenv("LS_STOP")):100000000;
    int accepted=0;
    ViewStudy study;
    study.extra_overlay=option=="aux";
''')
edit('    bool use_pu = (mb_path != "NONE");',r'''    bool use_pu = !stress && !truth_only && (mb_path != "NONE");
    if(stress)study.open(mb_path,out_tsv);
''')
edit('    // mu = 0 (always include +2.5% JES for both pair_pu CRN and single_pu R5 target!)',
'''    if(!truth_only&&!stress){
    // nominal header''')
edit("    ofs << '\\n';\n\n    auto t_start = ", "    }\n    ofs << '\\n';\n\n    auto t_start = ")
# Compare raw truth before transport and before selection. Fresh simulation selects on truth only.
after('        computeTruthGenJet(all_vis, all_nu, gen_jet, micro);',r'''
        if(truth_only||stress){
            ofs << n_proc << '\t';
            writeJet6D(ofs, gen_jet);
            ofs << '\t' << micro.f_ch << '\t' << micro.f_gamma << '\t' << micro.f_nh
                << '\t' << micro.f_lep << '\t' << micro.f_nu
                << '\t' << micro.n_ch << '\t' << micro.n_gamma << '\t' << micro.n_nh << '\n';
            if(truth_only||(!linked&&option!="smoke"&&(!gen_jet.has_jet||gen_jet.pt<150.||gen_jet.abseta>=2.))){
                n_proc++;evt=ascii_in.read_next_event();continue;
            }
        }
''')
after('        ShowerSnapshot snap1 = captureSnapshot(ts1);',r'''        if(stress&&!linked)snap1=captureSnapshot(domain(base_seed,n_proc,0x41,1));''')
after('            snap2 = captureSnapshot(ts2);',r'''            if(stress&&!linked)snap2=captureSnapshot(domain(base_seed,n_proc,0x41,2));''')
edit('        // Write truth + mu=0 (nominal + zero-cost CRN/R5 +2.5% JES)',r'''
        if(stress) {
            bool check=(accepted==0 || option=="smoke" || linked);
            // Each pilot shard's first five accepted records include the 0, 40,
            // 140 pileup diagnostics. All other records use 200 only.
            study.observe(n_proc,base_seed,c_hcal,snap1,snap2,is_pair,pilot,check,(pilot&&accepted<5)||linked);
            ++accepted; ++n_proc;
            if(accepted>=stop_after)break;
            evt=ascii_in.read_next_event();continue;
        }
''')
# linked is a stock-key comparison at selected original ordinals. New results
# always use their own explicit domain tags.
edit('uint64_t trseed=domain(root,event,0x41,j);','uint64_t trseed=stock_keys?splitmix64(root ^ splitmix64(n+0x1111ULL)):domain(root,event,0x41,j);')
after('struct ViewStudy{','    bool stock_keys=false;')
after('    ViewStudy study;','    study.stock_keys=linked;')
after('                uint64_t p=domain(root,i,0x50+mu,k),s=domain(root,i,0x180+mu,k);',
'''                if(stock_keys&&mu>0){int ix=mu==40?0:mu==140?1:2;p=splitmix64(root^splitmix64(uint64_t(i)*17+ix*3+k));}''')
after('    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();',
'''    std::cout<<"OCCUPANCY accepted="<<accepted<<" calo_checks="<<study.checked<<" nmb="<<study.lib.offsets.size()<<std::endl;''')
if __name__=='__main__':
    dest=pathlib.Path(sys.argv[1])
    if dest.resolve()==src.resolve():raise ValueError("overwrite refused")
    with dest.open('x',encoding='utf8',newline='\n') as f:f.write(body)
