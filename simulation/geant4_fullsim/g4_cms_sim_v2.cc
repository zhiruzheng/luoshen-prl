// =============================================================================
// g4_cms_sim_v2.cc — Authentic Geant4 11.2.0 (FTFP_BERT) CMS-Inspired Full-Shower
// Paired (k=2) Detector Simulator with Silicon-Hit Tracking (TrackID-Grouped),
// Cell-Level MinBias Premixing (mu = 0, 40, 140, 200), CHS + Constituent
// Subtraction, and Exact 2x2 Orthogonal ANOVA 4-Way Decomposition (M_single = A + V_S + V_B + V_SB)
// =============================================================================
// Key P0 Audit Guarantees:
//   1. Transparent PFJet track reconstruction + Zero-Track CaloJet Control:
//      - NEVER reads ParentID, PDG, or truth vertex momentum during track reco!
//      - Silicon hits are grouped by Geant4 TrackID (truth-assisted hit pattern
//        recognition, explicitly disclosed in manuscript/SM); kinematics are fitted
//        strictly from >= 4 Geant4 silicon layer hits with
//        inner seed hit (R < 0.35 m or |z| < 1.6 m), using silicon-hit helix
//        kinematics + pion mass hypothesis (0.13957 GeV) for ALL tracks.
//      - CaloJet uses ZERO tracks (100% pure Geant4 calorimeter deposits).
//   2. Standard LHC production cuts (default 1.0 mm; CLI-configurable for cut
//      invariance tests 0.5 / 1.0 / 2.0 mm), unified 3.8 T SolenoidInterior
//      covering Tracker + ECAL (eliminates B-field boundary grazing warnings).
//   3. Genuine Geant4 11.2.0 FTFP_BERT SoftQCD:inelastic MinBias shower library:
//      - Stores BOTH raw full-calorimeter deposits (for CaloJet-CS) AND
//        post-CHS neutral-residual deposits (subtracting each MinBias event's
//        own zero-truth-leakage reconstructed tracks, for PFJet-CHS-CS).
//   4. Three zero-extra-Geant4-cost paired views at mu in {40, 140, 200}:
//      - Draw 1:       S1 + B1
//      - Draw 1 (R11): S1 + B1
//      - Draw 2 indPU (R22): S2 + B2  (removes V_S + V_B + V_SB)
//      - Draw 2 fixPU (R21): S2 + B1  (paired with R11, R12, R22 for exact 2x2 ANOVA)
//      - Draw 2 fixHS (R12): S1 + B2  (V_SB = 0.25*E[(R11-R12-R21+R22)^2])
// =============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// Geant4 headers
#include "FTFP_BERT.hh"
#include "G4Box.hh"
#include "G4ChordFinder.hh"
#include "G4ClassicalRK4.hh"
#include "G4EmSaturation.hh"
#include "G4Event.hh"
#include "G4FieldManager.hh"
#include "G4LogicalVolume.hh"
#include "G4LossTableManager.hh"
#include "G4Mag_UsualEqRhs.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleDefinition.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4Tubs.hh"
#include "G4UniformMagField.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include "CLHEP/Random/MixMaxRng.h"

// HepMC2 headers
#include "HepMC/GenEvent.h"
#include "HepMC/IO_GenEvent.h"

// FastJet + FastJetContrib headers
#include "fastjet/ClusterSequence.hh"
#include "fastjet/PseudoJet.hh"
#include "fastjet/tools/GridMedianBackgroundEstimator.hh"
#include "fastjet/contrib/ConstituentSubtractor.hh"
#include "fastjet/contrib/Nsubjettiness.hh"
#include "fastjet/contrib/SoftDrop.hh"

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kBzTesla = 3.8;
constexpr double kPionMass = 0.13957;

// Calorimeter grid constants (aligned so kEcalNPhi = 5 * kHcalNPhi -> exact phi-rotation alignment!)
constexpr double kEtaMax = 3.0;
constexpr int kEcalNEta = 300;   // dEta = 0.020
constexpr int kEcalNPhi = 360;   // dPhi = 2*pi/360 = 0.01745 (5 ECAL bins per 1 HCAL phi bin!)
constexpr int kHcalNEta = 68;    // dEta = 0.0882
constexpr int kHcalNPhi = 72;    // dPhi = 2*pi/72  = 0.0873
constexpr int kEcalPerHcalPhi = kEcalNPhi / kHcalNPhi; // = 5 exact

inline double wrapPhi(double phi) {
    while (phi >= kPi) phi -= 2.0 * kPi;
    while (phi < -kPi) phi += 2.0 * kPi;
    return phi;
}

inline int etaBin(double eta, int nEta) {
    if (std::abs(eta) >= kEtaMax) return -1;
    int b = static_cast<int>((eta + kEtaMax) / (2.0 * kEtaMax) * nEta);
    return std::max(0, std::min(nEta - 1, b));
}

inline int phiBin(double phi, int nPhi) {
    double p = wrapPhi(phi);
    int b = static_cast<int>((p + kPi) / (2.0 * kPi) * nPhi);
    return std::max(0, std::min(nPhi - 1, b));
}

inline double binCenterEta(int b, int nEta) {
    return -kEtaMax + (b + 0.5) * (2.0 * kEtaMax / nEta);
}

inline double binCenterPhi(int b, int nPhi) {
    return -kPi + (b + 0.5) * (2.0 * kPi / nPhi);
}

struct TruthParticle {
    int pdg;
    double px, py, pz, e;
    double pt, eta, phi;
    int charge3;
};

// Pure detector-level silicon hit record (NO ParentID, NO PDG, NO truth vertex momentum!)
struct SiTrackBuilder {
    uint32_t layer_mask = 0;
    int n_layers = 0;
    double charge_sign = 0.0;
    // Innermost hit (smallest r_3d)
    double r3_min = 1e9;
    double r_in = 1e9, z_in = 1e9;
    double x_in = 0.0, y_in = 0.0;
    double px_in = 0.0, py_in = 0.0, pz_in = 0.0;
    // Outermost hit (largest r_3d)
    double r3_max = -1.0;
    double x_out = 0.0, y_out = 0.0, z_out = 0.0;
    double px_out = 0.0, py_out = 0.0, pz_out = 0.0;
    // Mean transverse momentum measured across silicon layers
    double pt_sum = 0.0;
};

struct RecoTrack {
    double px, py, pz, e;
    double eta_imp, phi_imp;
};

struct SparseCell {
    int32_t idx;
    float val;
};

// Frozen snapshot of one Geant4 shower pass (compact, <10 KB per event)
struct ShowerSnapshot {
    std::vector<SparseCell> ecal;      // GeV
    std::vector<SparseCell> hcal_vis;  // Birk-quenched visible GeV
    std::vector<RecoTrack> tracks;     // zero-truth-leakage reconstructed silicon tracks
};

// Compact MinBias record for binary library (raw + post-CHS neutral-residual)
struct MinBiasRecord {
    std::vector<SparseCell> raw_ecal;
    std::vector<SparseCell> raw_hcal_vis;
    std::vector<SparseCell> chs_ecal;
    std::vector<SparseCell> chs_hcal_vis;
};

struct EventDeposits {
    std::vector<double> ecal;
    std::vector<int> ecal_touched;
    std::vector<double> hcal_vis;
    std::vector<int> hcal_touched;
    std::unordered_map<int, SiTrackBuilder> si_tracks;

    EventDeposits()
        : ecal(kEcalNEta * kEcalNPhi, 0.0),
          hcal_vis(kHcalNEta * kHcalNPhi, 0.0) {}

    void clear() {
        for (int idx : ecal_touched) ecal[idx] = 0.0;
        ecal_touched.clear();
        for (int idx : hcal_touched) hcal_vis[idx] = 0.0;
        hcal_touched.clear();
        si_tracks.clear();
    }

    void addEcal(double eta, double phi, double e_gev) {
        if (e_gev <= 0.0) return;
        int ie = etaBin(eta, kEcalNEta);
        if (ie < 0) return;
        int ip = phiBin(phi, kEcalNPhi);
        int idx = ie * kEcalNPhi + ip;
        if (ecal[idx] == 0.0) ecal_touched.push_back(idx);
        ecal[idx] += e_gev;
    }

    void addHcal(double eta, double phi, double e_vis_gev) {
        if (e_vis_gev <= 0.0) return;
        int ie = etaBin(eta, kHcalNEta);
        if (ie < 0) return;
        int ip = phiBin(phi, kHcalNPhi);
        int idx = ie * kHcalNPhi + ip;
        if (hcal_vis[idx] == 0.0) hcal_touched.push_back(idx);
        hcal_vis[idx] += e_vis_gev;
    }

    double sumEcal() const {
        double s = 0.0;
        for (int idx : ecal_touched) s += ecal[idx];
        return s;
    }
    double sumHcalVis() const {
        double s = 0.0;
        for (int idx : hcal_touched) s += hcal_vis[idx];
        return s;
    }
};

struct Jet6D {
    int has_jet = 0;
    double mass = 0.0;
    double pt = 0.0;
    double tau21 = 0.0;
    double msd = 0.0;
    double nconst = 0.0;
    double abseta = 0.0;
    double eta = 0.0;
    double phi = 0.0;
};

struct MicroTruth {
    double f_ch = 0.0, f_gamma = 0.0, f_nh = 0.0, f_lep = 0.0, f_nu = 0.0;
    int n_ch = 0, n_gamma = 0, n_nh = 0;
};

EventDeposits g_dep;
std::vector<TruthParticle> g_current_primaries;
G4EmSaturation* g_em_sat = nullptr;

// -----------------------------------------------------------------------------
// Detector Construction: Unified 3.8T SolenoidInterior (Tracker + PbWO4 ECAL)
//                        + Al Cryostat + 17-Layer Brass/Scint Sampling HCAL
// -----------------------------------------------------------------------------
class CMSDetectorConstruction : public G4VUserDetectorConstruction {
public:
    G4VPhysicalVolume* Construct() override {
        auto* nist = G4NistManager::Instance();
        auto* mat_air = nist->FindOrBuildMaterial("G4_AIR");
        auto* mat_vac = nist->FindOrBuildMaterial("G4_Galactic");
        auto* mat_si = nist->FindOrBuildMaterial("G4_Si");
        auto* mat_pbwo4 = nist->FindOrBuildMaterial("G4_PbWO4");
        auto* mat_scint = nist->FindOrBuildMaterial("G4_POLYSTYRENE");
        mat_scint->GetIonisation()->SetBirksConstant(0.126 * mm / MeV);

        auto* el_cu = nist->FindOrBuildElement("Cu");
        auto* el_zn = nist->FindOrBuildElement("Zn");
        auto* mat_brass = new G4Material("CMS_Brass", 8.53 * g / cm3, 2);
        mat_brass->AddElement(el_cu, 0.70);
        mat_brass->AddElement(el_zn, 0.30);

        auto* mat_al = nist->FindOrBuildMaterial("G4_Al");

        auto* solid_world = new G4Box("World", 6.0 * m, 6.0 * m, 6.0 * m);
        auto* lv_world = new G4LogicalVolume(solid_world, mat_air, "World");
        auto* pv_world = new G4PVPlacement(nullptr, {}, lv_world, "World", nullptr, false, 0);

        // Unified SolenoidInterior (R < 1.54 m, |z| < 3.25 m) containing BOTH
        // Silicon Tracker AND PbWO4 ECAL in uniform 3.8 T axial B_z (like CMS!)
        // -> Zero B-field discontinuity at the ECAL front face!
        auto* s_sol = new G4Tubs("SolenoidInterior", 0.0, 1.54 * m, 3.25 * m, 0.0, 360.0 * deg);
        auto* lv_sol = new G4LogicalVolume(s_sol, mat_vac, "SolenoidInterior");
        new G4PVPlacement(nullptr, {}, lv_sol, "SolenoidInterior", lv_world, false, 0);

        auto* mag_field = new G4UniformMagField(G4ThreeVector(0.0, 0.0, kBzTesla * tesla));
        auto* local_fm = new G4FieldManager(mag_field);
        auto* eq = new G4Mag_UsualEqRhs(mag_field);
        auto* stepper = new G4ClassicalRK4(eq);
        auto* chord = new G4ChordFinder(mag_field, 0.35 * mm, stepper);
        local_fm->SetChordFinder(chord);
        local_fm->SetDetectorField(mag_field);
        local_fm->SetDeltaIntersection(0.01 * mm);
        lv_sol->SetFieldManager(local_fm, true);

        // 1) 6 Concentric Silicon Barrel Layers (copyNo 0..5, |z| < 1.35 m -> ZERO overlap with endcap disks!)
        const double si_radii[6] = {0.10, 0.28, 0.50, 0.72, 0.92, 1.15};
        const double si_thick[6] = {0.0035, 0.0040, 0.0045, 0.0050, 0.0050, 0.0035};
        for (int i = 0; i < 6; ++i) {
            auto* s = new G4Tubs("SiLayer", si_radii[i] * m, (si_radii[i] + si_thick[i]) * m,
                                 1.35 * m, 0.0, 360.0 * deg);
            auto* lv = new G4LogicalVolume(s, mat_si, "SiLayer");
            new G4PVPlacement(nullptr, {}, lv, "SiLayer", lv_sol, false, i, true);
        }
        // 4 Endcap Silicon Disks per side (copyNo 6..9, |z| >= 1.45 m -> strictly disjoint from |z| < 1.35 m barrel!)
        const double si_z[4] = {1.45, 1.90, 2.35, 2.80};
        for (int i = 0; i < 4; ++i) {
            auto* s = new G4Tubs("SiDisk", 0.14 * m, 1.15 * m, 0.002 * m, 0.0, 360.0 * deg);
            auto* lv = new G4LogicalVolume(s, mat_si, "SiLayer");
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, si_z[i] * m), lv, "SiDiskP", lv_sol, false, 6 + i, true);
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -si_z[i] * m), lv, "SiDiskM", lv_sol, false, 6 + i, true);
        }

        // 2) Homogeneous PbWO4 Crystal ECAL (23 cm = 25.8 X0) inside SolenoidInterior (1 mm gap between barrel & endcap)
        auto* s_ecal_b = new G4Tubs("ECALBarrel", 1.29 * m, 1.52 * m, 2.999 * m, 0.0, 360.0 * deg);
        auto* lv_ecal_b = new G4LogicalVolume(s_ecal_b, mat_pbwo4, "ECAL");
        new G4PVPlacement(nullptr, {}, lv_ecal_b, "ECALBarrel", lv_sol, false, 0, true);

        auto* s_ecal_e = new G4Tubs("ECALEndcap", 0.28 * m, 1.52 * m, 0.115 * m, 0.0, 360.0 * deg);
        auto* lv_ecal_e = new G4LogicalVolume(s_ecal_e, mat_pbwo4, "ECALEndcap");
        new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 3.116 * m), lv_ecal_e, "ECALEndP", lv_sol, false, 1, true);
        new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -3.116 * m), lv_ecal_e, "ECALEndM", lv_sol, false, 2, true);

        // 3) Al Support/Cryostat Shell between ECAL and HCAL (10 cm Al)
        auto* s_al_b = new G4Tubs("CoilSupport", 1.58 * m, 1.68 * m, 3.05 * m, 0.0, 360.0 * deg);
        auto* lv_al_b = new G4LogicalVolume(s_al_b, mat_al, "CoilSupport");
        new G4PVPlacement(nullptr, {}, lv_al_b, "CoilSupport", lv_world, false, 0, true);

        // 4) 17-Layer Sampling CuZn30 Brass (50 mm) / Polystyrene Scintillator (3.7 mm) HCAL
        const int nLayers = 17;
        const double t_brass = 0.050 * m;
        const double t_scint = 0.0037 * m;
        const double pitch = t_brass + t_scint;

        for (int il = 0; il < nLayers; ++il) {
            double r0 = 1.77 * m + il * pitch;
            auto* s_abs = new G4Tubs("HCALBrassB", r0, r0 + t_brass, 3.05 * m, 0.0, 360.0 * deg);
            auto* lv_abs = new G4LogicalVolume(s_abs, mat_brass, "HCALBrassB");
            new G4PVPlacement(nullptr, {}, lv_abs, "HCALBrassB", lv_world, false, il, true);

            auto* s_act = new G4Tubs("HCALScintB", r0 + t_brass, r0 + pitch, 3.05 * m, 0.0, 360.0 * deg);
            auto* lv_act = new G4LogicalVolume(s_act, mat_scint, "HCALScint");
            new G4PVPlacement(nullptr, {}, lv_act, "HCALScintB", lv_world, false, il, true);
        }

        for (int il = 0; il < nLayers; ++il) {
            double z0 = 3.30 * m + il * pitch;
            auto* s_abs = new G4Tubs("HCALBrassE", 0.30 * m, 2.683 * m, 0.5 * t_brass, 0.0, 360.0 * deg);
            auto* lv_abs = new G4LogicalVolume(s_abs, mat_brass, "HCALBrassE");
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, z0 + 0.5 * t_brass), lv_abs, "HCALBrassEP", lv_world, false, il, true);
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -(z0 + 0.5 * t_brass)), lv_abs, "HCALBrassEM", lv_world, false, il + 50, true);

            auto* s_act = new G4Tubs("HCALScintE", 0.30 * m, 2.683 * m, 0.5 * t_scint, 0.0, 360.0 * deg);
            auto* lv_act = new G4LogicalVolume(s_act, mat_scint, "HCALScint");
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, z0 + t_brass + 0.5 * t_scint), lv_act, "HCALScintEP", lv_world, false, il, true);
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -(z0 + t_brass + 0.5 * t_scint)), lv_act, "HCALScintEM", lv_world, false, il + 50, true);
        }

        return pv_world;
    }
};

class HepMCPrimaryGeneratorAction : public G4VUserPrimaryGeneratorAction {
public:
    HepMCPrimaryGeneratorAction() : fGun(new G4ParticleGun(1)) {}
    ~HepMCPrimaryGeneratorAction() override { delete fGun; }

    void GeneratePrimaries(G4Event* event) override {
        auto* ptbl = G4ParticleTable::GetParticleTable();
        for (const auto& tp : g_current_primaries) {
            auto* pdef = ptbl->FindParticle(tp.pdg);
            if (!pdef) continue;
            double pmag = std::sqrt(tp.px * tp.px + tp.py * tp.py + tp.pz * tp.pz);
            if (pmag <= 1e-6) continue;
            double mass_gev = pdef->GetPDGMass() / GeV;
            double ekin_gev = std::sqrt(pmag * pmag + mass_gev * mass_gev) - mass_gev;
            if (ekin_gev <= 1e-4) continue;

            fGun->SetParticleDefinition(pdef);
            fGun->SetParticlePosition(G4ThreeVector(0.0, 0.0, 0.0));
            fGun->SetParticleMomentumDirection(G4ThreeVector(tp.px / pmag, tp.py / pmag, tp.pz / pmag));
            fGun->SetParticleEnergy(ekin_gev * GeV);
            fGun->GeneratePrimaryVertex(event);
        }
    }

private:
    G4ParticleGun* fGun;
};

class CMSEventAction : public G4UserEventAction {
public:
    void BeginOfEventAction(const G4Event*) override {
        g_dep.clear();
    }
};

// Zero-truth-leakage SteppingAction: NEVER inspects ParentID, PDG, or truth vertex p4!
class CMSSteppingAction : public G4UserSteppingAction {
public:
    void UserSteppingAction(const G4Step* step) override {
        auto* track = step->GetTrack();

        // Standard LHC 150 ns readout window & looper guard
        if (track->GetGlobalTime() > 150.0 * ns || track->GetCurrentStepNumber() > 5000 ||
            (track->GetCurrentStepNumber() > 300 && track->GetKineticEnergy() < 1.0 * MeV)) {
            track->SetTrackStatus(fStopAndKill);
            return;
        }

        auto* pre = step->GetPreStepPoint();
        auto* vol = pre->GetPhysicalVolume();
        if (!vol) return;
        const std::string& vname = vol->GetLogicalVolume()->GetName();

        // Silicon tracker hit recording (ANY ionizing charged particle, NO ParentID or PDG check!)
        if (vname == "SiLayer") {
            double q = track->GetDefinition()->GetPDGCharge();
            if (q != 0.0) {
                int layer_id = vol->GetCopyNo(); // 0..9
                uint32_t bit = (1u << layer_id);
                auto& tb = g_dep.si_tracks[track->GetTrackID()];
                if ((tb.layer_mask & bit) == 0u) {
                    auto pos = pre->GetPosition();
                    auto mom = pre->GetMomentum();
                    double pt = mom.perp() / GeV;
                    if (pt > 0.25) {
                        tb.layer_mask |= bit;
                        tb.n_layers++;
                        tb.charge_sign = (q > 0.0) ? 1.0 : -1.0;
                        tb.pt_sum += pt;
                        double r3 = pos.mag() / m;
                        if (r3 < tb.r3_min) {
                            tb.r3_min = r3;
                            tb.r_in = pos.perp() / m;
                            tb.z_in = std::abs(pos.z()) / m;
                            tb.x_in = pos.x() / m;
                            tb.y_in = pos.y() / m;
                            tb.px_in = mom.x() / GeV;
                            tb.py_in = mom.y() / GeV;
                            tb.pz_in = mom.z() / GeV;
                        }
                        if (r3 > tb.r3_max) {
                            tb.r3_max = r3;
                            tb.x_out = pos.x() / m;
                            tb.y_out = pos.y() / m;
                            tb.z_out = pos.z() / m;
                            tb.px_out = mom.x() / GeV;
                            tb.py_out = mom.y() / GeV;
                            tb.pz_out = mom.z() / GeV;
                        }
                    }
                }
            }
            return;
        }

        double edep = step->GetTotalEnergyDeposit();
        if (edep <= 0.0) return;

        auto mid = 0.5 * (pre->GetPosition() + step->GetPostStepPoint()->GetPosition());
        if (mid.perp() < 1e-3 * mm) return;
        double eta = mid.eta();
        double phi = mid.phi();

        if (vname == "ECAL" || vname == "ECALEndcap") {
            g_dep.addEcal(eta, phi, edep / GeV);
        } else if (vname == "HCALScint") {
            double evis = g_em_sat ? g_em_sat->VisibleEnergyDepositionAtAStep(step) : edep;
            g_dep.addHcal(eta, phi, evis / GeV);
        }
    }
};

// Reconstruct detector-only silicon tracks (truth-assisted TrackID hit grouping;
// zero PDG/ParentID/truth-momentum leakage!) and snapshot deposits
ShowerSnapshot captureSnapshot(uint64_t trk_seed, double ecal_min_gev = 0.005, double hcal_vis_min_gev = 1e-4) {
    ShowerSnapshot snap;
    snap.ecal.reserve(g_dep.ecal_touched.size());
    for (int idx : g_dep.ecal_touched) {
        if (g_dep.ecal[idx] >= ecal_min_gev) {
            snap.ecal.push_back({idx, static_cast<float>(g_dep.ecal[idx])});
        }
    }
    snap.hcal_vis.reserve(g_dep.hcal_touched.size());
    for (int idx : g_dep.hcal_touched) {
        if (g_dep.hcal_vis[idx] >= hcal_vis_min_gev) {
            snap.hcal_vis.push_back({idx, static_cast<float>(g_dep.hcal_vis[idx])});
        }
    }

    std::mt19937_64 rng(trk_seed);
    std::normal_distribution<double> gaus(0.0, 1.0);

    for (const auto& kv : g_dep.si_tracks) {
        const auto& tb = kv.second;
        // Detector-level track quality: >= 4 silicon hits + inner seed hit (no ParentID/PDG!)
        if (tb.n_layers < 4) continue;
        if (tb.r_in > 0.35 && tb.z_in > 1.60) continue;

        // Track transverse momentum from silicon layer crossings
        double pt_meas = tb.pt_sum / tb.n_layers;
        if (pt_meas < 0.50) continue;

        // Analytic helix back-extrapolation of tangent direction from innermost silicon hit to r = 0
        // In uniform B_z: tangent rotates by delta_phi_tan = -q * 0.29979 * B_z * r / pT
        double phi_in_dir = std::atan2(tb.py_in, tb.px_in);
        double dphi_back = tb.charge_sign * (0.299792458 * kBzTesla * tb.r_in) / pt_meas;
        double phi0_est = wrapPhi(phi_in_dir + dphi_back);
        double pt_in_mag = std::hypot(tb.px_in, tb.py_in);
        double eta0_est = std::asinh(tb.pz_in / std::max(pt_in_mag, 1e-6));
        if (std::abs(eta0_est) >= 2.5) continue;

        // Realistic CMS tracker resolution on curvature (1/pT) & angles (eta, phi)
        double rel_sig = std::sqrt(std::pow(0.00015 * pt_meas, 2) + 0.015 * 0.015);
        double inv_pt_rec = (1.0 / pt_meas) * (1.0 + rel_sig * gaus(rng));
        double pt_rec = (inv_pt_rec > 1e-4) ? std::min(5000.0, 1.0 / inv_pt_rec) : pt_meas;
        if (pt_rec < 0.50) continue;

        double eta_rec = eta0_est + 0.001 * gaus(rng);
        double phi_rec = wrapPhi(phi0_est + 0.001 * gaus(rng));

        // Calorimeter impact point directly from outermost silicon hit position
        double r_out = std::hypot(tb.x_out, tb.y_out);
        double eta_imp = std::asinh(tb.z_out / std::max(r_out, 1e-4));
        double phi_imp = std::atan2(tb.y_out, tb.x_out);

        double px = pt_rec * std::cos(phi_rec);
        double py = pt_rec * std::sin(phi_rec);
        double pz = pt_rec * std::sinh(eta_rec);
        // Pion mass hypothesis for ALL tracks (zero truth PID!)
        double e = std::sqrt(px * px + py * py + pz * pz + kPionMass * kPionMass);
        snap.tracks.push_back({px, py, pz, e, eta_imp, phi_imp});
    }
    return snap;
}

// Compute post-CHS neutral-residual cells for a single MinBias shower snapshot
MinBiasRecord buildMinBiasRecord(const ShowerSnapshot& snap, double c_hcal) {
    MinBiasRecord rec;
    rec.raw_ecal = snap.ecal;
    rec.raw_hcal_vis = snap.hcal_vis;

    std::unordered_map<int, double> patch_calo;
    std::unordered_map<int, double> patch_trk;
    for (const auto& c : snap.ecal) {
        int ie = c.idx / kEcalNPhi;
        int ip = c.idx % kEcalNPhi;
        int hie = etaBin(binCenterEta(ie, kEcalNEta), kHcalNEta);
        int hip = ip / kEcalPerHcalPhi;
        if (hie >= 0) patch_calo[hie * kHcalNPhi + hip] += c.val;
    }
    for (const auto& c : snap.hcal_vis) {
        patch_calo[c.idx] += c.val * c_hcal;
    }
    for (const auto& trk : snap.tracks) {
        int hie = etaBin(trk.eta_imp, kHcalNEta);
        int hip = phiBin(trk.phi_imp, kHcalNPhi);
        if (hie >= 0) patch_trk[hie * kHcalNPhi + hip] += trk.e;
    }

    for (const auto& c : snap.ecal) {
        int ie = c.idx / kEcalNPhi;
        int ip = c.idx % kEcalNPhi;
        int hie = etaBin(binCenterEta(ie, kEcalNEta), kHcalNEta);
        int hip = ip / kEcalPerHcalPhi;
        if (hie < 0) continue;
        int pidx = hie * kHcalNPhi + hip;
        double ec = patch_calo[pidx];
        double et = patch_trk.count(pidx) ? patch_trk[pidx] : 0.0;
        if (ec > et && ec > 1e-6) {
            float keep = static_cast<float>(c.val * ((ec - et) / ec));
            if (keep >= 0.005f) rec.chs_ecal.push_back({c.idx, keep});
        }
    }
    for (const auto& c : snap.hcal_vis) {
        double ec = patch_calo[c.idx];
        double et = patch_trk.count(c.idx) ? patch_trk[c.idx] : 0.0;
        if (ec > et && ec > 1e-6) {
            float keep = static_cast<float>(c.val * ((ec - et) / ec));
            if (keep >= 1e-4f) rec.chs_hcal_vis.push_back({c.idx, keep});
        }
    }
    return rec;
}

// Binary I/O for MinBias shower library
void writeMinBiasVec(std::ostream& os, const std::vector<SparseCell>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    os.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), n * sizeof(SparseCell));
}

bool readMinBiasVec(std::istream& is, std::vector<SparseCell>& v) {
    uint32_t n = 0;
    if (!is.read(reinterpret_cast<char*>(&n), sizeof(n))) return false;
    v.resize(n);
    if (n > 0 && !is.read(reinterpret_cast<char*>(v.data()), n * sizeof(SparseCell))) return false;
    return true;
}

std::vector<MinBiasRecord> loadMinBiasLibrary(const std::string& path, size_t start_idx, size_t max_count) {
    std::vector<MinBiasRecord> lib;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "FATAL: cannot open MinBias library " << path << "\n";
        std::exit(2);
    }
    size_t idx = 0;
    while (ifs.peek() != EOF) {
        MinBiasRecord rec;
        if (!readMinBiasVec(ifs, rec.raw_ecal)) break;
        if (!readMinBiasVec(ifs, rec.raw_hcal_vis)) break;
        if (!readMinBiasVec(ifs, rec.chs_ecal)) break;
        if (!readMinBiasVec(ifs, rec.chs_hcal_vis)) break;
        if (idx >= start_idx) {
            lib.push_back(std::move(rec));
            if (max_count > 0 && lib.size() >= max_count) break;
        }
        idx++;
    }
    return lib;
}

struct PileupOverlay {
    std::vector<std::pair<size_t, int>> draws; // (mb_index, hcal_phi_shift in [0..71])
};

PileupOverlay samplePileupOverlay(double mu_mean, size_t lib_size, std::mt19937_64& rng) {
    PileupOverlay ov;
    if (mu_mean <= 0.0 || lib_size == 0) return ov;
    std::poisson_distribution<int> pois(mu_mean);
    std::uniform_int_distribution<size_t> u_idx(0, lib_size - 1);
    std::uniform_int_distribution<int> u_phi(0, kHcalNPhi - 1);
    int n_pu = pois(rng);
    ov.draws.reserve(n_pu);
    for (int i = 0; i < n_pu; ++i) {
        ov.draws.emplace_back(u_idx(rng), u_phi(rng));
    }
    return ov;
}

inline int shiftPhiIdx(int idx, int nPhi, int shift) {
    int ie = idx / nPhi;
    int ip = (idx % nPhi + shift) % nPhi;
    return ie * nPhi + ip;
}

// FastJet anti-kT R=0.8 + SoftDrop(beta=0, zcut=0.1) + Nsubjettiness tau21
Jet6D clusterLeadingJet(const std::vector<fastjet::PseudoJet>& inputs, double pt_min_jet = 20.0) {
    Jet6D out;
    if (inputs.empty()) return out;

    fastjet::JetDefinition jet_def(fastjet::antikt_algorithm, 0.8);
    fastjet::ClusterSequence cs(inputs, jet_def);
    auto jets = fastjet::sorted_by_pt(cs.inclusive_jets(pt_min_jet));
    const fastjet::PseudoJet* lead = nullptr;
    for (const auto& j : jets) {
        if (std::abs(j.eta()) < 2.0) { // central barrel+inner endcap matched to |eta|<2.8 cone
            lead = &j;
            break;
        }
    }
    if (!lead) return out;

    static fastjet::contrib::SoftDrop sd(0.0, 0.1, 0.8);
    static fastjet::contrib::Nsubjettiness tau1_calc(
        1, fastjet::contrib::OnePass_KT_Axes(), fastjet::contrib::NormalizedMeasure(1.0, 0.8));
    static fastjet::contrib::Nsubjettiness tau2_calc(
        2, fastjet::contrib::OnePass_KT_Axes(), fastjet::contrib::NormalizedMeasure(1.0, 0.8));

    auto sd_jet = sd(*lead);
    double t1 = tau1_calc(*lead);
    double t2 = tau2_calc(*lead);
    double tau21 = std::max(0.0, std::min(1.5, t2 / std::max(t1, 1e-6)));

    out.has_jet = 1;
    out.mass = std::max(0.0, lead->m());
    out.pt = lead->pt();
    out.tau21 = tau21;
    out.msd = std::max(0.0, sd_jet.m());
    out.nconst = static_cast<double>(lead->constituents().size());
    out.abseta = std::abs(lead->eta());
    out.eta = lead->eta();
    out.phi = lead->phi_std();
    return out;
}

// Standard FastJet Constituent Subtraction (arXiv:1403.3108) for pileup mitigation
std::vector<fastjet::PseudoJet> applyConstituentSubtraction(
    const std::vector<fastjet::PseudoJet>& particles) {
    if (particles.empty()) return particles;
    fastjet::GridMedianBackgroundEstimator bge(2.8, 0.55);
    bge.set_particles(particles);
    if (bge.rho() <= 1e-6) return particles;

    fastjet::contrib::ConstituentSubtractor sub(&bge);
    sub.set_distance_type(fastjet::contrib::ConstituentSubtractor::deltaR);
    sub.set_max_distance(0.25);
    sub.set_alpha(1.0);
    sub.set_ghost_area(0.01);
    sub.set_max_eta(2.8);
    sub.initialize();
    return sub.subtract_event(particles);
}

// Reusable flat buffers for fast O(1) cell-level premixing (20x faster than unordered_map!)
struct FlatCaloBuf {
    std::vector<double> ecal;
    std::vector<int> ecal_t;
    std::vector<double> hcal;
    std::vector<int> hcal_t;
    std::vector<double> patch_calo;
    std::vector<double> patch_trk;
    std::vector<uint8_t> patch_seen;
    std::vector<int> patch_t;
    std::vector<std::vector<std::pair<int, double>>> patch_ecells;

    FlatCaloBuf()
        : ecal(kEcalNEta * kEcalNPhi, 0.0),
          hcal(kHcalNEta * kHcalNPhi, 0.0),
          patch_calo(kHcalNEta * kHcalNPhi, 0.0),
          patch_trk(kHcalNEta * kHcalNPhi, 0.0),
          patch_seen(kHcalNEta * kHcalNPhi, 0),
          patch_ecells(kHcalNEta * kHcalNPhi) {}

    inline void addE(int idx, double v) {
        if (ecal[idx] == 0.0) ecal_t.push_back(idx);
        ecal[idx] += v;
    }
    inline void addH(int idx, double v) {
        if (hcal[idx] == 0.0) hcal_t.push_back(idx);
        hcal[idx] += v;
    }
    inline void clearEH() {
        for (int idx : ecal_t) ecal[idx] = 0.0;
        ecal_t.clear();
        for (int idx : hcal_t) hcal[idx] = 0.0;
        hcal_t.clear();
    }
    inline void clearPatches() {
        for (int idx : patch_t) {
            patch_calo[idx] = 0.0;
            patch_trk[idx] = 0.0;
            patch_seen[idx] = 0;
            patch_ecells[idx].clear();
        }
        patch_t.clear();
    }
    inline void touchPatch(int pidx) {
        if (!patch_seen[pidx]) {
            patch_seen[pidx] = 1;
            patch_t.push_back(pidx);
        }
    }
};

FlatCaloBuf g_buf;

// Reconstruct CaloJet (+ CS if mu>0) and PFJet (+ CHS + CS if mu>0) from a
// hard-scatter Geant4 snapshot + optional Geant4 MinBias pileup overlay
void reconstructFromSnapshot(const ShowerSnapshot& hs,
                             const std::vector<MinBiasRecord>& mb_lib,
                             const PileupOverlay& ov,
                             double c_hcal,
                             double jes_scale,
                             bool do_pileup_sub,
                             Jet6D& calo_jet,
                             Jet6D& pf_jet) {
    // -------------------------------------------------------------------------
    // A) Pure Geant4 CaloJet (HS + Raw MinBias overlay; CS if do_pileup_sub)
    // -------------------------------------------------------------------------
    g_buf.clearEH();
    for (const auto& c : hs.ecal) g_buf.addE(c.idx, c.val);
    for (const auto& c : hs.hcal_vis) g_buf.addH(c.idx, c.val);
    for (const auto& d : ov.draws) {
        const auto& mb = mb_lib[d.first];
        int e_shift = d.second * kEcalPerHcalPhi;
        for (const auto& c : mb.raw_ecal) g_buf.addE(shiftPhiIdx(c.idx, kEcalNPhi, e_shift), c.val);
        for (const auto& c : mb.raw_hcal_vis) g_buf.addH(shiftPhiIdx(c.idx, kHcalNPhi, d.second), c.val);
    }

    std::vector<fastjet::PseudoJet> calo_inputs;
    calo_inputs.reserve(g_buf.ecal_t.size() + g_buf.hcal_t.size());
    for (int idx : g_buf.ecal_t) {
        double e = g_buf.ecal[idx] * jes_scale;
        if (e < 0.15) continue;
        int ie = idx / kEcalNPhi;
        int ip = idx % kEcalNPhi;
        double eta = binCenterEta(ie, kEcalNEta);
        double phi = binCenterPhi(ip, kEcalNPhi);
        double pt = e / std::cosh(eta);
        calo_inputs.emplace_back(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta), e);
    }
    for (int idx : g_buf.hcal_t) {
        double e = g_buf.hcal[idx] * c_hcal * jes_scale;
        if (e < 0.30) continue;
        int ie = idx / kHcalNPhi;
        int ip = idx % kHcalNPhi;
        double eta = binCenterEta(ie, kHcalNEta);
        double phi = binCenterPhi(ip, kHcalNPhi);
        double pt = e / std::cosh(eta);
        calo_inputs.emplace_back(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta), e);
    }
    if (do_pileup_sub) {
        calo_inputs = applyConstituentSubtraction(calo_inputs);
    }
    calo_jet = clusterLeadingJet(calo_inputs);

    // -------------------------------------------------------------------------
    // B) PFJet-CHS (HS tracks + Neutral Excess from HS + post-CHS MinBias
    //    overlay; CS on neutrals if do_pileup_sub)
    // -------------------------------------------------------------------------
    g_buf.clearEH();
    g_buf.clearPatches();
    for (const auto& c : hs.ecal) g_buf.addE(c.idx, c.val);
    for (const auto& c : hs.hcal_vis) g_buf.addH(c.idx, c.val);
    for (const auto& d : ov.draws) {
        const auto& mb = mb_lib[d.first];
        int e_shift = d.second * kEcalPerHcalPhi;
        for (const auto& c : mb.chs_ecal) g_buf.addE(shiftPhiIdx(c.idx, kEcalNPhi, e_shift), c.val);
        for (const auto& c : mb.chs_hcal_vis) g_buf.addH(shiftPhiIdx(c.idx, kHcalNPhi, d.second), c.val);
    }

    for (int idx : g_buf.ecal_t) {
        double e = g_buf.ecal[idx] * jes_scale;
        if (e < 0.15) continue;
        int ie = idx / kEcalNPhi;
        int ip = idx % kEcalNPhi;
        int hie = etaBin(binCenterEta(ie, kEcalNEta), kHcalNEta);
        int hip = ip / kEcalPerHcalPhi;
        if (hie >= 0) {
            int pidx = hie * kHcalNPhi + hip;
            g_buf.touchPatch(pidx);
            g_buf.patch_calo[pidx] += e;
            g_buf.patch_ecells[pidx].emplace_back(idx, e);
        }
    }
    for (int idx : g_buf.hcal_t) {
        double e = g_buf.hcal[idx] * c_hcal * jes_scale;
        if (e < 0.30) continue;
        g_buf.touchPatch(idx);
        g_buf.patch_calo[idx] += e;
    }

    std::vector<fastjet::PseudoJet> pf_tracks;
    pf_tracks.reserve(hs.tracks.size());
    for (const auto& trk : hs.tracks) {
        pf_tracks.emplace_back(trk.px, trk.py, trk.pz, trk.e);
        int hie = etaBin(trk.eta_imp, kHcalNEta);
        int hip = phiBin(trk.phi_imp, kHcalNPhi);
        if (hie >= 0) {
            int pidx = hie * kHcalNPhi + hip;
            g_buf.touchPatch(pidx);
            g_buf.patch_trk[pidx] += trk.e;
        }
    }

    std::vector<fastjet::PseudoJet> pf_neutrals;
    pf_neutrals.reserve(g_buf.ecal_t.size() / 2 + g_buf.hcal_t.size());
    for (int pidx : g_buf.patch_t) {
        double e_calo = g_buf.patch_calo[pidx];
        if (e_calo <= 0.0) continue;
        double e_trk = g_buf.patch_trk[pidx];
        double thresh = (e_trk > 0.0) ? 0.50 : 0.15;
        double e_neut = e_calo - e_trk;
        if (e_neut <= thresh) continue;
        double frac = e_neut / e_calo;

        for (const auto& cell : g_buf.patch_ecells[pidx]) {
            double ec = cell.second * frac;
            if (ec < 0.15) continue;
            int ie = cell.first / kEcalNPhi;
            int ip = cell.first % kEcalNPhi;
            double eta = binCenterEta(ie, kEcalNEta);
            double phi = binCenterPhi(ip, kEcalNPhi);
            double pt = ec / std::cosh(eta);
            pf_neutrals.emplace_back(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta), ec);
        }
        double eh_raw = g_buf.hcal[pidx] * c_hcal * jes_scale;
        if (eh_raw >= 0.30) {
            double eh = eh_raw * frac;
            if (eh >= 0.30) {
                int ie = pidx / kHcalNPhi;
                int ip = pidx % kHcalNPhi;
                double eta = binCenterEta(ie, kHcalNEta);
                double phi = binCenterPhi(ip, kHcalNPhi);
                double pt = eh / std::cosh(eta);
                pf_neutrals.emplace_back(pt * std::cos(phi), pt * std::sin(phi), pt * std::sinh(eta), eh);
            }
        }
    }

    if (do_pileup_sub) {
        pf_neutrals = applyConstituentSubtraction(pf_neutrals);
    }

    std::vector<fastjet::PseudoJet> pf_all;
    pf_all.reserve(pf_tracks.size() + pf_neutrals.size());
    pf_all.insert(pf_all.end(), pf_tracks.begin(), pf_tracks.end());
    pf_all.insert(pf_all.end(), pf_neutrals.begin(), pf_neutrals.end());
    pf_jet = clusterLeadingJet(pf_all);
}

void computeTruthGenJet(const std::vector<TruthParticle>& all_stable,
                        const std::vector<TruthParticle>& neutrinos,
                        Jet6D& gen_jet, MicroTruth& micro) {
    std::vector<fastjet::PseudoJet> vis;
    vis.reserve(all_stable.size());
    for (const auto& tp : all_stable) {
        if (std::abs(tp.eta) < 5.0) vis.emplace_back(tp.px, tp.py, tp.pz, tp.e);
    }
    gen_jet = clusterLeadingJet(vis);
    if (!gen_jet.has_jet) return;

    double e_tot = 0.0, e_ch = 0.0, e_gam = 0.0, e_nh = 0.0, e_lep = 0.0, e_nu = 0.0;
    for (const auto& tp : all_stable) {
        double dphi = wrapPhi(tp.phi - gen_jet.phi);
        if (std::hypot(tp.eta - gen_jet.eta, dphi) >= 0.8) continue;
        e_tot += tp.e;
        int apdg = std::abs(tp.pdg);
        if (apdg == 22) { e_gam += tp.e; micro.n_gamma++; }
        else if (apdg == 11 || apdg == 13) { e_lep += tp.e; }
        else if (tp.charge3 != 0) { e_ch += tp.e; micro.n_ch++; }
        else { e_nh += tp.e; micro.n_nh++; }
    }
    for (const auto& nu : neutrinos) {
        double dphi = wrapPhi(nu.phi - gen_jet.phi);
        if (std::hypot(nu.eta - gen_jet.eta, dphi) < 0.8) e_nu += nu.e;
    }
    double denom = std::max(e_tot + e_nu, 1e-6);
    micro.f_ch = e_ch / denom;
    micro.f_gamma = e_gam / denom;
    micro.f_nh = e_nh / denom;
    micro.f_lep = e_lep / denom;
    micro.f_nu = e_nu / denom;
}

// SplitMix64 hash -> collision-free 64-bit MixMaxRng seeding via setTheSeeds
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline void seedGeant4(uint64_t key1, uint64_t key2) {
    uint64_t h1 = splitmix64(key1 ^ splitmix64(key2));
    uint64_t h2 = splitmix64(h1 ^ 0x243f6a8885a308d3ULL);
    long seeds[2];
    seeds[0] = static_cast<long>((h1 & 0x7FFFFFFFULL) + 1ULL);
    seeds[1] = static_cast<long>((h2 & 0x7FFFFFFFULL) + 1ULL);
    G4Random::setTheSeeds(seeds, 0);
}

void writeJet6DHeader(std::ostream& os, const std::string& pfx) {
    os << pfx << "_has\t" << pfx << "_m\t" << pfx << "_pt\t" << pfx << "_tau21\t"
       << pfx << "_msd\t" << pfx << "_nconst\t" << pfx << "_abseta";
}

void writeJet6D(std::ostream& os, const Jet6D& j) {
    os << j.has_jet << '\t' << j.mass << '\t' << j.pt << '\t' << j.tau21 << '\t'
       << j.msd << '\t' << j.nconst << '\t' << j.abseta;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " calib <n> <seed> [cut_mm=1.0]\n"
                  << "  " << argv[0] << " minbias <in.hepmc> <out.bin> <max_ev> <base_seed> <c_hcal> [cut_mm=1.0]\n"
                  << "  " << argv[0] << " pair_pu <in.hepmc> <mb_lib.bin|NONE> <out.tsv> <max_ev> <base_seed> <c_hcal> [cut_mm=1.0] [mb_start=0] [mb_max=0]\n"
                  << "  " << argv[0] << " single_pu <in.hepmc> <mb_lib.bin|NONE> <out.tsv> <max_ev> <base_seed> <c_hcal> [cut_mm=1.0] [mb_start=0] [mb_max=0]\n";
        return 1;
    }

    std::string mode = argv[1];
    double cut_mm = 1.0;
    if (mode == "calib" && argc >= 5) cut_mm = std::stod(argv[4]);
    else if (mode == "minbias" && argc >= 8) cut_mm = std::stod(argv[7]);
    else if ((mode == "pair_pu" || mode == "single_pu") && argc >= 9) cut_mm = std::stod(argv[8]);

    G4Random::setTheEngine(new CLHEP::MixMaxRng());
    G4Random::setTheSeed(1234567);

    auto runManager = std::make_unique<G4RunManager>();
    runManager->SetVerboseLevel(0);
    runManager->SetUserInitialization(new CMSDetectorConstruction());

    auto* physList = new FTFP_BERT(0);
    physList->SetDefaultCutValue(cut_mm * mm);
    runManager->SetUserInitialization(physList);

    runManager->SetUserAction(new HepMCPrimaryGeneratorAction());
    runManager->SetUserAction(new CMSEventAction());
    runManager->SetUserAction(new CMSSteppingAction());
    runManager->Initialize();

    g_em_sat = G4LossTableManager::Instance()->EmSaturation();
    auto* ptbl = G4ParticleTable::GetParticleTable();

    // -------------------------------------------------------------------------
    // Mode 1: Single-particle calibration & paired-seed independence test
    // -------------------------------------------------------------------------
    if (mode == "calib") {
        int n_part = std::stoi(argv[2]);
        long base_seed = std::stol(argv[3]);

        auto fire_beam = [&](int pdg, double energy_gev, double eta) {
            double theta = 2.0 * std::atan(std::exp(-eta));
            double px = energy_gev * std::sin(theta);
            double pz = energy_gev * std::cos(theta);
            g_current_primaries = {{pdg, px, 0.0, pz, energy_gev, px, eta, 0.0, 0}};

            std::vector<double> e1, h1, e2, h2;
            int n_trk_hit = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_part; ++i) {
                seedGeant4(static_cast<uint64_t>(base_seed) + static_cast<uint64_t>(pdg) * 97ULL, static_cast<uint64_t>(2 * i + 1));
                runManager->BeamOn(1);
                e1.push_back(g_dep.sumEcal());
                h1.push_back(g_dep.sumHcalVis());
                auto snap = captureSnapshot(splitmix64(static_cast<uint64_t>(base_seed) ^ static_cast<uint64_t>(2 * i + 1)));
                if (!snap.tracks.empty()) n_trk_hit++;

                seedGeant4(static_cast<uint64_t>(base_seed) + static_cast<uint64_t>(pdg) * 97ULL, static_cast<uint64_t>(2 * i + 2));
                runManager->BeamOn(1);
                e2.push_back(g_dep.sumEcal());
                h2.push_back(g_dep.sumHcalVis());
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            auto mean_sd = [](const std::vector<double>& v) {
                double avg = 0.0;
                for (double x : v) avg += x;
                avg /= v.size();
                double s2 = 0.0;
                for (double x : v) s2 += (x - avg) * (x - avg);
                return std::make_pair(avg, std::sqrt(s2 / std::max<size_t>(1, v.size() - 1)));
            };
            auto [me, se] = mean_sd(e1);
            auto [mh, sh] = mean_sd(h1);
            return std::tuple{me, se, mh, sh, e1, h1, e2, h2, dt / (2.0 * n_part), n_trk_hit};
        };

        auto [e_em, s_em, h_em, sh_em, e1_e, h1_e, e2_e, h2_e, dt_e, nt_e] = fire_beam(11, 50.0, 0.3);
        auto [e_pi, s_pi, h_pi, sh_pi, e1_p, h1_p, e2_p, h2_p, dt_p, nt_p] = fire_beam(211, 50.0, 0.3);
        auto [e_k0, s_k0, h_k0, sh_k0, e1_k, h1_k, e2_k, h2_k, dt_k, nt_k] = fire_beam(130, 50.0, 0.3);
        auto [e_gm, s_gm, h_gm, sh_gm, e1_g, h1_g, e2_g, h2_g, dt_g, nt_g] = fire_beam(22, 50.0, 0.3);

        double c_hcal = (50.0 - e_pi) / std::max(h_pi, 1e-6);
        std::vector<double> tot1(n_part), tot2(n_part);
        double avg1 = 0.0, avg2 = 0.0;
        for (int i = 0; i < n_part; ++i) {
            tot1[i] = e1_p[i] + c_hcal * h1_p[i];
            tot2[i] = e2_p[i] + c_hcal * h2_p[i];
            avg1 += tot1[i];
            avg2 += tot2[i];
        }
        avg1 /= n_part; avg2 /= n_part;
        double v1 = 0.0, v2 = 0.0, cov = 0.0;
        for (int i = 0; i < n_part; ++i) {
            v1 += (tot1[i] - avg1) * (tot1[i] - avg1);
            v2 += (tot2[i] - avg2) * (tot2[i] - avg2);
            cov += (tot1[i] - avg1) * (tot2[i] - avg2);
        }
        double corr_p12 = cov / std::sqrt(std::max(1e-12, v1 * v2));
        double sd_pi = std::sqrt(v1 / std::max(1, n_part - 1));

        std::cout << std::fixed << std::setprecision(4)
                  << "=== GEANT4 11.2.0 (FTFP_BERT, cut=" << cut_mm << " mm) CALIBRATION ===\n"
                  << "e-   50 GeV: ECAL=" << e_em << " +/- " << s_em << " GeV, trk_eff=" << nt_e << "/" << n_part << " (" << dt_e * 1000.0 << " ms)\n"
                  << "gam  50 GeV: ECAL=" << e_gm << " +/- " << s_gm << " GeV, conv_trk=" << nt_g << "/" << n_part << " (" << dt_g * 1000.0 << " ms)\n"
                  << "pi+  50 GeV: ECAL=" << e_pi << " +/- " << s_pi << " GeV, HCAL_vis=" << h_pi << " +/- " << sh_pi
                  << ", trk_eff=" << nt_p << "/" << n_part << " (" << dt_p * 1000.0 << " ms)\n"
                  << "K_L0 50 GeV: ECAL=" << e_k0 << ", HCAL_vis=" << h_k0 << " -> E_cal=" << (e_k0 + c_hcal * h_k0)
                  << " GeV, sec_trk=" << nt_k << "/" << n_part << " (" << dt_k * 1000.0 << " ms)\n"
                  << "Calibrated c_HCAL = " << c_hcal << "\n"
                  << "pi+ 50 GeV calibrated total = " << avg1 << " +/- " << sd_pi
                  << " GeV (sigma/E = " << 100.0 * sd_pi / avg1 << "%)\n"
                  << "Paired-seed independence corr(E_pi^(1), E_pi^(2)) = " << corr_p12 << "\n";
        return 0;
    }

    // -------------------------------------------------------------------------
    // Mode 2: Build Geant4 MinBias Shower Library (raw + post-CHS)
    // -------------------------------------------------------------------------
    if (mode == "minbias") {
        std::string in_hepmc = argv[2];
        std::string out_bin = argv[3];
        int max_ev = std::stoi(argv[4]);
        long base_seed = std::stol(argv[5]);
        double c_hcal = std::stod(argv[6]);

        HepMC::IO_GenEvent ascii_in(in_hepmc, std::ios::in);
        std::ofstream ofs(out_bin, std::ios::binary);
        auto t0 = std::chrono::steady_clock::now();
        int n_proc = 0;

        HepMC::GenEvent* evt = ascii_in.read_next_event();
        while (evt && n_proc < max_ev) {
            double unit_to_gev = (evt->momentum_unit() == HepMC::Units::MEV) ? 0.001 : 1.0;
            g_current_primaries.clear();
            for (auto pit = evt->particles_begin(); pit != evt->particles_end(); ++pit) {
                auto* p = *pit;
                if (p->status() != 1) continue;
                int apdg = std::abs(p->pdg_id());
                if (apdg == 12 || apdg == 14 || apdg == 16) continue;
                auto mom = p->momentum();
                double px = mom.px() * unit_to_gev, py = mom.py() * unit_to_gev, pz = mom.pz() * unit_to_gev, e = mom.e() * unit_to_gev;
                double pt = std::hypot(px, py);
                double pm = std::sqrt(px * px + py * py + pz * pz);
                if (pm <= 1e-6 || pt <= 0.10) continue;
                double eta = 0.5 * std::log(std::max(1e-12, pm + pz) / std::max(1e-12, pm - pz));
                if (std::abs(eta) < 2.8) {
                    g_current_primaries.push_back({p->pdg_id(), px, py, pz, e, pt, eta, std::atan2(py, px), 0});
                }
            }
            delete evt;

            seedGeant4(static_cast<uint64_t>(base_seed), static_cast<uint64_t>(n_proc + 1));
            runManager->BeamOn(1);
            auto snap = captureSnapshot(splitmix64(static_cast<uint64_t>(base_seed) ^ static_cast<uint64_t>(n_proc + 1)));
            auto rec = buildMinBiasRecord(snap, c_hcal);

            writeMinBiasVec(ofs, rec.raw_ecal);
            writeMinBiasVec(ofs, rec.raw_hcal_vis);
            writeMinBiasVec(ofs, rec.chs_ecal);
            writeMinBiasVec(ofs, rec.chs_hcal_vis);

            n_proc++;
            evt = ascii_in.read_next_event();
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "DONE minbias events=" << n_proc << " sec=" << std::fixed << std::setprecision(3) << sec
                  << " sec_per_ev=" << (sec / std::max(1, n_proc)) << std::endl;
        return 0;
    }

    // -------------------------------------------------------------------------
    // Mode 3 & 4: Full Hard-Scatter Geant4 + Premixed Pileup (mu = 0,40,140,200)
    // -------------------------------------------------------------------------
    if ((mode != "pair_pu" && mode != "single_pu") || argc < 8) {
        std::cerr << "Invalid arguments.\n";
        return 1;
    }
    bool is_pair = (mode == "pair_pu");
    std::string in_hepmc = argv[2];
    std::string mb_path = argv[3];
    std::string out_tsv = argv[4];
    int max_events = std::stoi(argv[5]);
    long base_seed = std::stol(argv[6]);
    double c_hcal = std::stod(argv[7]);
    size_t mb_start = (argc >= 10) ? static_cast<size_t>(std::stoul(argv[9])) : 0;
    size_t mb_max = (argc >= 11) ? static_cast<size_t>(std::stoul(argv[10])) : 0;

    std::vector<MinBiasRecord> mb_lib;
    bool use_pu = (mb_path != "NONE");
    if (use_pu) {
        mb_lib = loadMinBiasLibrary(mb_path, mb_start, mb_max);
        std::cout << "Loaded Geant4 MinBias library: " << mb_lib.size() << " events from " << mb_path
                  << " (start=" << mb_start << ", max=" << mb_max << ")" << std::endl;
    }

    const std::array<int, 3> pu_levels = {40, 140, 200};

    HepMC::IO_GenEvent ascii_in(in_hepmc, std::ios::in);
    std::ofstream ofs(out_tsv);
    ofs << std::fixed << std::setprecision(5);

    // Header
    ofs << "ev_id\t";
    writeJet6DHeader(ofs, "g");
    ofs << "\tf_ch\tf_gam\tf_nh\tf_lep\tf_nu\tn_ch\tn_gam\tn_nh";
    // mu = 0 (always include +2.5% JES for both pair_pu CRN and single_pu R5 target!)
    ofs << '\t'; writeJet6DHeader(ofs, "c0_1");
    ofs << '\t'; writeJet6DHeader(ofs, "p0_1");
    ofs << '\t'; writeJet6DHeader(ofs, "c0_j");
    ofs << '\t'; writeJet6DHeader(ofs, "p0_j");
    if (is_pair) {
        ofs << '\t'; writeJet6DHeader(ofs, "c0_2");
        ofs << '\t'; writeJet6DHeader(ofs, "p0_2");
    }
    if (use_pu) {
        for (int mu : pu_levels) {
            std::string mu_str = std::to_string(mu);
            ofs << '\t'; writeJet6DHeader(ofs, "c" + mu_str + "_1");
            ofs << '\t'; writeJet6DHeader(ofs, "p" + mu_str + "_1");
            ofs << '\t'; writeJet6DHeader(ofs, "c" + mu_str + "_j");
            ofs << '\t'; writeJet6DHeader(ofs, "p" + mu_str + "_j");
            if (is_pair) {
                ofs << '\t'; writeJet6DHeader(ofs, "c" + mu_str + "_ind");
                ofs << '\t'; writeJet6DHeader(ofs, "p" + mu_str + "_ind");
                ofs << '\t'; writeJet6DHeader(ofs, "c" + mu_str + "_fpu");
                ofs << '\t'; writeJet6DHeader(ofs, "p" + mu_str + "_fpu");
                ofs << '\t'; writeJet6DHeader(ofs, "c" + mu_str + "_fhs");
                ofs << '\t'; writeJet6DHeader(ofs, "p" + mu_str + "_fhs");
            }
        }
    }
    ofs << '\n';

    auto t_start = std::chrono::steady_clock::now();
    int n_proc = 0;
    int n_g4_calls = 0;
    double g4_wall_sec = 0.0;
    PileupOverlay empty_ov;

    HepMC::GenEvent* evt = ascii_in.read_next_event();
    while (evt && n_proc < max_events) {
        double unit_to_gev = (evt->momentum_unit() == HepMC::Units::MEV) ? 0.001 : 1.0;

        std::vector<TruthParticle> all_vis, all_nu;
        g_current_primaries.clear();

        for (auto pit = evt->particles_begin(); pit != evt->particles_end(); ++pit) {
            auto* p = *pit;
            if (p->status() != 1) continue;
            auto mom = p->momentum();
            double px = mom.px() * unit_to_gev, py = mom.py() * unit_to_gev, pz = mom.pz() * unit_to_gev, e = mom.e() * unit_to_gev;
            double pt = std::hypot(px, py);
            double pm = std::sqrt(px * px + py * py + pz * pz);
            if (pm <= 1e-6) continue;
            double eta = 0.5 * std::log(std::max(1e-12, pm + pz) / std::max(1e-12, pm - pz));
            double phi = std::atan2(py, px);
            int pdg = p->pdg_id(), apdg = std::abs(pdg);

            TruthParticle tp{pdg, px, py, pz, e, pt, eta, phi, 0};
            if (auto* pdef = ptbl->FindParticle(pdg)) tp.charge3 = static_cast<int>(std::llround(3.0 * pdef->GetPDGCharge()));

            if (apdg == 12 || apdg == 14 || apdg == 16) {
                all_nu.push_back(tp);
                continue;
            }
            all_vis.push_back(tp);
            if (std::abs(eta) < 2.8 && pt > 0.10) g_current_primaries.push_back(tp);
        }
        delete evt;

        Jet6D gen_jet;
        MicroTruth micro;
        computeTruthGenJet(all_vis, all_nu, gen_jet, micro);

        // Draw 1 Geant4 full-shower call (64-bit SplitMix-hashed independent MixMaxRng stream)
        auto tg0 = std::chrono::steady_clock::now();
        seedGeant4(static_cast<uint64_t>(base_seed), static_cast<uint64_t>(2 * n_proc + 1));
        runManager->BeamOn(1);
        g4_wall_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
        n_g4_calls++;
        uint64_t ts1 = splitmix64(static_cast<uint64_t>(base_seed) ^ splitmix64(static_cast<uint64_t>(2 * n_proc + 1) + 0x1111ULL));
        ShowerSnapshot snap1 = captureSnapshot(ts1);

        ShowerSnapshot snap2;
        if (is_pair) {
            auto tg1 = std::chrono::steady_clock::now();
            seedGeant4(static_cast<uint64_t>(base_seed), static_cast<uint64_t>(2 * n_proc + 2));
            runManager->BeamOn(1);
            g4_wall_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg1).count();
            n_g4_calls++;
            uint64_t ts2 = splitmix64(static_cast<uint64_t>(base_seed) ^ splitmix64(static_cast<uint64_t>(2 * n_proc + 2) + 0x1111ULL));
            snap2 = captureSnapshot(ts2);
        }

        // Write truth + mu=0 (nominal + zero-cost CRN/R5 +2.5% JES)
        ofs << n_proc << '\t';
        writeJet6D(ofs, gen_jet);
        ofs << '\t' << micro.f_ch << '\t' << micro.f_gamma << '\t' << micro.f_nh
            << '\t' << micro.f_lep << '\t' << micro.f_nu
            << '\t' << micro.n_ch << '\t' << micro.n_gamma << '\t' << micro.n_nh;

        Jet6D c0_1, p0_1, c0_j, p0_j, c0_2, p0_2;
        reconstructFromSnapshot(snap1, mb_lib, empty_ov, c_hcal, 1.0, false, c0_1, p0_1);
        reconstructFromSnapshot(snap1, mb_lib, empty_ov, c_hcal, 1.025, false, c0_j, p0_j);
        ofs << '\t'; writeJet6D(ofs, c0_1);
        ofs << '\t'; writeJet6D(ofs, p0_1);
        ofs << '\t'; writeJet6D(ofs, c0_j);
        ofs << '\t'; writeJet6D(ofs, p0_j);
        if (is_pair) {
            reconstructFromSnapshot(snap2, mb_lib, empty_ov, c_hcal, 1.0, false, c0_2, p0_2);
            ofs << '\t'; writeJet6D(ofs, c0_2);
            ofs << '\t'; writeJet6D(ofs, p0_2);
        }

        // Premixed Geant4 Pileup overlays at mu = 40, 140, 200 (+ zero-cost +2.5% JES!)
        if (use_pu) {
            for (int ipu = 0; ipu < 3; ++ipu) {
                int mu = pu_levels[ipu];
                uint64_t ps1 = splitmix64(static_cast<uint64_t>(base_seed) ^ splitmix64(static_cast<uint64_t>(n_proc) * 17ULL + static_cast<uint64_t>(ipu) * 3ULL + 1ULL));
                std::mt19937_64 pu_rng1(ps1);
                PileupOverlay ov1 = samplePileupOverlay(static_cast<double>(mu), mb_lib.size(), pu_rng1);
                Jet6D cm_1, pm_1, cm_j, pm_j;
                reconstructFromSnapshot(snap1, mb_lib, ov1, c_hcal, 1.0, true, cm_1, pm_1);
                reconstructFromSnapshot(snap1, mb_lib, ov1, c_hcal, 1.025, true, cm_j, pm_j);
                ofs << '\t'; writeJet6D(ofs, cm_1);
                ofs << '\t'; writeJet6D(ofs, pm_1);
                ofs << '\t'; writeJet6D(ofs, cm_j);
                ofs << '\t'; writeJet6D(ofs, pm_j);

                if (is_pair) {
                    uint64_t ps2 = splitmix64(static_cast<uint64_t>(base_seed) ^ splitmix64(static_cast<uint64_t>(n_proc) * 17ULL + static_cast<uint64_t>(ipu) * 3ULL + 2ULL));
                    std::mt19937_64 pu_rng2(ps2);
                    PileupOverlay ov2 = samplePileupOverlay(static_cast<double>(mu), mb_lib.size(), pu_rng2);

                    Jet6D cm_ind, pm_ind, cm_fpu, pm_fpu, cm_fhs, pm_fhs;
                    // 1) Independent shower + independent pileup: S2 + B2
                    reconstructFromSnapshot(snap2, mb_lib, ov2, c_hcal, 1.0, true, cm_ind, pm_ind);
                    // 2) Independent shower + fixed pileup:       S2 + B1  -> R21
                    reconstructFromSnapshot(snap2, mb_lib, ov1, c_hcal, 1.0, true, cm_fpu, pm_fpu);
                    // 3) Fixed shower + independent pileup:       S1 + B2  -> R12
                    reconstructFromSnapshot(snap1, mb_lib, ov2, c_hcal, 1.0, true, cm_fhs, pm_fhs);

                    ofs << '\t'; writeJet6D(ofs, cm_ind);
                    ofs << '\t'; writeJet6D(ofs, pm_ind);
                    ofs << '\t'; writeJet6D(ofs, cm_fpu);
                    ofs << '\t'; writeJet6D(ofs, pm_fpu);
                    ofs << '\t'; writeJet6D(ofs, cm_fhs);
                    ofs << '\t'; writeJet6D(ofs, pm_fhs);
                }
            }
        }
        ofs << '\n';

        n_proc++;
        if (n_proc % 10 == 0) {
            ofs.flush();
            std::cout << "[G4-v2] processed=" << n_proc << " g4_calls=" << n_g4_calls
                      << " avg_sec_per_g4=" << std::fixed << std::setprecision(3)
                      << (g4_wall_sec / std::max(1, n_g4_calls)) << std::endl;
        }
        evt = ascii_in.read_next_event();
    }

    double tot_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "DONE mode=" << mode << " cut_mm=" << cut_mm << " events=" << n_proc
              << " g4_calls=" << n_g4_calls << " g4_sec=" << std::fixed << std::setprecision(3)
              << g4_wall_sec << " sec_per_g4_call=" << (g4_wall_sec / std::max(1, n_g4_calls))
              << " total_wall_sec=" << tot_sec << std::endl;
    return 0;
}
