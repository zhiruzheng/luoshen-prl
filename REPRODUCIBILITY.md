# Reproducibility Ledger for *Luoshen* (`Information Limits of Particle-Level Measurements and the Role of Repeated Detector Simulation`)

This file documents the exact C++ event-generation setup, parameterized fast-detector simulation cards, data shards, deterministic random seeds, and Python analysis scripts used to produce every number, figure, and table in `main_prl.pdf` and `supplement.pdf`.

---

## 1. Native C++ Event Generation & Parameterized Detector Simulation (`INPAC` Cluster)

All simulation binaries and `.npz` production pools reside in `${LUOSHEN_DATA_ROOT}/` (compiled under CERN `LCG_105` `x86_64-centos7-gcc12-opt` with `Pythia 8.310`, `Herwig 7.2.3`, `FastJet 3.4.1`, and `Delphes 3.5.1`).

### 1.1 Event Generator Configuration (`simulation/run2_cms/gen_zjets_hepmc.cc`)
- **Beam & Process**: Proton–proton collisions at $\sqrt{s} = 14\text{ TeV}$ (`Beams:eCM = 14000.`).
  - **QCD $Z+\text{jets}$ channel (`mode = monash`, `a14`)**: `WeakBosonAndParton:qqbar2gmZg = on`, `WeakBosonAndParton:qg2gmZq = on`, invisible recoil $Z \to \nu\bar{\nu}$ (`23:onMode = off`, `23:onIfAny = 12 14 16`, eliminating prompt-lepton jet overlap), parton-level phase-space cut `PhaseSpace:pTHatMin = 180.0` GeV.
  - **ATLAS A14 variation (`mode = a14`)**: `Tune:pp = 21` (ATLAS A14 central tune with `PartonLevel:MPI = on`, `ISR/FSR = on`).
  - **Cluster-hadronization variation (`Herwig 7.2.3`)**: Matched $pp \to Z(\to\nu\bar{\nu})+\text{jets}$ hard process at $\sqrt{s}=14\text{ TeV}$, $\hat{p}_T \ge 180\text{ GeV}$, cluster hadronization (`Herwig7` default tune).
  - **Boosted hadronic $W$ signal (`mode = zw`)**: `WeakDoubleBoson:ffbar2ZW = on` at $\sqrt{s}=14\text{ TeV}$, `23:onIfAny = 12 14 16` ($Z\to\nu\bar{\nu}$), hadronic `24:onIfAny = 1 2 3 4 5` ($W \to q\bar{q}'$), `PhaseSpace:pTHatMin = 210.0` GeV.
- **Deterministic Generator Seeds**: `Random:setSeed = on`, `Random:seed = <shard_seed>` (shards indexed deterministically by shard ID).

### 1.2 Delphes 3.5.1 CMS Fast-Simulation & Paired-Seed Protocol (`simulation/run2_cms/card_cms_prod.tcl`, `simulation/run2_cms/extract_k2_shard.py`)
- **Detector Card**: Standard Delphes 3.5.1 CMS card (`card_cms_prod.tcl`) with particle-flow (PF) tracks, electromagnetic/hadronic calorimeters, and anti-$k_t$ $R = 0.8$ jet clustering (`FastJetFinder`, `ParameterR = 0.8`, `JetPTMin = 20.0` GeV).
- **Paired ($k=2$) Simulation**: Each HepMC event record $X_i$ is simulated twice through `DelphesHepMC2` with two independent `RandomSeed` parameters (`seed_1`, `seed_2`), producing conditionally independent detector realizations $(Y_i^{(1)}, Y_i^{(2)})$ satisfying $Y_i^{(1)} \perp Y_i^{(2)} \mid X_i$ (`max |X_1 - X_2| = 0.0` verified across all $47{,}999$ pairs).
- **Common-Random-Number (CRN) JES Calibration (`simulation/run2_cms/card_cms_prod_jes25.tcl`)**: Shifts the CMS jet energy scale by $+2.5\%$ (`scale = 1.025`) while running with the *identical* `RandomSeed` as the nominal simulation on $12{,}000$ events (`nom_monash_crn_jes25.npz`).
- **Leading-Jet Retention & Baseline Inclusive Selection**:
  - `extract_k2_shard.py` extracts the leading truth anti-$k_t$ $R=0.8$ jet and leading reconstructed PF anti-$k_t$ $R=0.8$ jet ($p_T > 20\text{ GeV}$). Because $\hat{p}_T \ge 180\text{ GeV}$ ensures a hard recoil jet in essentially every event, baseline retention is near-inclusive (`47,999 / 48,000 = 99.998%` for `nom_monash_k2.npz`; `16,000 / 16,000` for `obs_closure_monash.npz`; `15,999 / 16,000` for `obs_a14.npz` and `obs_herwig7.npz`; `6,000 / 6,000` for `obs_zw_signal.npz`).
  - **Downstream Tight Acceptance-Cut Verification**: Tight reconstructed fiducial cuts $\mathcal{A} = \{p_{T,\mathrm{rec}} > 250\text{ GeV},\; |\eta_{\mathrm{rec}}| < 2.0\}$ (28.2% pass rate, 7.49% seed-discordance rate) are explicitly tested using the augmented absorbing-state space $\tilde{\mathcal{Y}} = \mathcal{A}\cup\{\varnothing\}$ with $g(\varnothing)\equiv 0$ and quintic $C^2$ boundary tapering in `run_inpac_p0_p1_p2_ult_audit.py` (`block3_absorbing_state_cut`).

### 1.3 Production `.npz` Datasets (`prod_data/`)

| File | Shape & Keys | Description |
| :--- | :--- | :--- |
| `nom_monash_k2.npz` | `X, Y1, Y2`: `(47999, 6)` | Nominal Pythia 8.310 Monash paired ($k=2$) simulation pool |
| `nom_monash_crn_jes25.npz` | `X, Y1, Y1_jes`: `(12000, 6)` | Same-seed CRN nominal vs $+2.5\%$ JES calibration pairs (verified median scale ratios `m=1.0250`, `p_T=1.0250`, `m_SD=1.0000`) |
| `obs_closure_monash.npz` | `X, Y`: `(16000, 6)` | Independent Pythia 8 Monash target pool (Regime R1) |
| `obs_a14.npz` | `X, Y`: `(15999, 6)` | Independent Pythia 8 ATLAS A14 target pool (Regime R2) |
| `obs_herwig7.npz` | `X, Y`: `(15999, 6)` | Independent Herwig 7.2.3 cluster-hadronization pool (Regime R3) |
| `obs_herwig7_jes25.npz` | `X, Y`: `(15999, 6)` | Independent Herwig 7.2.3 + $+2.5\%$ JES target pool (Regime R5) |
| `obs_zw_signal.npz` | `X, Y`: `(6000, 6)` | Independent $pp \to Z(\to\nu\bar{\nu})+W(\to q\bar{q}')$ signal pool (Regime R4) |
| `nom_monash_k2_micro15d.npz` | `X6, Y1_15, Y2_15`: `(12000, 6/15)` | Disjoint 15D PF/track/calorimeter/MET paired pool (Fig. 3b, Table S9) |
| `run2_truth_genparticle_12k.npz` | `X, Y1, Y2, C`: `(12000, 6/14)` | Disjoint Run-2 CMS truth `GenParticle` ($\Delta R<0.8$) 14-feature paired pool (Fig. 1c, Table S9) |
| `hllhc_pu/prod_data/phase2_puppi_mu{0,60,140,200}_*.npz` | `nom (16k pair + 16k extra)`, `targets (6k Py8, 2k ZW, 6k HW7)`, `rawref (1k)` | Official CMS Phase-II `PUPPI` substructure (`CMS_PhaseII_Substructure_200PU.tcl` + native 14 TeV Pythia 8 `MinBias_50k.pileup`, zero-cost exact CRN `+2.5%` JES, 256,000 calls across $\langle\mu\rangle\in\{0,60,140,200\}$, Fig. 2b–c, Fig. 4, Table S11) |

Six-dimensional macro-kinematic columns: `[m, p_T, tau_21, m_SD, N_const, |eta|]`. Additional nine columns in `Y1_15, Y2_15`: `[f_ch, log(E_had/E_em), jet_width, MET_proj, m_trk, f_pT_trk, f_E_gamma, f_E_nhad, MET]`.

---

## 2. Mapping of Analysis Scripts, Random Seeds, Figures, and Tables

| Script | Master Seeds | JSON Output | Manuscript Targets |
| :--- | :--- | :--- | :--- |
| `src/inpac_certifier_core.py` | Frozen per call | Core library | `PairedMM-KL`, `LQM-KL`, nonnegative-$\chi^2$ LQM, `Local-W2`, Coupled Betting, Batched `OmniFold` |
| `experiments/run_inpac_real_cpp_showdown.py` & `src/patch_cert_continuous_h.py` | `10000 + 137*t` (`t=0..4`) | `real_cpp_k2_delphes_showdown.json` | Fig. 1(a), Table S4 (5-trial point & 20-boot `OmniFold` / `IBU` / `Luoshen`) |
| `experiments/run_inpac_modern_baselines.py` | `10000 + 137*t` (`t=0..4`) | `real_cpp_modern_baselines.json` | Table S4 (`Ens-OF`, `OT-CFM`, `Iter-CFM`, 15-boot) |
| `experiments/run_inpac_p0_p1_closure.py` | `10000 + 137*t` (`t=0..19`) | `real_cpp_p0_p1_closure.json` | Fig. 2(b), Table S5 (4-component width decomposition & CRN transfer) |
| `experiments/run_inpac_v3_final_audit.py` | `30000 + 173*t`, `55000 + 211*t` (`t=0..19`) | `real_cpp_v3_final_audit.json` | Fig. 2(b), Fig. 4(b), Table S5, Table S7 (20-trial paired wins & exclusion) |
| `experiments/run_inpac_q4_info_limit_audit.py` | `20261217`, `42+999` | `real_cpp_q4_info_limit_audit.json` | Fig. 3(a), Section S3.2–S3.3 (48k bridge ladder & 3-way decomposition) |
| `experiments/run_inpac_final_closures.py` | `20261218` | `real_cpp_final_closures.json` | Fig. 3(b), Table S8 (12k 6D→10D→15D expansion & CPU-hours ledger) |
| `experiments/run_inpac_strict_lb_and_external_baselines.py` | `88000 + 137*t` (`t=0..19`) | `real_cpp_strict_lb_and_external_baselines.json` | Fig. 3(c), Fig. 4(a), Section S3.1, Table S6 (Calibrated reference LB, FLCI, OBU-1D) |
| `experiments/run_inpac_profli_closure.py`, `experiments/run_inpac_profli_part2_3.py` & `experiments/run_fw_cert_exact.py` | `71000+`, `82000+`, `93000+`, `55000+` | `real_cpp_profli_part2_3.json`, `real_cpp_fw_cert_exact.json` | Table S1 ($f_W$ scan), Table S2 ($2\times 2$ Bias/SD/RMSE), Table S3 (Pareto sweep) |
| `experiments/run_inpac_p0_p1_p2_ult_audit.py` & `experiments/run_b5_shards.py` | `20261217`, `88000+137*t`, `10000+97*sh` | `real_cpp_p0_p1_p2_ult_audit.json` | Fig. 1(b), Fig. 3(c), Section S3.2, Table S7 (Self-norm/Split-A UCB Witness B, MMD/Energy/KS + controls, Smooth-1D factorial controls, tight reco-cut absorbing state, $D_{\max}$ scan, 100-boot `OmniFold`) |
| `experiments/run_inpac_step1_autopsy_and_obs_k2.py` & `experiments/run_partb_null.py` | `20261218`, `88000+137*t`, `40000+t` | `real_cpp_step1_autopsy_and_obs_k2.json`, `real_cpp_step1_null_coverage.json` | Fig. 1(c), Fig. 2(b), Fig. 4(b), Table S9, Table S10 (15D reco autopsy, 11-observable $\rho$/SAR/exclusion flip sweep, 400/400 R1/R3 null coverage) |
| `experiments/run_fix_autopsy_and_null.py` | `770001..790012`, `42` | `real_cpp_witness_truth_genparticle_autopsy.json` | Fig. 1(c), Table S9 (12k truth `GenParticle` 14-feature physical autopsy of Witness B, leak-free AUC `0.5075`) |
| `simulation/hllhc_phase2_puppi/setup_condor_prod.py` & `experiments/run_hllhc_analysis.py` | `810001..960016`, `70000+1000*mu+137*t` | `real_cpp_hllhc_phase2_puppi_benchmark.json` | Fig. 2(b,c), Fig. 4(a,b), Table S11 (256k-call HL-LHC Phase-II `PUPPI` $\mu\in\{0,60,140,200\}$, FLCI crossover, $+2.5\%$ betting-CRN JES, `640/640` null + `640/640` JES coverage) |
| `experiments/run_inpac_v6_profli_closures.py` | `150000+`, `310000+`, `410000+`, `520000+` | `real_cpp_v6_profli_closures.json` | Table S12 (100-trial `SingleMM-KL` vs `PairedMM-KL` convergence, $f_W$ scan on $W$-window & smooth-$W$ observables, R1+JES vs R5 1D parametric profiled-JES baseline) |
| `experiments/run_inpac_v7_prl_polish.py` | `88000+137*t`, `500+t` | `real_cpp_v7_prl_polish.json` | Fig. S1, Table S8 (`Geant4` $10\times$/$100\times$ ledger), Table S11 ($D_{\max}=1,2,4$), Table S13 (simultaneous $B\in[0.20,1.00]$ frontier), Table S14 (tuned/GBDT 6D `OmniFold` controls) |
| `experiments/run_inpac_v8_s7_and_100tr_excl.py` | `88000+137*t`, `100000+137*t` (`t=0..99`) | `real_cpp_v8_s7_and_100tr_excl.json` | Table S7 (prespecified zero-slack $\chi^2$ continuous-moment rows at $B=0.376$ and $B_{2\mathrm{D}}$), Section S3.4 (100-trial unified-seed R4 exclusion & `700/700` R1/R3 null coverage) |
| `simulation/geant4_fullsim/g4_cms_sim_v2.cc`, `gen_minbias_hepmc.cc` & `experiments/run_inpac_v9_geant4_closure.py` | SplitMix64 `CLHEP::MixMaxRng`, 520 atomic shards, `120000+173*t` | `real_cpp_v9_geant4_closure.json` | Fig. 2(a–c), Sec. S5, Fig. S2, Tables S15–S17 (127,600-call standalone `Geant4 11.2.0 (FTFP_BERT)` full-shower + 20k `SoftQCD:inelastic` cell-level premixing $\mu\in\{0,40,140,200\}$, exact $2\times 2$ orthogonal ANOVA, disjoint 2k pilot $\hat{\rho}_{\mathrm{pilot}}\to$ blind 24k certification, `2,720/2,720` no-JES hits) |
| `experiments/r5_audit/*.py`, `scripts/remeasure_v9_guard.py` & `tests/test_r5_audit.py` | `120000+173*t`, `5121907` (10k synthetic) | `results/r5_audit/*` | Sec. S5.3 (`paper/r5_audit.tex`, Geant4 R5 exception-budget transport, constant-bridge fallback `22.8/22.7 GeV`, finite-template joint calibration `13.9/18.0 GeV` at $\alpha=0.04$ and `13.79/17.86 GeV` at $\alpha=0.05$, non-monotone interpolation counterexample) |
| `experiments/run_inpac_v10_selective_pu.py` | 74 atomic HTCondor shards, `220000+1000*mu+173*t` (`t=0..99`) | `real_cpp_v10_selective_resimulation.json` | Fig. 2(c), Sec. S5.4, Fig. S3, Tables S18–S20 (4-strategy orthogonal audit, exact $\mu=0$ negative control, isolated $C_B(\mu)$ timing, 100-trial equal-CPU $c\in\{0,0.032,0.10,0.25,0.50,1.00\}$ showdown, `9,600/9,600` R1–R4 cov./strategy, zero-overlap 2-fold control) |
| `experiments/run_interaction_check.py` | Frozen `[0,600)` bridge, `[600,2000)` pilot, `20261219` (2k bootstrap) | `results/interaction_check/*` | Sec. S5.5 (`paper/interaction_SM.tex`), Fig. S4, Table S21 (Held-out `Pythia 8` 24,497 & `Herwig 7` 8,081 shower–pileup interaction prediction check: `9.62/8.50 -> 2.36/1.49 pp` MAE) |
| `experiments/run_independent_qcd_ref_exclusion.py` | `660000+1000*mu+211*t` (`t=0..99`), `20261219` (10k synthetic) | `results/independent_qcd_ref/*` | Sec. S5.6 (`paper/indep_ref_SM.tex`), Fig. S5, Table S22 (Strictly disjoint 3-stream coupled-betting independent QCD reference exclusion study with independent Binomial train/cert folds across `Pythia 8 Monash`, `A14`, `Herwig 7`; matched-generator null `0/9,600` betting + `0/2,400` FLCI, cross-tune A14 `0/12,000`, `10,000`-rep $+r$/$-r$ adversarial boundary checks `0` and `50/10,000`, zero-overlap 2-fold control `0/72`) |
| `paper/make_prl_figures.py` | Deterministic JSON render | `paper/figures/fig1..4.pdf`, `figS1..S5.pdf` | All 4 double-column PRL vector figures + SM Figs. S1–S5 |

---

## 3. Trial-Protocol Note on `OmniFold` R4 $W_1$ Across Tables
Across the manuscript, 6-iteration `OmniFold` ($32\text{k}\times 1$) on R4 ($15\%$ hadronic $W$) exhibits $W_1 = 1.48\text{ GeV}$ on the 5-trial fixed-target benchmark (`Table S4`, `Fig. 1a`, where all $6{,}000$ $Z+W$ events enter the fixed R4 pool and bootstrap/MC splits vary), $1.44\text{ GeV}$ on the 6-trial $f_W=15\%$ scan (`Table S1`), $1.27\text{ GeV}$ on the 6-trial Pareto sweep (`Table S3`), and $1.25\pm 0.32\text{ GeV}$ on the 8-trial independent-subsampling $2\times 2$ ablation (`Table S2`, where both $10{,}200$ QCD and $1{,}800$ $Z+W$ events are freshly subsampled without replacement each trial). All four values lie within one trial standard deviation ($\pm 0.32\text{ GeV}$) and are $>3\times$ larger than `SingleMM-KL` / `PairedMM-KL` ($0.34$–$0.43\text{ GeV}$).

---

## 4. End-to-End Reproduction Commands

```bash
# 1. On INPAC cluster (CERN LCG_105 environment, with LUOSHEN_DATA_ROOT pointing to .npz data dir):
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-centos7-gcc12-opt/setup.sh
export LUOSHEN_DATA_ROOT=/path/to/luoshen_data

python3 experiments/run_inpac_real_cpp_showdown.py
python3 src/patch_cert_continuous_h.py
python3 experiments/run_inpac_modern_baselines.py
python3 experiments/run_inpac_p0_p1_closure.py
python3 experiments/run_inpac_v3_final_audit.py
python3 experiments/run_inpac_q4_info_limit_audit.py
python3 experiments/run_inpac_final_closures.py
python3 experiments/run_inpac_strict_lb_and_external_baselines.py
python3 experiments/run_inpac_profli_part2_3.py
python3 experiments/run_fw_cert_exact.py
python3 experiments/run_inpac_p0_p1_p2_ult_audit.py
python3 experiments/run_inpac_step1_autopsy_and_obs_k2.py
python3 experiments/run_fix_autopsy_and_null.py
python3 experiments/run_hllhc_analysis.py
python3 experiments/run_inpac_v6_profli_closures.py --mode local
python3 experiments/run_inpac_v7_prl_polish.py
python3 experiments/run_inpac_v8_s7_and_100tr_excl.py

# 2. Run automated syntax, signature, import & JSON-to-LaTeX audit + regenerate all vector figures:
python scripts/verify_paper_consistency.py
python paper/make_prl_figures.py

# 3. Compile official APS revtex4-2 PDFs (TeX Live 2020+):
cd paper
pdflatex -interaction=nonstopmode main_prl.tex
bibtex main_prl
pdflatex -interaction=nonstopmode main_prl.tex
pdflatex -interaction=nonstopmode main_prl.tex

pdflatex -interaction=nonstopmode supplement.tex
bibtex supplement
pdflatex -interaction=nonstopmode supplement.tex
pdflatex -interaction=nonstopmode supplement.tex
```
