# What Should Be Simulated Twice in Collider Unfolding? (*Luoshen*)

Official code, simulation cards, reproducibility ledger, workflow audit documentation, and verification suite accompanying the *Physical Review Letters* submission:

> **What Should Be Simulated Twice in Collider Unfolding?**
> Zhiru Zheng$^{1,2}$, Yulei Zhang$^{3,*}$, and Liang Li$^{1,2,*}$
> $^1$School of Physics and Astronomy, Shanghai Jiao Tong University, Shanghai 200240, China
> $^2$Key Laboratory for Particle Astrophysics and Cosmology (MOE), Shanghai Key Laboratory for Particle Physics and Cosmology, Shanghai 200240, China
> $^3$Department of Physics, University of Washington, Seattle, WA 98195, USA
> $^*$Corresponding authors (`liangliphy@sjtu.edu.cn`)

---

## Overview

Modern machine-learning unfolding methods reconstruct increasingly high-dimensional particle-level distributions, yet three foundational questions remain:

1. **Physical Information Limits**: Even when the microscopic detector response $\mathcal{K}_0(Y\mid X)$ is unchanged, shifts in unmeasured microscopic particle composition $P(X\mid Z)$ alter the coarse-grained effective response $K_P(Y\mid Z) = \int \mathcal{K}_0(Y\mid X)\,P(dX\mid Z)$. In CMS fast simulations and standalone `Geant4 11.2.0 (FTFP_BERT)` full-shower simulations, empirically indistinguishable 6D reconstructed distributions conceal **$4.61\text{ GeV}$** (`Delphes`) and **$4.35\text{ GeV}$** (`Geant4 PF-CHS`; $7.28\text{ GeV}$ on zero-track `CaloJet`) mean particle-level jet-mass shifts associated with neutral-hadron ($K_L^0, n$), soft ($p_T < 2\text{ GeV}$), and outer-annulus ($\Delta R > 0.5$) composition.
2. **Fixed-Budget Repeated Detector Simulation ($N\times 1 \to (N/2)\times 2$)**: Reallocating the *same* detector-simulation budget $N$ into conditionally independent repeated detector draws $(Y_i^{(1)}, Y_i^{(2)})$ on shared HepMC events $X_i$ removes the persistent single-draw detector variance $\mathbb{E}[\operatorname{Var}(g\mid X)]$ from residual-based uncertainty bounds via $\mathbb{E}[R_1 R_2] = \mathbb{E}[r_g(X)^2]$—simultaneously stripping shower ($V_S$), pileup ($V_B$), and nonlinear shower–pileup interaction ($V_{SB} = 6.9\%$–$15.0\%$) components in exact $2\times 2$ orthogonal ANOVA. For a fixed bridge $g$, the exact asymptotic reduction of the uncentered residual bound $W_{\mathrm{res}}$ is governed by the dimensionless noise-to-residual ratio:
   $$\rho := \frac{\mathbb{E}[\operatorname{Var}(g(Y)\mid X)]}{\mathbb{E}[r_g(X)^2]}, \qquad \Delta W_{\mathrm{res}}^{\mathrm{asymp}} = 1 - (1+\rho)^{-1/2}.$$
   Across **75 collider benchmarks** ($>420{,}000$ `Delphes` calls across Run-2 CMS and Phase-II `PUPPI` + **$127{,}600$ standalone `Geant4 11.2.0 (FTFP_BERT)` full-shower calls** across $\langle\mu\rangle \in \{0, 40, 140, 200\}$, $r_s = 0.95$, $0/75$ above Eq. (4); disjoint 2k-pair pilot $\hat{\rho}_{\mathrm{pilot}}$ predicting blind `Geant4` gains at $r_s = 0.83$), finite-sample gains collapse below this asymptote, overtake asymptotic single-draw `FLCI` under HL-LHC pileup (up to $-13.1\%$ on `Geant4 PF-CHS` $m_{\mathrm{SD}}$ and $-9.4\%$ on zero-track `CaloJet`), preserve $2{,}720/2{,}720$ blind no-JES `Geant4` coverage (while the revised R5 $+2.5\%$ JES audit in `paper/r5_audit.tex` separates unstructured $W_2$ constant-bridge saturation at $22.8/22.7\text{ GeV}$ from a $\{0,+2.5\%\}$ finite-template envelope where $k=2$ narrows all 20 splits to $13.9/18.0\text{ GeV}$, $-8.2\%/-5.8\%$ vs.\ $k=1$ at $\alpha=0.04$, and $13.79/17.86\text{ GeV}$ at $\alpha=0.05$), and flip failed single-draw / `FLCI` 95% CL QCD exclusions into high-power exclusions at equal simulation budget.
3. **Cost-Aware Selective Pileup Re-Overlay (`PU-only`: $1\times$ Hard-Scatter `Geant4` + $2\times$ Pileup)**: From the exact $2\times 2$ orthogonal ANOVA, fixing the expensive hard-scatter `Geant4` shower $S_1$ and independently resampling only pileup ($B_1 \perp B_2 \mid X, S_1$) obeys $\mathbb{E}[R_{11}R_{12}] = A + V_S \ge A$, stripping *both* $V_B$ and nonlinear $V_{SB}$ while remaining a valid conservative residual bound for $\chi^2$, `LQM-KL`, and coupled betting. Isolated C++ micro-benchmarks measure $C_B = 45$–$217\text{ ms}$ ($\langle\mu\rangle=40$–$200$) vs. $C_S = 6.81\text{ s}$ hard-scatter transport ($c = C_B/C_S = 0.7\%$–$3.2\%$, saving $48.5\%$–$49.7\%$ per-event CPU; also stress-tested at digitization ratios $c \in \{0.10, 0.25, 0.50, 1.00\}$ via $m_{\mathrm{PU}} = 24\text{k}(1+c)/(1+2c) \in \{22\text{k}, 20\text{k}, 18\text{k}, 16\text{k}\}$). At $\langle\mu\rangle=140$–$200$, `PU-only` removes $84\%$–$94\%$ of detector variance (exact $0.00\%$ negative control at $\langle\mu\rangle=0$), retains $>80\%$ of the Soft Drop mass width reduction at $\langle\mu\rangle=200$ for **half** `Geant4` cost ($84.5\%/81.5\%$ vs. $24\text{k}$ $k=1$; $80\%$–$88\%$ at matched $m=12\text{k}$), flips R4 `PF-CHS` $m_{\mathrm{SD}}$ ($\langle\mu\rangle=140$) 100-trial `Pythia 8` exclusion from $1, 4 \to 87/100$ one-sided ($0, 4 \to 78/100$ two-sided; $9,600/9,600$ R1–R4 cov./strategy across 11 strategies), and achieves exact measured equal-CPU ($m_{\mathrm{PU}}=23{,}281$; $23{,}225$ incl. `Pythia 8`) parity (`PF`/`Calo` $m_{\mathrm{SD}}$) or statistically significant crossover ($W_{\mathrm{PU}} < W_{\mathrm{Full}}$ on `PF` $m_J$ $-0.77\%$, `PF` $W_{\mathrm{2D}}$ $-1.51\%$, `Calo` $h_{\mathrm{2D}}$ $-1.24\%$).

---

## Repository Structure

```text
luoshen-prl/
├── README.md                              # Project overview & quickstart
├── REPRODUCIBILITY.md                     # Deterministic seeds, LCG_105 software stack & CPU ledger
├── WORKFLOW_AUDIT.md                      # Step-by-step workflow & transparent audit/error-correction log
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── paper/
│   ├── main_prl.tex / main_prl.pdf        # Official APS revtex4-2 PRL manuscript (5 pages, ~3,080 APS word-equiv., pure vector)
│   ├── supplement.tex / supplement.pdf    # Supplemental Material (28 pages: proofs, Figs. S1–S5, Tables S1–S23)
│   ├── r5_audit.tex                       # Revised R5 response-uncertainty & finite-template calibration section (Sec. S5.3)
│   ├── interaction_SM.tex                 # Retrospective shower–pileup interaction prediction check (Sec. S5.5)
│   ├── indep_ref_SM.tex                   # Strictly disjoint 3-stream independent QCD reference exclusion study (Sec. S5.6)
│   ├── refs.bib                           # BibTeX bibliography
│   ├── make_prl_figures.py                # Generates all 4 PRL + SM Figs. S1–S5 vector figures from results/
│   └── figures/                           # Pure vector PDF & PNG figures (fig1..fig4, figS1..figS5)
├── simulation/
│   ├── run2_cms/                          # Native C++ Pythia 8 / Herwig 7 configs, Delphes Run-2 CMS cards, shard extractors
│   ├── hllhc_phase2_puppi/                # Native 14 TeV MinBias generator, Phase-II PUPPI card builder & HTCondor pipeline
│   └── geant4_fullsim/                    # Standalone Geant4 11.2.0 (FTFP_BERT) CMS-inspired paired simulator + MinBias premixing
├── src/
│   ├── inpac_certifier_core.py            # Core Luoshen framework (LQM-KL, Local-W2, Coupled Betting, PairedMM-KL, OmniFold)
│   ├── luoshen_checks.py                  # Strict CRN exception calibration, cache/fold integrity & alignment checks
│   └── patch_cert_continuous_h.py         # Continuous-observable certification patch
├── experiments/                           # All standalone scripts reproducing every figure & table (+ r5_audit/)
├── results/                               # Verified JSON summary artifacts produced on INPAC (+ r5_audit/)
├── tests/                                 # 40 automated protocol, R5 & 3-stream independent-reference regression tests
└── scripts/
    ├── verify_paper_consistency.py        # One-command independent audit (syntax, hygiene, AST, JSON-to-paper checks)
    └── audit_evidence.py                  # SHA-256 & algebraic replay audit across all 19 archived JSONs
```

---

## Quick Verification (< 5 Seconds)

To verify code hygiene, syntax integrity, and exact consistency between every verified JSON result in `results/` and the manuscript (`paper/main_prl.tex`, `paper/supplement.tex`), and to regenerate all PRL + SM vector figures locally:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/audit_evidence.py
python scripts/verify_paper_consistency.py
python paper/make_prl_figures.py
```

---

## Figure & Table Traceability Map

| Manuscript Target | Analysis Script (`experiments/`) | Verified Output (`results/`) |
| :--- | :--- | :--- |
| **Fig. 1(a)**, Table S4 | `run_inpac_real_cpp_showdown.py`, `run_inpac_modern_baselines.py` | `real_cpp_k2_delphes_showdown.json`, `real_cpp_modern_baselines.json` |
| **Fig. 1(b)**, Sec. S3.2 | `run_inpac_p0_p1_p2_ult_audit.py`, `run_b5_shards.py` | `real_cpp_p0_p1_p2_ult_audit.json` |
| **Fig. 1(c)**, Table S9 | `run_fix_autopsy_and_null.py`, `run_inpac_step1_autopsy_and_obs_k2.py` | `real_cpp_witness_truth_genparticle_autopsy.json`, `real_cpp_step1_autopsy_and_obs_k2.json` |
| **Fig. 2(a–c)**, Tables S5, S10, S11 | `run_inpac_p0_p1_closure.py`, `run_inpac_v3_final_audit.py`, `run_inpac_step1_autopsy_and_obs_k2.py`, `run_hllhc_analysis.py` | `real_cpp_p0_p1_closure.json`, `real_cpp_v3_final_audit.json`, `real_cpp_step1_autopsy_and_obs_k2.json`, `real_cpp_hllhc_phase2_puppi_benchmark.json` |
| **Fig. 3(a–c)**, Sec. S3.1–S3.3 | `run_inpac_q4_info_limit_audit.py`, `run_inpac_final_closures.py`, `run_inpac_strict_lb_and_external_baselines.py` | `real_cpp_q4_info_limit_audit.json`, `real_cpp_final_closures.json`, `real_cpp_strict_lb_and_external_baselines.json` |
| **Fig. 4(a–b)**, Tables S6, S7, S10, S11 | `run_inpac_strict_lb_and_external_baselines.py`, `run_inpac_step1_autopsy_and_obs_k2.py`, `run_partb_null.py`, `run_hllhc_analysis.py` | `real_cpp_strict_lb_and_external_baselines.json`, `real_cpp_step1_null_coverage.json`, `real_cpp_hllhc_phase2_puppi_benchmark.json` |
| Tables S1–S3, **Table S12** ($100$-trial MM-KL, $f_W$ scan, R5 Profiled-JES) | `run_inpac_profli_closure.py`, `run_inpac_profli_part2_3.py`, `run_inpac_v6_profli_closures.py` | `real_cpp_profli_part2_3.json`, `real_cpp_v6_profli_closures.json` |
| **Fig. S1**, **Tables S11 ($D_{\max}$), S13–S14** (Simultaneous $B$-frontier, tuned 6D `OmniFold`, Phase-II CRN $D_{\max}$) | `run_inpac_v7_prl_polish.py`, `run_hllhc_analysis.py` | `real_cpp_v7_prl_polish.json`, `real_cpp_hllhc_phase2_puppi_benchmark.json` |
| **Table S7** (zero-slack moment rows), **Sec. S3.4** (100-trial unified R4 exclusion) | `run_inpac_v8_s7_and_100tr_excl.py` | `real_cpp_v8_s7_and_100tr_excl.json` |
| **Fig. 2(a–c)**, **Sec. S5**, **Fig. S2**, **Tables S15–S17** (127,600-call standalone `Geant4 11.2.0 (FTFP_BERT)` full-shower & $2\times 2$ ANOVA validation) | `run_inpac_v9_geant4_closure.py` | `real_cpp_v9_geant4_closure.json` |
| **Sec. S5.3 (`r5_audit.tex`)** (Geant4 R5 exception-budget transport, constant-bridge guard, finite-template joint calibration & synthetic non-monotone counterexample) | `experiments/r5_audit/*.py`, `scripts/remeasure_v9_guard.py` | `results/r5_audit/*` |
| **Fig. 2(c)**, **Sec. S5.4**, **Fig. S3**, **Tables S18–S20** (Selective pileup re-overlay, isolated $C_B(\mu)$ timing, 100-trial equal-CPU showdown, $\mu=0$ negative control & prior-art distinction) | `run_inpac_v10_selective_pu.py` | `real_cpp_v10_selective_resimulation.json` |
| **Sec. S5.5 (`interaction_SM.tex`)**, **Fig. S4**, **Table S21** (Held-out `Pythia 8` / `Herwig 7` shower–pileup interaction prediction check) | `run_interaction_check.py` | `results/interaction_check/*` |
| **Sec. S5.6 (`indep_ref_SM.tex`)**, **Fig. S5**, **Table S22** (Strictly disjoint 3-stream independent QCD reference exclusion study, null controls & 2-fold check) | `run_independent_qcd_ref_exclusion.py` | `results/independent_qcd_ref/*` |

---

## Re-running Full C++ Simulations

Full event generation, Delphes fast simulation, and standalone `Geant4 11.2.0` full-shower scripts reside under `simulation/` and require CERN `LCG_105` (`Pythia 8.310`, `Herwig 7.2.3`, `FastJet 3.4.1`, `Delphes 3.5.1`, `Geant4 11.2.0`). See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for exact compilation commands, random seeds, HTCondor submission templates, and CPU-hour budgets, and [WORKFLOW_AUDIT.md](WORKFLOW_AUDIT.md) for the complete end-to-end engineering and scientific audit log.
