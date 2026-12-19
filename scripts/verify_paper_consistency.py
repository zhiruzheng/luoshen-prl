# -*- coding: utf-8 -*-
"""Independent one-command audit & consistency verifier for the Luoshen PRL repository.

Checks:
  1. Syntax integrity (`py_compile`) & security/portability scan across all files.
  2. AST call-signature, class-attribute, dict-key & import-side-effect audit across all Python files,
     plus dynamic import verification of every `.py` module in `src/`, `experiments/`, `simulation/`, `paper/`, `scripts/`.
  3. JSON schema & numerical integrity across all 15 verified INPAC result artifacts in `results/`.
  4. Cross-checks headline numbers & certifier labels in `paper/main_prl.tex` & `paper/supplement.tex`
     directly against `results/*.json`, verifying exact PRL abstract length (<= 600 chars).
  5. Verifies all 5 PRL + SM vector figure files exist under `paper/figures/`.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import py_compile
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
PAPER = REPO / "paper"

# Generic regex hygiene detectors (zero literal credentials or personal identifiers;
# applies uniformly to every tracked text file including this script itself).
FORBIDDEN_REGEXES = [
    (re.compile(r"(?i)\b(?:password|passwd|inpac_pw|secret_key|api_key|access_token)\s*[:=]\s*['\"][^'\"]{4,}['\"]"), "hardcoded credential assignment"),
    (re.compile(r"-{5}BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-{5}"), "private key material"),
    (re.compile(r"[A-Za-z]:\\Users\\[^\s\"']+"), "hardcoded Windows user path"),
    (re.compile(r"/lustre/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"), "hardcoded cluster /lustre path"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+/(?:g4_prl_run|prl_v\d+)"), "hardcoded personal /home path"),
    (re.compile(r"(?i)\bsshpass\s+-p\s+\S+"), "inline sshpass password"),
    (re.compile(r"(?i)\b[a-z0-9_-]+\.inpac\.[a-z0-9.-]+"), "internal cluster hostname"),
]

VALID_BR_KEYS = {"w", "lam", "mode", "g_range", "L_g", "beta_g", "val_obj", "rms_grad_tr"}


def check_syntax_and_hygiene() -> list[str]:
    errs = []
    py_count = 0
    for p in sorted(REPO.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(REPO))
        if rel.startswith(".git") or "__pycache__" in p.parts:
            continue
        if p.suffix == ".py":
            try:
                py_compile.compile(str(p), doraise=True)
                py_count += 1
            except Exception as exc:
                errs.append(f"[SYNTAX] {rel}: {exc}")
        if p.suffix in (".py", ".tex", ".bib", ".md", ".sh", ".cc", ".tcl", ".in", ".txt", ".json"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for rx, label in FORBIDDEN_REGEXES:
                if rx.search(txt):
                    errs.append(f"[HYGIENE] Forbidden pattern ({label}) found in {rel}")
    print(f"[1/5] Python syntax & security hygiene: {py_count} .py files compiled; {len(errs)} issues.")
    return errs


def check_ast_signatures_and_imports() -> list[str]:
    errs = []
    for p in (REPO / "src", REPO / "experiments", REPO / "experiments" / "r5_audit"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import inpac_certifier_core as core

    core_funcs = {
        name: inspect.signature(obj)
        for name, obj in inspect.getmembers(core)
        if inspect.isfunction(obj)
    }
    spline_methods = {
        name: inspect.signature(obj)
        for name, obj in inspect.getmembers(core.C2FlatAdditiveSpline)
        if inspect.isfunction(obj) or inspect.ismethod(obj)
    }

    py_files = sorted(
        p for p in REPO.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    for py in py_files:
        rel = py.relative_to(REPO)
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(rel))

        # Check top-level I/O side effects
        for node in tree.body:
            if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fn_s = ast.unparse(sub.func)
                    if any(k in fn_s for k in ("np.load", "read_text", "write_text", "ProcessPoolExecutor", "json.loads")):
                        errs.append(f"[TOP-LEVEL IO] {rel}:{sub.lineno} calls `{fn_s}` at import time")

        # Check core function signatures, spline methods, and bridge keys
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Call):
                fn_name, sig, is_inst = None, None, False
                if isinstance(sub.func, ast.Name) and sub.func.id in core_funcs:
                    fn_name, sig = sub.func.id, core_funcs[sub.func.id]
                elif isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    val_s = ast.unparse(sub.func.value)
                    if val_s in ("core", "inpac_certifier_core") and attr in core_funcs:
                        fn_name, sig = attr, core_funcs[attr]
                    elif val_s.endswith("C2FlatAdditiveSpline"):
                        if attr not in spline_methods:
                            errs.append(f"[BAD SPLINE ATTR] {rel}:{sub.lineno} C2FlatAdditiveSpline.{attr}")
                            continue
                        fn_name, sig = f"C2FlatAdditiveSpline.{attr}", spline_methods[attr]
                    elif val_s in ("fam", "fam1", "fam2", "sp_fam"):
                        if attr not in spline_methods:
                            errs.append(f"[BAD SPLINE ATTR] {rel}:{sub.lineno} {val_s}.{attr}")
                            continue
                        fn_name, sig, is_inst = f"{val_s}.{attr}", spline_methods[attr], True
                if fn_name is not None and sig is not None:
                    has_star = any(isinstance(a, ast.Starred) for a in sub.args) or any(kw.arg is None for kw in sub.keywords)
                    if not has_star:
                        pos = (["SELF"] if is_inst else []) + [None] * len(sub.args)
                        kws = {kw.arg: None for kw in sub.keywords if kw.arg is not None}
                        try:
                            sig.bind(*pos, **kws)
                            if fn_name.endswith("C2FlatAdditiveSpline.create") and len(sub.args) >= 2:
                                if "sd" in ast.unparse(sub.args[1]).lower():
                                    errs.append(f"[POSITIONAL SD_Y] {rel}:{sub.lineno} passes sd_y positionally to create()")
                        except TypeError as exc:
                            errs.append(f"[SIGNATURE] {rel}:{sub.lineno} `{fn_name}`: {exc}")
            elif isinstance(sub, ast.Subscript):
                val_s = ast.unparse(sub.value)
                if val_s in ("br", "br1", "br2") and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                    if sub.slice.value not in VALID_BR_KEYS:
                        errs.append(f"[BAD BRIDGE KEY] {rel}:{sub.lineno} `{val_s}[{sub.slice.value!r}]`")

        # Dynamic side-effect-free import check
        if py.name != "verify_paper_consistency.py":
            try:
                mod_name = "_audit_" + "_".join(rel.with_suffix("").parts)
                spec = importlib.util.spec_from_file_location(mod_name, str(py))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            except Exception as exc:
                errs.append(f"[IMPORT FAIL] {rel}: {exc}")

    for pc in list(REPO.rglob("__pycache__")):
        shutil.rmtree(pc, ignore_errors=True)
    print(f"[2/5] AST call-signature & dynamic import audit: {len(py_files)} modules verified; {len(errs)} issues.")
    return errs


def check_results_and_paper() -> list[str]:
    errs = []
    required_jsons = [
        "real_cpp_k2_delphes_showdown.json",
        "real_cpp_modern_baselines.json",
        "real_cpp_p0_p1_closure.json",
        "real_cpp_v3_final_audit.json",
        "real_cpp_q4_info_limit_audit.json",
        "real_cpp_final_closures.json",
        "real_cpp_strict_lb_and_external_baselines.json",
        "real_cpp_profli_part2_3.json",
        "real_cpp_p0_p1_p2_ult_audit.json",
        "real_cpp_step1_autopsy_and_obs_k2.json",
        "real_cpp_step1_null_coverage.json",
        "real_cpp_witness_truth_genparticle_autopsy.json",
        "real_cpp_hllhc_phase2_puppi_benchmark.json",
        "real_cpp_v6_profli_closures.json",
        "real_cpp_v7_prl_polish.json",
        "real_cpp_v8_s7_and_100tr_excl.json",
        "real_cpp_v9_geant4_closure.json",
        "real_cpp_v10_selective_resimulation.json",
    ]
    loaded = {}
    for fn in required_jsons:
        p = RES / fn
        if not p.exists():
            errs.append(f"[MISSING JSON] {fn}")
        else:
            loaded[fn] = json.loads(p.read_text(encoding="utf-8"))
    print(f"[3/5] Verified result JSONs loaded: {len(loaded)}/{len(required_jsons)}.")
    if errs:
        return errs

    main_tex = (PAPER / "main_prl.tex").read_text(encoding="utf-8")
    supp_tex = (PAPER / "supplement.tex").read_text(encoding="utf-8")
    r5_tex = (PAPER / "r5_audit.tex").read_text(encoding="utf-8")

    # Abstract length <= 600 chars
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    if not m_abs:
        errs.append("[ABSTRACT] Missing abstract environment in main_prl.tex")
    else:
        raw = m_abs.group(1).strip()
        plain = re.sub(r"\\textsc\{([^}]*)\}", r"\1", raw)
        plain = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", plain)
        plain = re.sub(r"\\text\{([^}]*)\}", r"\1", plain)
        plain = plain.replace("---", "—").replace("~", " ").replace("$", "").replace("\\,", " ").replace("\\rho", "ρ")
        plain = re.sub(r"\s+", " ", plain).strip()
        print(f"      PRL Abstract rendered length: {len(plain)} chars (limit <= 600)")
        if len(plain) > 600:
            errs.append(f"[ABSTRACT] Length {len(plain)} exceeds PRL 600-char limit!")

    # Cross-check exact headline JSON numbers against main_prl.tex & supplement.tex
    ult = loaded["real_cpp_p0_p1_p2_ult_audit.json"]
    wb_gap = ult["block1_witness_audit"]["by_radius"]["B_0.465"]["point_calibrated_SplitB"]["gap_selfnorm_w1_GeV"]
    of_rec = ult["block5_omnifold_100boot"]["wb_100boot_pt_cal"]["recovered_gap_GeV"]
    aut = loaded["real_cpp_witness_truth_genparticle_autopsy.json"]
    aut_auc = aut["witnesses"]["B_0.465"]["auc_6D_indep_Y2"]
    hl = loaded["real_cpp_hllhc_phase2_puppi_benchmark.json"]
    r4_rho_140 = hl["by_mu"]["140"]["R4_obs"]["mean_mSD"]["rho_mean"]
    r1_rho_140 = hl["by_mu"]["140"]["R1_null"]["mean_mSD"]["rho_mean"]
    r4_gain_140 = hl["by_mu"]["140"]["R4_obs"]["mean_mSD"]["gain_k2_vs_k1_pct"]
    r1_fl_140 = hl["by_mu"]["140"]["R1_null"]["mean_mSD"]["gain_k2_vs_fl_split_pct"]
    st1 = loaded["real_cpp_step1_autopsy_and_obs_k2.json"]
    ex_m_both = st1["part1b_obs_k1_vs_k2_vs_flci"]["mean_mass_B0.376"]["excl_Py8_Both_k2"][1]
    v6 = loaded["real_cpp_v6_profli_closures.json"]
    r5_prof_bias = v6["block3_profiled_jes_r5"]["R5_HW7_JES25"]["profiled_mm_kl_20tr"]["mean_mass"]["bias"]
    r5_prof_cov = v6["block3_profiled_jes_r5"]["R5_HW7_JES25"]["profiled_mm_kl_20tr"]["cov_20tr"]
    r1_prof_cov = v6["block3_profiled_jes_r5"]["R1_Py8_JES25"]["profiled_mm_kl_20tr"]["cov_20tr"]
    v7 = loaded["real_cpp_v7_prl_polish.json"]
    jes_bet_140_msd = v7["block_b_phase2_Dmax"]["by_mu"]["140"]["R5_JES_betting_by_Dmax"]["Dmax_1.00"]["mean_mSD"]["gain_k2_vs_k1_pct"]
    of_w1_128 = v7["block_c_tuned_omnifold"]["r4_variants"]["OF_mlp128_ES_it4"]["W1_mean"]
    of_w1_gbdt = v7["block_c_tuned_omnifold"]["r4_variants"]["OF_gbdt_it4"]["W1_mean"]
    m_b376_s3 = v7["block_a_B_frontier"]["by_obs"]["mean_mass"]["R4_by_B"]["0.376"]["excl_both_k2_sim3"]
    v8 = loaded["real_cpp_v8_s7_and_100tr_excl.json"]
    s7_m_2d = v8["s7_prespecified_zeroslack_moments_20tr"]["mean_mass"]["width_B2D"]
    u100_m_both = v8["unified_100trial_R4_exclusion_B0376"]["mean_mass"]["excl_both_k2_of_100"]
    g4 = loaded["real_cpp_v9_geant4_closure.json"]
    g4_cpu_ratio = g4["part0_p0_audits"]["cpu_ledger"]["ratio_g4_over_py8"]
    g4_wb_pf = g4["part1_mismatch_witness"]["witness_b_geant4"]["pf"]["B_0.465"]["delta_true_gev"]
    g4_wb_calo = g4["part1_mismatch_witness"]["witness_b_geant4"]["calo"]["B_0.465"]["delta_true_gev"]
    g4_vsb_pf140 = g4["part2_anova_and_pilot"]["full_anova_py8"]["pf_mu140_mean_mSD"]["VSB_pct"]
    g4_vsb_ca140 = g4["part2_anova_and_pilot"]["full_anova_py8"]["calo_mu140_mean_mass"]["VSB_pct"]
    g4_pf200_k1 = abs(g4["part3_4_blind_certification"]["pf_mu200"]["scenarios"]["r1"]["mean_mSD"]["gain_vs_k1_pct"])
    g4_pf200_fl = abs(g4["part3_4_blind_certification"]["pf_mu200"]["scenarios"]["r1"]["mean_mSD"]["gain_vs_flci_pct"])
    v10 = loaded["real_cpp_v10_selective_resimulation.json"]
    v10_b3 = v10["block3_phase3_4_100tr_budget"]
    v10_pf140_ex_pu12 = v10_b3["pf_mu140"]["by_obs"]["mean_mSD"]["r4_excl"]["pu_12k"]["excl_1s"]
    v10_pf140_ex_pu12_2s = v10_b3["pf_mu140"]["by_obs"]["mean_mSD"]["r4_excl"]["pu_12k"]["excl_2s"]
    v10_pf200_mj_eq = v10_b3["pf_mu200"]["by_obs"]["mean_mass"]["r1"]["pu_eqcpu"]["paired_vs_full"]["mean_rel_pct"]
    v10_pf200_w2d_eq = v10_b3["pf_mu200"]["by_obs"]["W_2D_smooth"]["r1"]["pu_eqcpu"]["paired_vs_full"]["mean_rel_pct"]
    v10_ca200_h2d_eq = v10_b3["calo_mu200"]["by_obs"]["W_2D_mSD_smooth"]["r1"]["pu_eqcpu"]["paired_vs_full"]["mean_rel_pct"]
    v10_ca200_msd_eq = v10_b3["calo_mu200"]["by_obs"]["mean_mSD"]["r1"]["pu_eqcpu"]["paired_vs_full"]["mean_rel_pct"]
    v10_pf200_pu12_eta = v10_b3["pf_mu200"]["by_obs"]["mean_mSD"]["r1"]["pu_12k"]["eta_cert_vs_k1_pct"]

    checks = [
        (f"{wb_gap:.2f}", main_tex, "Witness B self-norm gap (4.61 GeV)"),
        (f"+{of_rec:.2f}", main_tex, "100-boot OmniFold recovery (+0.41 GeV)"),
        (f"{aut_auc:.3f}", main_tex, "Truth autopsy leak-free AUC (0.508)"),
        ("0.063\\sigma", main_tex, "Exact 0.063 sigma 15D reco shift bound in main_prl.tex"),
        ("640/640$ JES coverage", main_tex, "Unified 640/640 Phase-II JES coverage in main_prl.tex"),
        (f"{u100_m_both}/100", main_tex, "100-trial unified-seed m_J Both excl (87/100) in main_prl.tex"),
        (f"{r4_rho_140:.2f}", main_tex, "Phase-II mu=140 R4 mSD rho (0.63)"),
        (f"{r1_rho_140:.2f}", main_tex, "Phase-II mu=140 R1 mSD rho (0.65)"),
        (f"{r4_gain_140:.1f}", main_tex, "Phase-II mu=140 R4 mSD vs k=1 (12.8%)"),
        (f"{r1_fl_140:.1f}", main_tex, "Phase-II mu=140 R1 mSD vs FLCI (6.2%)"),
        (f"-{jes_bet_140_msd:.1f}\\%", main_tex, "Repaired Phase-II mu=140 betting-CRN mSD (-5.9%)"),
        (f"{ex_m_both}/20", main_tex, "Run-2 m_J simultaneous Py8+HW7 excl (19/20)"),
        ("nonnegative-$\\chi^2$ LQM", main_tex, "Exact chi2_nonneg label for Table S7 in main_prl.tex"),
        ("chi2\\_nonneg", supp_tex, "Exact chi2_nonneg label for Table S7 in supplement.tex"),
        (f"\\textbf{{{s7_m_2d:.2f}}}", supp_tex, "Prespecified zero-slack Table S7 E[m] B_2D width (4.48 GeV)"),
        (f"\\mathbf{{{u100_m_both}/100}}", supp_tex, "100-trial unified-seed m_J Both excl (87/100) in supplement.tex"),
        ("Yulei Zhang", main_tex, "Co-corresponding author Yulei Zhang in main_prl.tex"),
        ("Yulei Zhang", supp_tex, "Co-corresponding author Yulei Zhang in supplement.tex"),
        (f"+{r5_prof_bias:.2f}", supp_tex, "R5 Profiled-JES MM-KL bias (+1.09 GeV) in Table S12"),
        (f"{r5_prof_cov}/20", supp_tex, "R5 Profiled-JES MM-KL coverage (0/20) in Table S12"),
        (f"{r1_prof_cov}/20", supp_tex, "R1+JES Profiled-JES MM-KL coverage (20/20) in Table S12"),
        (f"{of_w1_128:.3f}", supp_tex, "Tuned [128,128] OmniFold R4 W1 (1.266) in Table S14"),
        (f"{of_w1_gbdt:.3f}", supp_tex, "Boosted-tree GBDT OmniFold R4 W1 (1.718) in Table S14"),
        (f"\\textbf{{{m_b376_s3}}}", supp_tex, "Simultaneous B=0.376 frontier m_J Both excl (17/20) in Table S13"),
        ("127{,}600", main_tex, "Geant4 total calls (127,600) in main_prl.tex"),
        (f"{g4_cpu_ratio:.1f}\\times", main_tex, "Measured Geant4/Pythia8 CPU ratio (185.2x) in main_prl.tex"),
        (f"{g4_wb_pf:.2f}\\text{{ GeV}}", main_tex, "Geant4 PF-CHS Witness B gap (4.35 GeV) in main_prl.tex"),
        (f"{g4_wb_calo:.2f}\\text{{ GeV}}", main_tex, "Geant4 CaloJet Witness B gap (7.28 GeV) in main_prl.tex"),
        (f"{g4_vsb_pf140:.1f}\\%", main_tex, "Geant4 PF-CHS mu=140 V_SB (15.0%) in main_prl.tex"),
        (f"{g4_vsb_ca140:.1f}\\%", main_tex, "Geant4 CaloJet mu=140 V_SB (12.2%) in main_prl.tex"),
        (f"-{g4_pf200_k1:.1f}\\%", main_tex, "Geant4 PF-CHS mu=200 m_SD vs k=1 (-18.1%) in main_prl.tex"),
        (f"-{g4_pf200_fl:.1f}\\%", main_tex, "Geant4 PF-CHS mu=200 m_SD vs FLCI (-13.1%) in main_prl.tex"),
        ("2{,}720/2{,}720", main_tex, "Geant4 no-JES blind coverage (2,720/2,720) in main_prl.tex"),
        ("22.8/22.7", main_tex, "Geant4 R5 PU200 W2 constant-bridge width (22.8/22.7 GeV) in main_prl.tex"),
        ("13.9/18.0", main_tex, "Geant4 R5 PU200 template-envelope width (13.9/18.0 GeV) in main_prl.tex"),
        ("8.2/5.8\\%", main_tex, "Geant4 R5 PU200 paired vs single gain (8.2/5.8%) in main_prl.tex"),
        ("\\input{r5_audit.tex}", supp_tex, "R5 audit section included in supplement.tex"),
        ("13.79", r5_tex, "Unified 95% CL PF R5 template width (13.79 GeV) in r5_audit.tex"),
        ("17.86", r5_tex, "Unified 95% CL Calo R5 template width (17.86 GeV) in r5_audit.tex"),
        ("118/118 volumes", supp_tex, "Geant4 zero-overlap geometry verification in supplement.tex"),
        (f"{g4_cpu_ratio:.1f}\\times", supp_tex, "Geant4 CPU ratio (185.2x) in Table S15"),
        (f"{g4_wb_pf:.2f}\\text{{ GeV}}", supp_tex, "Geant4 PF-CHS Witness B (4.35 GeV) in Table S15"),
        (f"{v10_pf140_ex_pu12}/100", main_tex, "V10 PU12k 1-sided R4 exclusion (87/100) in main_prl.tex"),
        (f"{v10_pf140_ex_pu12_2s}/100", main_tex, "V10 PU12k 2-sided R4 exclusion (78/100) in main_prl.tex"),
        (f"{v10_pf200_mj_eq:.2f}\\%", main_tex, "V10 PF mu=200 m_J exact equal-CPU crossover (-0.77%) in main_prl.tex"),
        (f"{v10_pf200_w2d_eq:.2f}\\%", main_tex, "V10 PF mu=200 W_2D exact equal-CPU crossover (-1.51%) in main_prl.tex"),
        (f"{v10_ca200_h2d_eq:.2f}\\%", main_tex, "V10 Calo mu=200 h_2D exact equal-CPU crossover (-1.24%) in main_prl.tex"),
        (f"{v10_ca200_msd_eq:.2f}\\%", main_tex, "V10 Calo mu=200 m_SD exact equal-CPU parity (-0.36%) in main_prl.tex"),
        (f"{v10_pf200_pu12_eta:.1f}\\%", main_tex, "V10 PF mu=200 PU12k retention (84.5%) in Fig. 2 caption"),
        ("23{,}281", main_tex, "Exact measured equal-CPU unique-event count (23,281) in main_prl.tex"),
        ("9{,}600/9{,}600", main_tex, "V10 per-strategy 9,600/9,600 R1-R4 coverage in main_prl.tex"),
        ("prop:selective_pu", supp_tex, "Proposition S5.1 selective PU proof in supplement.tex"),
        ("tab:prior_art", supp_tex, "Prior-Art Distinction Table S20 in supplement.tex"),
    ]
    for tok, txt, desc in checks:
        if tok not in txt:
            errs.append(f"[MISMATCH] Expected '{tok}' ({desc}) not found in TeX!")

    # Guard against regression of resolved bugs
    bib_tex = (PAPER / "refs.bib").read_text(encoding="utf-8")
    fig_py = (PAPER / "make_prl_figures.py").read_text(encoding="utf-8")
    for bad_tok, txt, desc in [
        ("0.502/0.504", supp_tex, "Stale 0.504 AUC in SM"),
        ("[Eq.~(5)]", supp_tex, "Dangling Eq. (5) ref in SM Table S7"),
        ("B_{\\mathrm{KL}}=\\frac{1}{2}B^2", supp_tex, "Invalid B_KL = 1/2 B^2 label for Table S7"),
        ("320/320$ JES", main_tex, "Stale pre-V7 320/320 JES count in main_prl.tex"),
        ("Why Simulate the Same Input Twice", bib_tex, "Exact blind ICML title leak in refs.bib"),
        ("Py8+HW7!", fig_py, "Informal exclamation mark in Fig. 4b label"),
        ("Optimal Simulator Replication", bib_tex, "Old Ref. [17] title in refs.bib"),
        ("ensuring $P_{\\mathrm{R4}}\\in\\mathcal{P}_{0.465}$", supp_tex, "Resolved Corollary S2.3 contradiction on B=0.465"),
        ("PU 16k ($c=0.50$)", supp_tex, "Resolved equal-CPU formula c=0.50 -> 18k bug"),
        ("4,000/4,000", fig_py, "Stale R1-R5 4,000/4,000 box in Fig. S2c"),
    ]:
        if bad_tok in txt:
            errs.append(f"[REGRESSION] Resolved token '{bad_tok}' ({desc}) reappeared!")
    print(f"[4/5] JSON-to-LaTeX headline cross-checks: {len(checks)} checked; {len(errs)} mismatches.")

    # Figures present
    figs = [
        "fig1_discovery_counterexample.pdf",
        "fig2_k2_principle_decomp.pdf",
        "fig3_information_limits.pdf",
        "fig4_fair_baselines_and_exclusion.pdf",
        "figS1_B_sensitivity_frontier.pdf",
        "figS2_geant4_anova_and_scaling.pdf",
        "figS3_selective_pu_reoverlay.pdf",
    ]
    for f in figs:
        if not (PAPER / "figures" / f).exists():
            errs.append(f"[MISSING FIG] paper/figures/{f}")
    # Check exact 5-page PRL PDF if pypdf/fitz available
    try:
        import pypdf
        n_prl = len(pypdf.PdfReader(str(PAPER / "main_prl.pdf")).pages)
        n_sm = len(pypdf.PdfReader(str(PAPER / "supplement.pdf")).pages)
        print(f"      Compiled PDFs: main_prl.pdf = {n_prl} pages (limit = 5), supplement.pdf = {n_sm} pages")
        if n_prl != 5:
            errs.append(f"[PAGE LIMIT] main_prl.pdf has {n_prl} pages (must be exact 5)!")
    except Exception:
        pass
    print(f"[5/5] PRL + SM vector figures present: {sum((PAPER / 'figures' / f).exists() for f in figs)}/{len(figs)}.")
    return errs


def main():
    all_errs = []
    all_errs.extend(check_syntax_and_hygiene())
    all_errs.extend(check_ast_signatures_and_imports())
    all_errs.extend(check_results_and_paper())
    if all_errs:
        print("\nAUDIT FAILED:")
        for e in all_errs:
            print("  -", e)
        sys.exit(1)
    print("\nALL REPOSITORY CONSISTENCY & HYGIENE CHECKS PASSED (0 ERRORS)!")


if __name__ == "__main__":
    main()
