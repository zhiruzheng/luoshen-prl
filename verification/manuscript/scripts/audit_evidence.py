"""Replay arithmetic from frozen V9/V10 summaries only. No independence assumption."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

# The public branch keeps the archived inputs at repository level.
ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OBS = ["mean_mSD", "mean_mass", "W_2D_smooth", "W_2D_mSD_smooth"]
METHODS = ["k1_24k", "flci_24k", "full_12k", "pu_12k", "pu_16k", "pu_18k",
           "pu_20k", "pu_22k", "pu_eqtot", "pu_eqcpu", "pu_24k"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def finite(x):
    require(math.isfinite(float(x)), "nonfinite JSON number")
    return float(x)


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys,
                      parse_constant=finite, parse_float=finite)


def close(x, y, label):
    require(math.isclose(x, y, abs_tol=1e-7, rel_tol=1e-8), f"{label} {x} vs {y}")


def stats(rows, x, y):
    return float(spearmanr([r[x] for r in rows], [r[y] for r in rows]).statistic)


def within(rows, x, y, group):
    # Partial rank correlation after absorbing group indicators.
    def residual(k):
        z = rankdata([r[k] for r in rows])
        groups = [tuple(r[k] for k in group) for r in rows]
        for g in set(groups):
            m = np.array([v == g for v in groups])
            z[m] -= z[m].mean()
        return z
    return float(np.corrcoef(residual(x), residual(y))[0, 1])


def decisions(rows, y):
    advantage = np.array([r[y] for r in rows])
    rule = np.array([r["pilot_diff"] for r in rows])
    post = np.array([r["post_diff"] for r in rows])
    ret = {"n": len(rows), "rank": stats(rows, "pilot_diff", y)}
    for name, s in (("pilot", rule), ("always_pu", np.ones(len(rows))),
                    ("overlapping_anova", post), ("always_shower", -np.ones(len(rows)))):
        wrong = s * advantage < 0
        losses = np.where(wrong, np.abs(advantage), 0)
        ret[name] = {"wins": int((s * advantage > 0).sum()),
                     "mean_regret_pp": float(losses.mean()), "max_regret_pp": float(losses.max()),
                     "ties": int((s * advantage == 0).sum())}
    ret["misses"] = [r["cell"] for r in rows if r[y]*r["pilot_diff"] < 0]
    return ret


def audit():
    manifest = read_json(ROOT / "scripts" / "archive_sha256.json")
    files = sorted(RESULTS.glob("*.json"))
    require(len(files) == len(manifest) == 19, "expected all 19 archived JSON files")
    for f in files:
        require(hashlib.sha256(f.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == manifest[f.name], f"drift {f}")
        read_json(f)
    v9 = read_json(RESULTS / "real_cpp_v9_geant4_closure.json")
    v10 = read_json(RESULTS / "real_cpp_v10_selective_resimulation.json")
    p = v9["part2_anova_and_pilot"]["pilot_rho_py8"]
    b = v9["part3_4_blind_certification"]
    a = v10["block1_phase1_fourway"]["benchmarks"]
    d = v10["block2_phase2_matched12k_and_pu0"]
    t = v10["block3_phase3_4_100tr_budget"]
    rows, selection, tests = [], [], []
    count9 = count10 = 0
    for det in ("pf", "calo"):
        for mu in (0, 40, 140, 200):
            tag = f"{det}_mu{mu}"
            require(b[tag]["n_trials"] == 20, tag)
            for obs in OBS + ["W_1D_step"]:
                key = tag+"_"+obs
                z, v = p[key], a[key]
                require(z["n_eval"] == 1400, key)
                noise = z["VS"] + z["VB"] + z["VSB"]
                close(noise, z["Vtot"], key)
                close(z["A"] + noise, z["M"], key)
                close(noise / z["A"], z["rho"], key)
                close(100*(1-math.sqrt(z["A"]/z["M"])), z["dw_asymp_pct"], key)
                close(v["A_pct"]+v["VS_pct"], v["M_pu_pct"], key)
                close(v["A_pct"]+v["VB_pct"], v["M_shower_pct"], key)
                close(sum(v[x+"_pct"] for x in ("A","VS","VB","VSB")), 100, key)
                r = dict(det=det, mu=mu, obs=obs, cell=key, rho=z["rho"],
                         pilot_diff=z["VB_pct"]-z["VS_pct"], post_diff=v["VB_pct"]-v["VS_pct"])
                for scenario, values in b[tag]["scenarios"].items():
                    if obs not in values:
                        continue
                    u = values[obs]
                    for ref in ("k1", "flci"):
                        close(100*(u["w_k2"]/u["w_"+ref]-1), u["gain_vs_"+ref+"_pct"], key)
                    r[scenario] = -u["gain_vs_k1_pct"]
                    count9 += 1
                rows.append(r)
                if obs not in OBS:
                    continue
                rec = dict(r)
                for mode in ("fixed_bridge", "indep_bridge"):
                    group = d[tag]["by_obs"][obs][mode]
                    base = group["single_12k"]["w_mean"]
                    for name in ("pu_12k", "shower_12k", "full_12k"):
                        u = group[name]
                        close(100*(u["w_mean"]/base-1), u["vs_single12k_pct"], key)
                        rec[mode+"_"+name] = -u["vs_single12k_pct"]
                    rec[mode] = rec[mode+"_pu_12k"] - rec[mode+"_shower_12k"]
                selection.append(rec)
                if mu == 0:
                    continue
                require(t[tag]["n_trials"] == 100, key)
                for reg in ("r1", "r3", "r4_est", "r4_excl"):
                    group = t[tag]["by_obs"][obs][reg]
                    require(set(group) == set(METHODS), key)
                    base, full = (group[m]["w_mean"] for m in ("k1_24k","full_12k"))
                    for m, item in group.items():
                        w = item["w_mean"]
                        require(w > 0 and item["paired_vs_full"]["n"] == 100, key)
                        for f in ("cov", "excl_1s", "excl_2s"):
                            require(type(item[f]) is int and 0 <= item[f] <= 100, key)
                        close(100*(w/base-1), item["vs_k1_pct"], key)
                        close(100*(w/group["flci_24k"]["w_mean"]-1), item["vs_flci_pct"], key)
                        if m.startswith("pu_") and abs(base-full)>1e-9:
                            close(100*(base-w)/(base-full), item["eta_cert_vs_k1_pct"], key)
                        close(w-full, item["paired_vs_full"]["mean_abs_diff"], key)
                        count10 += 1
                        if reg == "r4_excl":
                            tests.append(dict(cell=key, method=m, width=w, one=item["excl_1s"],
                                              two=item["excl_2s"], covered=item["cov"]))
    nonzero = [r for r in selection if r["mu"]]
    require(len(rows)==40 and len(nonzero)==24 and count10 == 1056, "coverage of cells")
    ranks = {k:stats(rows, "rho", k) for k in ("r1","r3","r4")}
    ranks["r4_partial_det_mu"] = within(rows, "rho", "r4", ["det","mu"])
    ranks["r4_partial_det_obs"] = within(rows, "rho", "r4", ["det","obs"])
    ranks["r4_leave_out"] = {str(mu):stats([r for r in rows if r["mu"] != mu],"rho","r4")
                              for mu in (0,40,140,200)}
    out = dict(scope="archived summaries only; cells and repeated subsamples are dependent",
               files=len(files), v9_scenarios=count9, v10_method_cells=count10,
               rank_correlations=ranks, selection={mode:decisions(nonzero,mode) for mode in
                                                   ("fixed_bridge","indep_bridge")})
    out["selection"]["by_mu"] = {str(mu):decisions([x for x in nonzero if x["mu"]==mu],"fixed_bridge")
                                 for mu in (40,140,200)}
    st1 = read_json(RESULTS/"real_cpp_step1_autopsy_and_obs_k2.json")
    hl = read_json(RESULTS/"real_cpp_hllhc_phase2_puppi_benchmark.json")
    collect = []
    def add(engine, name, rho, gain):
        collect.append(dict(engine=engine,case=name,rho=rho,gain=gain,
                            residual_only=100*(1-1/math.sqrt(1+rho))))
    for k,v in st1["part1b_obs_k1_vs_k2_vs_flci"].items():
        if abs(v["B"]-.376)<=1e-3:
            add("Run2",k,v["rho_var_over_rg2"],v["gain_k2_vs_k1_pct"])
    for tag,block in hl["by_mu"].items():
        for k,v in block["R4_obs"].items():
            add("Phase2",tag+"_"+k,v["rho_mean"],v["gain_k2_vs_k1_pct"])
    for row in rows:
        x = v9["part2_anova_and_pilot"]["full_anova_py8"][row["cell"]]
        add("Geant4",row["cell"],x["rho"],row["r4"])
    require(len(collect)==75,"Fig. 2b point count")
    scores = {}
    for engine in ["all","Run2","Phase2","Geant4"]:
        subset = [c for c in collect if engine=="all" or c["engine"]==engine]
        scores[engine]=dict(n=len(subset), rank=stats(subset,"rho","gain"),
            mean_abs_gap_pp=float(np.mean([abs(r["gain"]-r["residual_only"]) for r in subset])),
            outside_axes=[r["case"] for r in subset if not (0<=r["rho"]<=1.24 and -4.6<=r["gain"]<=34)])
    out["figure_2b"] = scores
    w = read_json(RESULTS/"real_cpp_p0_p1_p2_ult_audit.json")["block1_witness_audit"]
    witnesses = w["by_radius"]["B_0.465"]
    for key,r in witnesses.items():
        close(r["eh_plus_selfnorm_GeV"]-r["eh_minus_selfnorm_GeV"],r["gap_selfnorm_w1_GeV"],key)
        for metric,field in [("max_B_hat","B_hat"),("max_B_UCB99_boot","B_UCB99_boot"),
                             ("max_B_UCB99_nonasymp_EB","B_UCB995_nonasymp_EB")]:
            close(r[metric],max(r[name+"_chi2_audit"][field] for name in ("plus","minus")),key)
    out["witness_0465"] = {k:{f:r[f] for f in ("gap_selfnorm_w1_GeV","max_B_hat",
                              "max_B_UCB99_boot","max_B_UCB99_nonasymp_EB")} for k,r in witnesses.items()}
    return out, {"archived_fig2b":collect,"archived_rank":rows,"archived_select":selection,"archived_exclusion":tests}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result, tables = audit()
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/"evidence.json").write_text(text,encoding="utf8")
        for name, rows in tables.items():
            with (args.out/(name+".csv")).open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
