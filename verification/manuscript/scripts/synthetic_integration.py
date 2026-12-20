"""Seeded integration exercise. Does not load, estimate or replace any physical result."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
for folder in ("experiments","src"):
    if str(ROOT/folder) not in sys.path:
        sys.path.insert(0, str(ROOT/folder))
import run_inpac_v9_geant4_closure as old
import run_inpac_v10_selective_pu as new
from luoshen_checks import validate_record, require, write_json


def synthetic_pool(n, rng, shift):
    # Six correlated variables, two crossed noise sources and missing readings.
    mean = np.array([48+shift,245,.48,32+shift,34,1.])
    sd = np.array([13,24,.09,10,7,.4])
    x = np.abs(mean+rng.normal(size=(n,6))*sd)
    p = {"X":x}
    s1,s2,b1,b2 = rng.normal(size=(4,n,6))*sd*.24
    for key,s,b in [("1",s1,b1), ("ind",s2,b2), ("fhs",s1,b2), ("fpu",s2,b1),
                    ("j",s1,b1)]:
        y = x+s+b
        if key == "j":
            y[:,[0,1,3]] *= 1.025
        p["p200_"+key] = y
        p["p200_"+key+"_has"] = y[:,1] > 184.
    return p


def exercise(full=False):
    rng = np.random.default_rng(99881)
    pools = {k:synthetic_pool(n,rng,shift) for k,n,shift in (
        ("nom",26497,0),("r1",6400,0),("r2",4100,0.2),("r3",6300,.7),("zw",1500,17.))}
    old._G.update(pools, n_pilot=2000)
    new._G.update(pools)
    result = {"scope":"synthetic arrays only", "seed":99881}
    with threadpool_limits(limits=1):
        _,_,_,row = old._run_blind_trial((0,"pf","p",200))
        require(row["crn_meta"]["d1"]["n_cal"]==2000,"CRN")
        scenarios = 0
        for group, obs in row.items():
            if group=="crn_meta":
                continue
            for values in obs.values():
                for m in ("k1","k2"):
                    lo,hi,w = (values[m+"_"+x] for x in ("lo","hi","w"))
                    require(0 <= lo <= hi and np.isclose(hi-lo,w), "invalid interval")
                scenarios += 1
        require(scenarios==25,"missing scenarios")
        result["v9_cells"]=scenarios
        chunk = new._run_block3_chunk(("pf",200,0,1))
        count=0
        for x in chunk["rec"].values():
            for reg, methods in x.items():
                for m, data in methods.items():
                    validate_record(data,chunk,reg=="r4_excl")
                    count+=1
        require(count==176,"incomplete synthetic trial")
        result["v10_cells"]=count
        if full:
            for data in pools.values():
                data["micro"]=rng.normal(size=(len(data["X"]),8))
                for kind in ("c","p"):
                    for mu in (0,40,140,200):
                        for end in ("","_has"):
                            data[f"{kind}{mu}_1"+end]=data["p200_1"+end]
                            data[f"{kind}0_2"+end]=data["p200_ind"+end]
            wit=old.run_part1_mismatch_and_witness(
                pools["nom"], pools["r3"], pools["r2"], pools["r1"], pools["zw"])
            for det in ("pf","calo"):
                for key in ("B_0.376","B_0.465"):
                    w=wit["witness_b_geant4"][det][key]
                    require(w["auc_row_overlap"]==0 and np.isclose(
                        w["fixed_bridge_draw2"]["delta_h"], w["delta_true_gev"]), "witness")
            json.dumps(wit,allow_nan=False)
            result["witness_code_paths"]=4
            key, res = new._run_block4b_combo(("pf",200))
            require(key=="pf_mu200" and len(res["calibration_by_obs"]["mean_mSD"])==20, "R5")
            result["r5_combinations"]=sum(len(g) for o in ("mean_mass","mean_mSD")
                                           for g in res[o].values())
            result["r5_trials_per_combination"]=20
            json.dumps(res,allow_nan=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-r5", action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    result = exercise(args.include_r5)
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result))
