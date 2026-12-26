"""Pool slopes.py sim output: per frame r_T = slope_T / slope_40 for real (new_s*) and simulated copy chain (sim_n*_s*);
report medians over frames of r_real, r_sim, r_real/r_sim, and r_real/r_sim normalised by its 150-200 baseline;
also the 40-px slope recovered in the sim vs the sim's true slope (1/g').
usage: python3 pool_sim.py slopes_sim.json [films]"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
films = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("6_", "7_")
E = d["edges"]; B = d["blocks"]
labels = [f"{a}-{b}" for a, b in zip(E[:-1], E[1:])]
base_idx = [i for i, (a, b) in enumerate(zip(E[:-1], E[1:])) if a >= 150 and b <= 200]
fr = {k: v for k, v in d["frames"].items() if k.startswith(films)}
arr = lambda v, var, T: np.array([np.nan if x is None else x for x in v[var][str(T)]["med"]], float)
out = {}
for sig in ("4", "2"):
    for ns in ("1", "2"):
        real, sim = f"new_s{sig}", f"sim_n{ns}_s{sig}"
        print(f"\n== sigma {sig}, sim noise x{ns}  [{','.join(films)}; {len(fr)} frames]")
        print("bin        " + " ".join(f"{l:>8s}" for l in labels))
        s40r = np.array([arr(v, real, 40) for v in fr.values()]); s40s = np.array([arr(v, sim, 40) for v in fr.values()])
        tru = np.array([v["sim_true_slope"] for v in fr.values()])
        print("sim40/true " + " ".join(f"{x:8.3f}" for x in np.nanmedian(s40s / tru, 0)))
        res = {}
        for T in B[1:]:
            rr = np.array([arr(v, real, T) for v in fr.values()]) / s40r
            rs = np.array([arr(v, sim, T) for v in fr.values()]) / s40s
            q = rr / rs
            qn = q / np.nanmedian(q[:, base_idx], 1, keepdims=True)
            res[T] = dict(r_real=np.nanmedian(rr, 0).tolist(), r_sim=np.nanmedian(rs, 0).tolist(), q=np.nanmedian(q, 0).tolist(),
                          qn=np.nanmedian(qn, 0).tolist(), qn_q25=np.nanpercentile(qn, 25, 0).tolist(), qn_q75=np.nanpercentile(qn, 75, 0).tolist(),
                          n=np.sum(np.isfinite(q), 0).tolist())
            f = lambda a: " ".join(f"{x:8.3f}" if np.isfinite(x) else "       -" for x in a)
            print(f"r{T:<2d} real   " + f(np.nanmedian(rr, 0)))
            print(f"r{T:<2d} sim    " + f(np.nanmedian(rs, 0)))
            print(f"r{T:<2d} re/sim " + f(np.nanmedian(q, 0)))
            print(f"   norm   " + f(np.nanmedian(qn, 0)) + "   n " + " ".join(str(x) for x in np.sum(np.isfinite(q), 0)))
            print(f"   q25-75 " + " ".join(f"{a:4.2f}-{b:4.2f}"[:8].rjust(8) if np.isfinite(a) else "       -" for a, b in
                                      zip(np.nanpercentile(qn, 25, 0), np.nanpercentile(qn, 75, 0))))
        out[f"s{sig}_n{ns}"] = res
json.dump(dict(labels=labels, films=films, pooled=out), open(sys.argv[1].replace(".json", f"_pooled_{'_'.join(films)}.json"), "w"), indent=1)
