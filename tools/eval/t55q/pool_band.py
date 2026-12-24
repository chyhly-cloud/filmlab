"""Pool band.py: per frame H = S_CD/S_DD per band and code class for real and sim; q = H_real/H_sim; normalised by class
150-200 of the same band; medians over frames (classes with >= 8 tiles). usage: python3 pool_band.py band.json [films]"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
films = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("6_", "7_")
fr = {k: v for k, v in d["frames"].items() if k.startswith(films)}
cls = [f"{a}-{b}" for a, b in d["classes"]]
out = {}
for sim in ("sim_n1", "sim_n2"):
    print(f"\n== {sim} [{','.join(films)}] q = H_real/H_sim normalised to class 150-200 (median over frames; n frames)")
    print("band(px)   " + " ".join(f"{c:>12s}" for c in cls))
    res = {}
    for b in d["bands"]:
        Q, Hr, Hs = [], [], []
        for v in fr.values():
            hr = np.array([x[0] / x[1] if x[2] >= 8 else np.nan for x in v["real"][b]])
            hs = np.array([x[0] / x[1] if x[2] >= 8 else np.nan for x in v[sim][b]])
            q = hr / hs
            Q.append(q / q[1]); Hr.append(hr); Hs.append(hs)
        Q = np.array(Q); n = np.sum(np.isfinite(Q), 0)
        med = np.nanmedian(Q, 0)
        res[b] = dict(qn=med.tolist(), n=n.tolist(), q25=np.nanpercentile(Q, 25, 0).tolist(), q75=np.nanpercentile(Q, 75, 0).tolist(),
                      H_real=np.nanmedian(np.array(Hr), 0).tolist(), H_sim=np.nanmedian(np.array(Hs), 0).tolist())
        print(f"{b:>9s}  " + " ".join(f"{m:7.3f} ({k:2d})" if np.isfinite(m) else "        -   " for m, k in zip(med, n)))
    out[sim] = res
    print("raw H_real (median over frames) / H_sim:")
    for b in d["bands"]:
        print(f"{b:>9s}  " + " ".join(f"{a:5.0f}/{s:5.0f} " if np.isfinite(a) and np.isfinite(s) else "      -     " for a, s in zip(res[b]["H_real"], res[b]["H_sim"])))
json.dump(dict(classes=cls, films=films, pooled=out), open(sys.argv[1].replace(".json", f"_pooled_{'_'.join(films)}.json"), "w"), indent=1)
