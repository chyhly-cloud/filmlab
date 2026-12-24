"""Pool slopes.py output: per variant, median over frames of the 40-px slope per code bin, and of the ratio small/40
(per frame first); normalised by the baseline (bins 150-200). Optionally films separately.
usage: python3 pool.py slopes.json [variant ...]"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
E = d["edges"]; B = d["blocks"]
labels = [f"{a}-{b}" for a, b in zip(E[:-1], E[1:])]
base_idx = [i for i, (a, b) in enumerate(zip(E[:-1], E[1:])) if a >= 150 and b <= 200]
variants = sys.argv[2:] or sorted({k for f in d["frames"].values() for k in f if k.startswith(("new", "old", "sim_"))})


def pooled(var, films=("6_", "7_")):
    fr = {k: v[var] for k, v in d["frames"].items() if var in v and k.startswith(films)}
    out = {}
    s40 = np.array([[np.nan if x is None else x for x in v[str(40)]["med"]] for v in fr.values()])
    out["slope40"] = np.nanmedian(s40, 0)
    out["n40"] = np.sum(np.isfinite(s40), 0)
    for T in B[1:]:
        sT = np.array([[np.nan if x is None else x for x in v[str(T)]["med"]] for v in fr.values()])
        r = sT / s40
        rm = np.nanmedian(r, 0)
        # per-frame baseline normalisation, then median
        base = np.nanmedian(r[:, base_idx], 1, keepdims=True)
        rn = np.nanmedian(r / base, 0)
        out[f"r{T}"] = rm; out[f"rn{T}"] = rn; out[f"nf{T}"] = np.sum(np.isfinite(r), 0)
        out[f"r{T}_q"] = (np.nanpercentile(r / base, 25, 0), np.nanpercentile(r / base, 75, 0))
    return out


if __name__ == "__main__":
    for var in variants:
        for films, nm in ((("6_", "7_"), "all"), (("6_",), "TriX"), (("7_",), "HP5")):
            try:
                p = pooled(var, films)
            except Exception as e:  # noqa
                continue
            print(f"== {var} [{nm}]")
            print("bin      " + " ".join(f"{l:>8s}" for l in labels))
            print("slope40  " + " ".join(f"{x:8.0f}" if np.isfinite(x) else "       -" for x in p["slope40"]))
            print("nfr40    " + " ".join(f"{x:8d}" for x in p["n40"]))
            for T in B[1:]:
                print(f"r{T:<2d}/40   " + " ".join(f"{x:8.3f}" if np.isfinite(x) else "       -" for x in p[f"r{T}"]))
                print(f"rn{T:<2d}     " + " ".join(f"{x:8.3f}" if np.isfinite(x) else "       -" for x in p[f"rn{T}"]))
