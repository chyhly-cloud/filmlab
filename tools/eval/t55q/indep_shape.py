"""T55q: independent sigma(D) shape data vs model (product path, macro) as sigma(D)/sigma(0.6), aperture-free.
Sources: silvergrain/validation/data/bw_granularity_vs_density.json (SMPTE 1968 Tri-X 5233, 4-X 5224; ISPRS 2405),
t55m_evidence.json (grainifier HP5+ EI1600, Double-X 5222; scanner density, 6.35 um px).
Model: Tri-X D-76 / XTOL, 48 um, net diffuse density."""
import json
import sys

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, REPO)
M = json.load(open(sys.argv[1]))
ref = json.load(open(REPO + "/silvergrain/validation/data/bw_granularity_vs_density.json"))
ev = json.load(open(REPO + "/silvergrain/validation/data/t55m_evidence.json"))
mn = np.array(M["macro/d76/48um"]["net"]); ms = np.array(M["macro/d76/48um"]["sigma"])
mg = np.array(M["grain/d76/48um"]["sigma"])
model = lambda d: np.interp(d, mn, ms)
modelg = lambda d: np.interp(d, mn, mg)
out = {}
for key in ("trix_5233_smpte1968", "4x_5224_smpte1968"):
    d = ref["series"][key]
    Dg = np.array(d["density"]); s = np.array(d["sigma"])
    for fog in d["fog_band"]:
        net = Dg - fog
        s06 = np.interp(0.6, net, s)
        rows = []
        for top in (1.0, 1.2, 1.4, net.max()):
            if top > net.max() + 1e-9:
                continue
            dr = np.interp(top, net, s) / s06
            mr = model(top) / model(0.6)
            rows.append(dict(net=round(float(top), 2), data=float(dr), model=float(mr), data_over_model=float(dr / mr),
                             model_grain=float(modelg(top) / modelg(0.6))))
        sel = net >= 0.4
        p = float(np.polyfit(np.log(net[sel]), np.log(s[sel]), 1)[0])
        # extrapolate data to 1.7 with its own log-log fit over net >= 0.4
        r17 = float((1.7 / 0.6) ** p)
        out[f"{key}/fog{fog}"] = dict(rows=rows, p_data=p, r17_06_extrap=r17, r17_06_model=float(model(1.7) / model(0.6)))
        print(key, "fog", fog, "p %.3f" % p, " ".join(f"[{r['net']}: data {r['data']:.3f} model {r['model']:.3f} d/m {r['data_over_model']:.3f}]" for r in rows),
              "extrap r17/06 %.3f vs model %.3f" % (r17, model(1.7) / model(0.6)))
# ISPRS lines
rows = ref["lines_isprs"]["rows"]
r = np.array([x["s14"] / x["s07"] for x in rows])
out["isprs"] = dict(ratio_14_07=r.tolist(), median=float(np.median(r)), model=float(model(1.4) / model(0.7)))
print("ISPRS s(1.4)/s(0.7): median %.3f range %.2f-%.2f; model %.3f" % (np.median(r), r.min(), r.max(), model(1.4) / model(0.7)))
# grainifier (scanner density incl. base+fog; per 6.35 um pixel) -- analogue only
g = ev["hp5_grainifier"]
Ds = np.array(g["density_scanner"])
for nm in ("sigma_px_hp5", "sigma_px_double_x"):
    s = np.array([np.nan if v is None else v for v in g[nm]], float)
    ok = np.isfinite(s)
    for base in (0.05, 0.15):
        net = Ds[ok] - base; ss = s[ok]
        r = np.interp(1.7, net, ss) / np.interp(0.6, net, ss)
        out[f"grainifier/{nm}/base{base}"] = float(r)
        print("grainifier", nm, "base", base, "s(1.7)/s(0.6) = %.3f" % r)
json.dump(out, open(sys.argv[2], "w"), indent=1)
