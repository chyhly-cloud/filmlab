"""Step 2: radially averaged NPS of real flat tiles vs model patches at matched code; split by JPEG table class."""
import sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from an import *

meta = json.load(open(OUT / "real" / "jpeg_meta.json"))
FC = est.FC
BINS = [(60, 100), (100, 140), (140, 180), (180, 205), (205, 235)]
res = {}
for film, mname in (("6_KODAK400TX", "m_grain_trix.npz"), ("7_ILFORDHP5PLUS", "m_grain_hp5.npz")):
    R = real_sel(real(film, "Yraw"), "measure")
    cls = np.array(["q1" if meta[f"{film}/{f}"]["q"]["0"][0] == 1 else "q85" for f in R.frames])
    fcls = cls[R["frame"].astype(int)]
    mods = {t: model(mname, t) for t in ("raw", "jpeg")}
    print("\n", film, "frames:", dict(zip(R.frames, cls)))
    for lo, hi in BINS:
        for c in ("q1", "q85"):
            m = (R["mean"] >= lo) & (R["mean"] < hi) & (fcls == c)
            if m.sum() < 20:
                continue
            b = R.sub(m); code = med(b["mean"])
            Pr = est.radial(b.P2).mean(0)
            # model: nearest code patch
            line = {}
            for t, ms in mods.items():
                cs = np.array([med(s["mean"]) for s in ms]); s = ms[int(np.argmin(abs(cs - code)))]
                line[t] = (est.radial(s.P2).mean(0), med(s["mean"]))
            Pm = line["raw" if c == "q1" else "jpeg"][0]
            # shape: normalise by total power (mean over the 2D periodogram)
            sr = Pr / b.P2.mean(); sm = Pm / (s.P2.mean())
            ratio_abs = Pr / Pm
            rs = (Pr / Pr[1:].mean()) / (Pm / Pm[1:].mean())
            res.setdefault(film, []).append(dict(bin=[lo, hi], cls=c, code=code, n=int(m.sum()), model_code=line["raw"][1],
                                                 P_real=Pr.tolist(), P_model_raw=line["raw"][0].tolist(), P_model_jpeg=line["jpeg"][0].tolist()))
            print(f"  {lo}-{hi} {c:3s} n={m.sum():4d} code {code:5.1f} | shape ratio real/model (f=" + " ".join(f"{f:.2f}" for f in FC[1::2]) + ")")
            print("      " + " ".join(f"{x:5.2f}" for x in rs[1::2]) + f"   | abs ratio mean {np.sqrt(ratio_abs[1:].mean()):.2f}")
json.dump(dict(fc=FC.tolist(), rows=res), open(OUT / "a3_nps.json", "w"), indent=1)
