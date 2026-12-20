"""Step 1: the 1.45 (T55n) and the 0.93 (labtone) on the same tiles / same model patches."""
import sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
from an import *

BINS = [(160, 200), (200, 210), (210, 220), (220, 225), (225, 230), (230, 235), (235, 240), (240, 245), (245, 250)]
res = {}
for film, mname in (("6_KODAK400TX", "m_grain_trix.npz"), ("7_ILFORDHP5PLUS", "m_grain_hp5.npz")):
    R = real(film, "L")
    mods = {t: model(mname, t) for t in ("raw", "jpeg")}
    print("\n", film)
    for sel in ("t55n", "t51b"):
        S = real_sel(R, sel)
        print(f"  selection {sel}")
        print("   bin      n  fr | real s_px  s48  px/48 | model(raw) s_px s48 px/48 | ratio_px ratio_48 | jpeg-model ratio_px ratio_48 | frame-median ratio_px ratio_48")
        for lo, hi in BINS:
            m = (S["mean"] >= lo) & (S["mean"] < hi)
            if m.sum() < 3:
                continue
            b = S.sub(m); code = med(b["mean"])
            fr = R["frame"][np.isin(np.arange(len(R.rec)), np.nonzero(R["flat"] > 0.5)[0])] if False else None
            rpx, r48 = med(b.s_px), med(b.s48)
            row = dict(code=code, n=int(m.sum()), real_s_px=rpx, real_s48=r48)
            for t, ms in mods.items():
                mpx = interp(model_curve(ms, "s_px"), code); m48 = interp(model_curve(ms, "s48"), code)
                row[t] = dict(s_px=mpx, s48=m48)
            # T51b style: per-frame median, then median over frames (frames with >= 5 tiles)
            frs = b["frame"]; fpx, f48 = [], []
            for f in np.unique(frs):
                mm = frs == f
                if mm.sum() >= 5:
                    fpx.append(med(b.s_px[mm])); f48.append(med(b.s48[mm]))
            row["frame_median"] = dict(s_px=med(fpx), s48=med(f48), n_frames=len(fpx))
            res.setdefault(film, {}).setdefault(sel, []).append(row)
            print(f"  {lo}-{hi} {m.sum():5d} {len(fpx):2d} | {rpx:6.2f} {r48:5.2f} {rpx/r48:5.2f} | {row['raw']['s_px']:6.2f} {row['raw']['s48']:5.2f} {row['raw']['s_px']/row['raw']['s48']:5.2f} |"
                  f" {rpx/row['raw']['s_px']:5.2f} {r48/row['raw']['s48']:5.2f} | {rpx/row['jpeg']['s_px']:5.2f} {r48/row['jpeg']['s48']:5.2f} |"
                  f" {med(fpx)/row['raw']['s_px']:5.2f} {med(f48)/row['raw']['s48']:5.2f}")
json.dump(res, open(OUT / "a1_reconcile.json", "w"), indent=1)
