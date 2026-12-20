"""Step 1c: decomposition of the T55n ratio at codes 184-235: grain-mode model -> frame-matched model (each real tile's own frame
slope and negative density) -> + JPEG of that frame -> real."""
import sys, json
sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from an import *

meta = json.load(open(OUT / "real" / "jpeg_meta.json"))
a2 = json.load(open(OUT / "a2_filmside.json"))
md = json.load(open(OUT / "m_density.json"))
BINS = [(170, 190), (190, 200), (200, 210), (210, 216), (216, 222), (222, 228), (228, 234)]
out = {}
for film, mk, mname in (("6_KODAK400TX", "kodak_trix_400", "m_grain_trix.npz"), ("7_ILFORDHP5PLUS", "ilford_hp5_plus", "m_grain_hp5.npz")):
    raw, jp = model(mname, "raw"), model(mname, "jpeg")
    craw, jraw = model_curve(raw, "s_px"), model_curve(jp, "s_px")
    jf = lambda c: interp(jraw, c) / interp(craw, c)           # JPEG sigma_px factor of the model at that code
    rows = [r for r in a2[film]]
    print("\n", film, " bin   | real  | T55n-model  ratio | frame-matched raw ratio | +JPEG ratio | slope frames/pooled  D frames/grain")
    from silvergrain.labtone import tone
    T = tone("rpl_noritsu", "bw")[0]
    for lo, hi in BINS:
        rr = [r for r in rows if r["lo"] == lo]
        if not rr:
            continue
        n = np.array([r["n"] for r in rr], float)
        real_px = np.array([r["s_px"] for r in rr]); code = float(np.average([r["code"] for r in rr], weights=n))
        pred = np.array([r["slope"] * r["model_sD_px"] / 1000 for r in rr])
        q85 = np.array([meta[f"{film}/{r['frame']}"]["q"]["0"][0] != 1 for r in rr])
        predj = pred * np.where(q85, [jf(r["code"]) for r in rr], 1.0)
        wm = lambda v: float(np.exp(np.average(np.log(v), weights=n)))
        m55 = interp(craw, code)
        up = float(T.u_of(np.array([code]))[0]); sl_pool = float(T.slope(np.array([up]))[0])
        row = dict(bin=[lo, hi], code=code, real=wm(real_px), t55n_model=m55, frame_model=wm(pred), frame_model_jpeg=wm(predj),
                   slope_frames=wm(np.array([r["slope"] for r in rr])), slope_pooled=sl_pool, D_frames=float(np.average([r["D"] for r in rr], weights=n)))
        out.setdefault(film, []).append(row)
        print(f"  {lo}-{hi} | {row['real']:5.2f} | {m55:5.2f} {row['real']/m55:5.2f} | {row['frame_model']:5.2f} {row['real']/row['frame_model']:5.2f} |"
              f" {row['frame_model_jpeg']:5.2f} {row['real']/row['frame_model_jpeg']:5.2f} | {row['slope_frames']:4.0f}/{sl_pool:4.0f}  {row['D_frames']:.2f}")
json.dump(out, open(OUT / "a5_decomp.json", "w"), indent=1)
