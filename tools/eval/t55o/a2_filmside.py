"""Step 1b: why the model / real ratio jumps between code 184 and 215: per-frame film side (sigma_code / frame slope) vs model
sigma_D at the frame's density; and the decomposition of the grain-mode model (pooled lab slope x sigma_D at grain-mode D)."""
import sys, json, gzip
sys.path.insert(0, __import__("os").path.dirname(__file__)); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
import numpy as np
from an import *

fs = json.load(open(REPO / "silvergrain/validation/data/realscan_rpl_filmside.json"))["frames"]
sh = json.load(gzip.open(REPO / "tools/eval/t55n/shoulder_real.json.gz", "rt"))["bw_slope"]["frames"]
md = json.load(open(OUT / "m_density.json"))
EDG = [150, 170, 190, 200, 210, 216, 222, 228, 234, 240, 245]

def D_of_code(key, code):
    p = np.poly1d(fs[key]["tone_poly"]); lo, hi = fs[key]["tone_D_range"]
    Dg = np.linspace(lo, hi, 2000); Cg = p(Dg)
    cmax = Cg.max(); ctop = min(cmax, 175.0)
    if code <= ctop:
        return float(np.interp(code, Cg[:np.argmax(Cg) + 1], Dg[:np.argmax(Cg) + 1]))
    D = float(np.interp(ctop, Cg[:np.argmax(Cg) + 1], Dg[:np.argmax(Cg) + 1]))
    bins = [(b["lo"], b["hi"], b["slope_tile"]) for b in sh[key]["bins"]]
    c = ctop
    while c < code:                                     # integrate dD = dc / slope with the frame's own local slopes
        s = next((b[2] for b in bins if b[0] <= c < b[1] and b[2]), None)
        if s is None:
            s = [b[2] for b in bins if b[2]][-1]
        dc = min(1.0, code - c); D += dc / s; c += dc
    return D

def slope_of(key, code):
    for b in sh[key]["bins"]:
        if b["lo"] <= code < b["hi"]:
            return b["slope_tile"]

out = {}
for film, mk in (("6_KODAK400TX", "kodak_trix_400"), ("7_ILFORDHP5PLUS", "ilford_hp5_plus")):
    R = real_sel(real(film, "L"), "t55n")
    mD = np.array([r["D"] for r in md if r["film"] == mk]); mS = np.array([r["s_px"] for r in md if r["film"] == mk])
    m48 = np.array([r["s48"] for r in md if r["film"] == mk])
    rows = []
    print("\n", film, "frame | code  n  s_px  slope  D_f | real sD_px  model sD_px  film-side ratio")
    for fi, fname in enumerate(R.frames):
        key = f"{film}/{fname}"
        for lo, hi in zip(EDG[:-1], EDG[1:]):
            m = (R["frame"] == fi) & (R["mean"] >= lo) & (R["mean"] < hi)
            sl = slope_of(key, (lo + hi) / 2)
            if m.sum() < 5 or not sl:
                continue
            b = R.sub(m); code = med(b["mean"]); D = D_of_code(key, code)
            spx = med(b.s_px); s48 = med(b.s48)
            mpx = float(np.interp(D, mD, mS)); mm48 = float(np.interp(D, mD, m48))
            rows.append(dict(frame=fname, lo=lo, hi=hi, code=code, n=int(m.sum()), s_px=spx, s48=s48, slope=sl, D=D,
                             real_sD_px=1000 * spx / sl, model_sD_px=mpx, ratio_px=1000 * spx / sl / mpx,
                             ratio_48=1000 * s48 / sl / mm48))
            if lo >= 190:
                print(f"  {fname[:7]:7s} | {code:5.1f} {m.sum():4d} {spx:5.2f} {sl:5.0f} {D:5.2f} | {1000*spx/sl:6.1f} {mpx:6.1f} {1000*spx/sl/mpx:6.2f}")
    out[film] = rows
    a = np.array([[r["lo"], r["ratio_px"], r["ratio_48"], r["n"]] for r in rows])
    print("  pooled film-side ratio (median over frames) by bin:")
    for lo in EDG[:-1]:
        s = a[a[:, 0] == lo]
        if len(s):
            print(f"   {lo}: px {np.median(s[:,1]):.2f}  48 {np.median(s[:,2]):.2f}  ({len(s)} frames)")
json.dump(out, open(OUT / "a2_filmside.json", "w"), indent=1)

# grain-mode model decomposition: pooled lab slope at u_p and the film density D_bar the grain mode samples
import silvergrain as sg
from silvergrain.labtone import tone
from silvergrain.image import expose
T = tone("rpl_noritsu", "bw")[0]
print("\n grain-mode model: photo code -> u_p, pooled slope, film D_bar (Tri-X XTOL); full-mode fixed timing D at same code")
for c in (184, 205, 215, 222, 230):
    v = ((c / 255 + 0.055) / 1.055) ** 2.4
    ex = expose(np.full((4, 4, 3), v), "kodak_trix_400", "xtol", format=0.08)
    Db = float(np.atleast_1d(ex.emulsion.mean_density(ex.H.ravel()[0]))[0])
    Dg = float(np.atleast_1d(ex.emulsion.mean_density(ex.info["H_grey_lux_s"]))[0])
    up = float(T.u_of(np.array([c]))[0]); s = float(T.slope(np.array([up]))[0])
    print(f"  {c}: u_p {up:.3f} slope {s:.0f}  grain D_bar {Db:.2f}  (full fixed: D = {Dg + up:.2f})")
