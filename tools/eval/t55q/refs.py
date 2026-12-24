"""T55q: re-evaluate the T55o film-side table (o.2) with per-frame 40-px slopes from the dense-warp registration
(held-out comparison only; nothing is fitted). Inputs: T55o results (a2_filmside rows: per frame/bin real s_px, s48, T55n slope, D;
m_density), realscan_rpl_filmside.json (per-frame tone poly), out/slopes_real.json (new_s4 / old_s4 40-px per-frame slopes).
usage: python3 refs.py slopes_real.json out.json [variant]"""
import gzip
import json
import sys

import numpy as np

from pathlib import Path
REPO = str(Path(__file__).resolve().parents[3])
t5o = json.load(gzip.open(f"{REPO}/tools/eval/t55o/results/t55o_results.json.gz", "rt"))
fs = json.load(open(f"{REPO}/silvergrain/validation/data/realscan_rpl_filmside.json"))["frames"]
sl = json.load(open(sys.argv[1]))
VAR = sys.argv[3] if len(sys.argv) > 3 else "new_s4"
E = sl["edges"]
md = t5o["m_density"]


def frame_slopes(key, var):
    f = sl["frames"][key.replace("/", "__")][var]["40"]["med"]
    return [(E[i], E[i + 1], f[i]) for i in range(len(E) - 1)]


def D_of_code(key, code, bins):
    p = np.poly1d(fs[key]["tone_poly"]); lo, hi = fs[key]["tone_D_range"]
    Dg = np.linspace(lo, hi, 2000); Cg = p(Dg)
    ctop = min(Cg.max(), 175.0)
    D = float(np.interp(min(code, ctop), Cg[:np.argmax(Cg) + 1], Dg[:np.argmax(Cg) + 1]))
    c = ctop
    while c < code:
        s = next((b[2] for b in bins if b[0] <= c < b[1] and b[2]), None)
        if s is None:
            s = [b[2] for b in bins if b[2]][-1]
        dc = min(1.0, code - c); D += dc / s; c += dc
    return D


out = {}
for film, mk in (("6_KODAK400TX", "kodak_trix_400"), ("7_ILFORDHP5PLUS", "ilford_hp5_plus")):
    mD = np.array([r["D"] for r in md if r["film"] == mk]); mS = np.array([r["s_px"] for r in md if r["film"] == mk])
    m48 = np.array([r["s48"] for r in md if r["film"] == mk])
    rows = []
    for r in t5o["a2_filmside"][film]:
        key = f"{film}/{r['frame']}"
        bins = frame_slopes(key, VAR)
        s_new = next((b[2] for b in bins if b[0] <= r["code"] < b[1]), None)
        if s_new is None:
            continue
        D = D_of_code(key, r["code"], bins)
        mpx = float(np.interp(D, mD, mS)); mm48 = float(np.interp(D, mD, m48))
        rows.append(dict(r, slope_new=s_new, D_new=D, ratio_px_new=1000 * r["s_px"] / s_new / mpx,
                         ratio_48_new=1000 * r["s48"] / s_new / mm48))
    out[film] = rows
    print(f"\n{film} [{VAR}] film-side ratio sigma_px (sigma_48): old T55o -> new slopes; cells = median over frame-bins (n)")
    Dcl = [(0, 0.6), (0.6, 0.9), (0.9, 1.1), (1.1, 1.3), (1.3, 1.5), (1.5, 1.9)]
    print("  D        | code 150-205: old -> new          | code 205-245: old -> new")
    tab = []
    for lo, hi in Dcl:
        cells = []
        for clo, chi in ((150, 205), (205, 246)):
            a = [x for x in rows if lo <= x["D"] < hi and clo <= x["code"] < chi]
            b = [x for x in rows if lo <= x["D_new"] < hi and clo <= x["code"] < chi]
            o = (np.median([x["ratio_px"] for x in a]), np.median([x["ratio_48"] for x in a]), len(a)) if a else (np.nan, np.nan, 0)
            n = (np.median([x["ratio_px_new"] for x in b]), np.median([x["ratio_48_new"] for x in b]), len(b)) if b else (np.nan, np.nan, 0)
            cells.append((o, n))
        tab.append(dict(D=[lo, hi], cells=[[list(map(float, c[0])), list(map(float, c[1]))] for c in cells]))
        print(f"  {lo:.1f}-{hi:.1f}  | " + " | ".join(f"{c[0][0]:.2f} ({c[0][1]:.2f}) n{c[0][2]} -> {c[1][0]:.2f} ({c[1][1]:.2f}) n{c[1][2]}" for c in cells))
    # by code bin, pooled over frames (geometric mean weighted by n), like o.2 column "按帧影调与 D"
    print("  code bin | slope old/new (frames gm) | ratio_px old -> new | D old -> new")
    for lo in (150, 170, 190, 200, 210, 216, 222, 228, 234):
        a = [x for x in rows if x["lo"] == lo]
        if not a:
            continue
        w = np.array([x["n"] for x in a], float)
        gm = lambda v: float(np.exp(np.average(np.log(v), weights=w)))
        print(f"  {lo:4d}     | {gm([x['slope'] for x in a]):5.0f} / {gm([x['slope_new'] for x in a]):5.0f}  ({len(a)} fr) | "
              f"{gm([x['ratio_px'] for x in a]):.3f} -> {gm([x['ratio_px_new'] for x in a]):.3f} | "
              f"{np.average([x['D'] for x in a], weights=w):.2f} -> {np.average([x['D_new'] for x in a], weights=w):.2f}")
    out[film + "/table"] = tab
json.dump(out, open(sys.argv[2], "w"), indent=1)
