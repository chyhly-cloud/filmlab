"""T69 第 5 节: 渲染候选。GENERATION = 丙 bing / 丁 ding / 戊 wu (研究原型, 不进库)。其余用法同 ../t32_epfl_trace.py。
FILMLAB_DATA=… CAMERA=1 GENERATION=bing python3 render.py 眩光目录 输出目录 帧…"""
import os, sys
from pathlib import Path
import numpy as np
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]
import t32_epfl_trace as T
from filmlab import generation as g, rawio
SPEC = {"bing": ("t68_base", True, True), "ding": ("t62_base", False, True), "wu": ("t68_base", True, False)}   # 核, 用第 4 节的光通量, 减眩光
F_FILM, FLOOR = .25, .1
for n, (b, flux, _) in SPEC.items():
    g.GENERATIONS[n] = g.GENERATIONS[b]
    for d in (g.METERING, g.HIGHLIGHT_RECON, g.MASK_PLACEMENT, g.RECON_COLOUR, g.APERTURE_RANGE, g.SCAN_SPATIAL, g.BW_PROFILES, g.STOPS_SIZE):
        if b in d: d[n] = d[b]
    if flux: g.HIGHLIGHT_RECON[n] = "measured_cond2"; g.STOPS_SIZE[n] = None


def job(a):
    gl, out, sid = a; import pair_compare as pc; from skimage.transform import resize
    _, flux, deglare = SPEC[os.environ["GENERATION"]]; Z = np.load(f"{gl}/safe_{sid}.npz"); L, F = Z["L"], Z["flux"][:, 1]; A = np.zeros(len(F)); A[Z["T1"][:, 0].astype(int)] = Z["T1"][:, 1]; cur = {}; ob, fl, ld = rawio._block_obs, rawio._cond2_flux, pc.load_digital
    def obs(Y, lab, k, sl, clip_frac, base, sat=None): cur.update(m=lab[sl] == k, sl=sl, shape=Y.shape); return ob(Y, lab, k, sl, clip_frac, base, sat=sat)
    def stops(cls, r_um, o, u):                                                # 该块覆盖的灯 → 平均亮度 (档, 相对截断)
        s = L.shape[1] / cur["shape"][1]; ys, xs = np.nonzero(cur["m"]); ys, xs = (((q + sl.start + .5) * s).astype(int).clip(0, n - 1) for q, sl, n in ((ys, cur["sl"][0], L.shape[0]), (xs, cur["sl"][1], L.shape[1]))); i = np.unique(L[ys, xs]); i = i[i > 0]; i = i[A[i] > 0]
        return float(np.log2(F[i].sum() / A[i].sum() + 1)) if len(i) else fl(cls, r_um, o, u)
    def load(p, n, *r, **k):
        q = ld(p, n, *r, **k); x = q[0]; v = np.maximum(resize(Z["g"].astype(float) @ Z["M"].T, (*x.shape[:2], 3), order=1, anti_aliasing=True), 0); return (np.maximum(x - (1 - F_FILM) * v, FLOOR * x), *q[1:])
    if flux: rawio._block_obs, rawio._cond2_flux = obs, stops
    if deglare: pc.load_digital = load
    try: return T.job((out, sid))
    finally: rawio._block_obs, rawio._cond2_flux, pc.load_digital = ob, fl, ld


if __name__ == "__main__":
    gl, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", "3")), maxtasksperchild=1) as p:
        for s in p.imap_unordered(job, [(gl, out, s) for s in sys.argv[3:]]): print("done", s, flush=True)
