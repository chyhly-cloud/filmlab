"""T77 第 6 节: 强光晕 + 实测灯亮度。输出 <帧>_{0..3}.png = 甲C 甲D 乙C 乙D。FILMLAB_DATA=… python3 combo.py 通量目录 输出目录 长边 帧…"""
import os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE.parent / "t73"), str(HERE)]
V = (("甲", .146), ("甲", .230), ("乙", .146), ("乙", .230)); NOW = .094


def job(a):
    fl, out, size, sid, i = a; import photo as P; from filmlab import generation as g, rawio; from filmlab.engine import Engine, Params; from PIL import Image
    n = "t77"; g.GENERATIONS[n] = g.GENERATIONS["t62_base"]
    for d in (g.METERING, g.HIGHLIGHT_RECON, g.MASK_PLACEMENT, g.RECON_COLOUR, g.APERTURE_RANGE, g.SCAN_SPATIAL, g.BW_PROFILES, g.STOPS_SIZE):
        if "t62_base" in d: d[n] = d["t62_base"]
    g.HIGHLIGHT_RECON[n] = "measured_cond2"; g.STOPS_SIZE[n] = None; g.use(n); kind, e0 = V[i]
    if kind == "乙":                                                                 # 同 t69/render.py: 该块覆盖的灯 → 平均亮度 (档, 相对截断)
        Z = np.load(f"{fl}/safe_{sid}.npz"); L, F = Z["L"], Z["flux"][:, 1]; A = np.zeros(len(F)); A[Z["T1"][:, 0].astype(int)] = Z["T1"][:, 1]; cur = {}; ob, f0 = rawio._block_obs, rawio._cond2_flux
        def obs(Y, lab, k, sl, clip_frac, base, sat=None): cur.update(m=lab[sl] == k, sl=sl, shape=Y.shape); return ob(Y, lab, k, sl, clip_frac, base, sat=sat)
        def stops(cls, r_um, o, u):
            s = L.shape[1] / cur["shape"][1]; ys, xs = np.nonzero(cur["m"]); ys, xs = (((q + sl.start + .5) * s).astype(int).clip(0, m - 1) for q, sl, m in ((ys, cur["sl"][0], L.shape[0]), (xs, cur["sl"][1], L.shape[1]))); j = np.unique(L[ys, xs]); j = j[(j > 0) & (A[j] > 0)]
            return float(np.log2(F[j].sum() / A[j].sum() + 1)) if len(j) else f0(cls, r_um, o, u)
        rawio._block_obs, rawio._cond2_flux = obs, stops
    m, kw, _ = P.setup(sid, size); k = e0 / NOW
    class E(Engine):
        @property
        def _back_reflect(self): return super()._back_reflect * k
    e = E(Params(**kw)); Image.fromarray(P.srgb(e.scan(e.develop_negative(m)))).save(f"{out}/{sid}_{i}.png"); return a


if __name__ == "__main__":
    import multiprocessing as mp; fl, out, size, S = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]; os.makedirs(out, exist_ok=True)
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p: print(len(list(p.imap_unordered(job, [(fl, out, size, s, i) for s in S for i in range(4)]))), "完成")
