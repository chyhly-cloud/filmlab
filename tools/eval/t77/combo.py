"""T77 第 6 节: 强光晕 + 实测灯亮度。输出 <帧>_{0..3}.png = 甲C 甲D 乙C 乙D。FILMLAB_DATA=… python3 combo.py 通量目录 输出目录 长边 帧…"""
import os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE.parent / "t73"), str(HERE)]
V = (("甲", .146), ("甲", .230), ("乙", .146), ("乙", .230)) if not os.environ.get("RGB") else (("丁", .146), ("丁", .230)); NOW = .094          # RGB=1: 第 8 节, 三通道各用实测



def measured_rgb(Z, f0):
    """过曝块: 各通道平均 = 截断读数 + 实测通量 ÷ 面积 (相机原始通道), 经 M 换到工作空间; 块内分布沿用原来的穹顶"""
    from scipy import ndimage
    L, F, raw, M = Z["L"], Z["flux"], Z["raw"], Z["M"].astype(float); n = L.max() + 1; A = np.bincount(L.ravel(), minlength=n); C = np.stack([np.bincount(L.ravel(), np.minimum(raw[..., c], 1).ravel(), n) for c in range(3)], -1); Y = np.array([.2126, .7152, .0722])
    def f(rgb, clip_frac, rng, *a, **kw):
        out = f0(rgb, clip_frac, rng, *a, **kw); lab, k = ndimage.label(ndimage.binary_dilation(clip_frac > .25)); sy, sx = L.shape[0] / rgb.shape[0], L.shape[1] / rgb.shape[1]
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            b = lab[sl] == i; ys, xs = np.nonzero(b); w = np.clip(clip_frac[sl][b], 0, 1).astype(float)
            ids = np.unique(L[np.clip(((ys + sl[0].start + .5) * sy).astype(int), 0, L.shape[0] - 1), np.clip(((xs + sl[1].start + .5) * sx).astype(int), 0, L.shape[1] - 1)]); ids = ids[ids > 0]
            if not len(ids) or w.sum() <= 0: continue
            c = M @ (C[ids].sum(0) / A[ids].sum()); d = M @ (F[ids].sum(0) / A[ids].sum()); r = rgb[sl][b].astype(float); m = (w[:, None] * r).sum(0) / w.sum(); s = (m @ Y) / max(c @ Y, 1e-9); q = ndimage.distance_transform_edt(np.pad(b, 1))[1:-1, 1:-1][b]; q = q / q.max(); q = q * w.sum() / (w * q).sum()
            out[sl][b] = r + w[:, None] * q[:, None] * (d * s)[None]
        return out
    return f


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
    if kind == "丁": rawio.reconstruct_highlights = measured_rgb(np.load(f"{fl}/safe_{sid}.npz"), rawio.reconstruct_highlights)
    m, kw, _ = P.setup(sid, size); k = e0 / NOW
    class E(Engine):
        @property
        def _back_reflect(self): return super()._back_reflect * k
    e = E(Params(**kw)); Image.fromarray(P.srgb(e.scan(e.develop_negative(m)))).save(f"{out}/{sid}_{i}.png"); return a


if __name__ == "__main__":
    import multiprocessing as mp; fl, out, size, S = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]; os.makedirs(out, exist_ok=True)
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p: print(len(list(p.imap_unordered(job, [(fl, out, size, s, i) for s in S for i in range(len(V))]))), "完成")
