"""T77 第 6 节: 强光晕 + 实测灯亮度。输出 <帧>_{0..3}.png = 甲C 甲D 乙C 乙D。FILMLAB_DATA=… python3 combo.py 通量目录 输出目录 长边 帧…"""
import os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent), str(HERE.parent / "t73"), str(HERE)]
V = (("甲", .146), ("甲", .230), ("乙", .146), ("乙", .230)) if not (os.environ.get("RGB") or os.environ.get("RED")) else (("戊", .146), ("戊", .230)) if os.environ.get("RED") else (("丁", .146), ("丁", .230)); NOW = .094          # RGB=1: 第 8 节, 三通道各用实测; RED=1: 第 11 节, 红色光源按发光光谱; RED=2: 第 13 节, 只限平均亮度 > 截断 + 1 档的



def measured_rgb(Z, f0, only=None):
    """过曝块: 各通道平均 = 截断读数 + 实测通量 ÷ 面积 (相机原始通道), 经 M 换到工作空间; 块内分布沿用原来的穹顶"""
    from scipy import ndimage
    L, F, raw, M = Z["L"], Z["flux"], Z["raw"], Z["M"].astype(float); n = L.max() + 1; A = np.bincount(L.ravel(), minlength=n); C = np.stack([np.bincount(L.ravel(), np.minimum(raw[..., c], 1).ravel(), n) for c in range(3)], -1); Y = np.array([.2126, .7152, .0722])
    def f(rgb, clip_frac, rng, *a, **kw):
        out = f0(rgb, clip_frac, rng, *a, **kw); lab, k = ndimage.label(ndimage.binary_dilation(clip_frac > .25)); sy, sx = L.shape[0] / rgb.shape[0], L.shape[1] / rgb.shape[1]
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            b = lab[sl] == i; ys, xs = np.nonzero(b); w = np.clip(clip_frac[sl][b], 0, 1).astype(float)
            ids = np.unique(L[np.clip(((ys + sl[0].start + .5) * sy).astype(int), 0, L.shape[0] - 1), np.clip(((xs + sl[1].start + .5) * sx).astype(int), 0, L.shape[1] - 1)]); ids = ids[ids > 0]
            if only is not None: ids = np.array([j for j in ids if j in only], int)
            if not len(ids) or w.sum() <= 0: continue
            c = M @ (C[ids].sum(0) / A[ids].sum()); d = M @ (F[ids].sum(0) / A[ids].sum()); r = rgb[sl][b].astype(float); m = (w[:, None] * r).sum(0) / w.sum(); s = (m @ Y) / max(c @ Y, 1e-9); q = ndimage.distance_transform_edt(np.pad(b, 1))[1:-1, 1:-1][b]; q = q / q.max(); q = q * w.sum() / (w * q).sum()
            out[sl][b] = r + w[:, None] * q[:, None] * (d * s)[None]
        return out
    return f


def red_lamps(Z):
    """第 11.1 节: 红色光源 {块: (G/R, B/R)} 与它们的光通量 (红通道眩光直接测得, 绿蓝按灯的颜色)"""
    from scipy.ndimage import binary_dilation, find_objects
    L, a, F, T = Z["L"], Z["raw"], Z["flux"].copy(), Z["T0"]; R = {}; row = {int(t[0]): t for t in T}; ok = lambda t: np.isfinite(t[4]) and np.log2(max(t[6], 1e-3) / max(t[5], 1e-3)) <= 1.5
    for j, sl in enumerate(find_objects(L), start=1):
        if sl is None: continue
        q = tuple(slice(max(s.start - 14, 0), s.stop + 14) for s in sl); own = L[q] == j; free = (a[q].max(-1) < .99) & (L[q] == 0); near = binary_dilation(own, iterations=4) & free; far = binary_dilation(own, iterations=12) & ~binary_dilation(own, iterations=7) & free
        if near.sum() < 6 or far.sum() < 6: continue
        c = (a[q][near] - np.median(a[q][far], 0)).sum(0)
        if c[0] <= .02 * near.sum() or c[1] > .37 * c[0] or c[2] > c[0]: continue
        R[j] = (max(c[1] / c[0], 1e-3), max(c[2] / c[0], 1e-3)); t = row.get(j); f = t[3] * t[4] if t is not None and ok(t) else F[j, 0]; A = int(own.sum())
        if os.environ.get("RED") == "2" and not (t is not None and ok(t) and np.log2(1 + f / A) > 1): del R[j]; continue          # 第 13 节: 只认不可能是反射的
        s = np.minimum(a[q][own], 1).sum(0); tot = f + s[0]; F[j] = [f, tot * R[j][0] - s[1], tot * R[j][1] - s[2]]
    return R, F


def emissive(e, L, reds, log=None):
    """红色光源的像素: 三层直接曝光与光晕源 = 相机红通道 × 发光光谱直接积分 (两族光谱几何平均)"""
    import rawpy, types; from filmlab import film, lights, spectral; from scipy.ndimage import binary_dilation
    cam, st = e.p.camera, e.e.stock; wl = np.arange(380, 781, 5.); D = spectral.illuminant("D65"); sn = cam.sensitivity / (D @ cam.sensitivity); kk = 1 / (lights.camera_rgb(D) @ np.array([.2126, .7152, .0722])); sens = 10. ** st.log_sensitivity; T, direct, back = film.emulsion_stack(st, e.v.layer_absorbance, e.v.yellow_filter)
    fam = [[np.exp(-.5 * ((wl - c) / 8.5) ** 2) for c in range(605, 691, 5)], [lights._blackbody(2700) / (1 + np.exp(-(wl - c) / 5)) for c in range(570, 641, 5)]]; wb = WB; Lw = lights.classes()[1].members[0][1]; unit = (Lw @ sens) / (Lw @ direct); W = T[:, None] * back * e.v.diffuse_fraction * e._back_reflect * unit[None]; tab = {}
    for j, (g, b) in reds.items():
        o = []
        for f in fam:
            S = min(f, key=lambda S: (lambda r: np.log(r[1] / r[0] / wb[1] * wb[0] / g) ** 2 + np.log(max(r[2], 1e-9) / r[0] / wb[2] * wb[0] / b) ** 2)(S @ sn)); r = (S @ sn)[0]; o.append(np.r_[S @ sens, S @ W] / r * kk)
        tab[j] = np.exp(np.mean(np.log(np.maximum(o, 1e-12)), 0))
    f0 = e._expose_mixed
    def g_(self, rgb):
        H, src = f0(rgb); h, w = rgb.shape[:2]; s = L.shape[1] / w; yy, xx = ((np.arange(h) + .5) * s).astype(int).clip(0, L.shape[0] - 1), ((np.arange(w) + .5) * s).astype(int).clip(0, L.shape[1] - 1); Ls = L[yy][:, xx]; R = np.maximum((np.asarray(rgb, float) @ cam.to_cam.T)[..., 0], 0)
        for j, t in tab.items():
            m = binary_dilation(Ls == j); 
            if not m.any(): m = np.zeros_like(m); ys, xs = np.nonzero(L == j); m[int(ys.mean() / s), int(xs.mean() / s)] = True
            if log: print(log, "红灯", j, "µm", int(2 * np.sqrt((L == j).sum() / np.pi) * 36000 / L.shape[1]), "G/R B/R", np.round(reds[j], 3), "光晕源 ×", round(float((R[m] * t[3]).sum() / max(src[m][:, 0].sum(), 1e-9)), 2), flush=True)
            H[m] = R[m][:, None] * t[:3]; src[m] = R[m][:, None] * t[3:]
        return np.clip(H, 1e-9, None), src
    e._expose_mixed = types.MethodType(g_, e)


WB = np.array([2.6137571, .9271876, 1.2266010])                                   # G81 日光白平衡 (rawpy daylight_whitebalance)


def job(a):
    fl, out, size, sid, i = a; import photo as P; from filmlab import generation as g, rawio; from filmlab.engine import Engine, Params; from PIL import Image
    n = "t77"; g.GENERATIONS[n] = g.GENERATIONS["t62_base"]
    for d in (g.METERING, g.HIGHLIGHT_RECON, g.MASK_PLACEMENT, g.RECON_COLOUR, g.APERTURE_RANGE, g.SCAN_SPATIAL, g.BW_PROFILES, g.STOPS_SIZE):
        if "t62_base" in d: d[n] = d["t62_base"]
    g.HIGHLIGHT_RECON[n] = "measured_cond2"; g.STOPS_SIZE[n] = None; g.use(n); kind, e0 = V[i]
    if kind in ("乙", "戊"):                                                                 # 同 t69/render.py: 该块覆盖的灯 → 平均亮度 (档, 相对截断)
        Z = np.load(f"{fl}/safe_{sid}.npz"); L, F = Z["L"], Z["flux"][:, 1]; A = np.zeros(len(F)); A[Z["T1"][:, 0].astype(int)] = Z["T1"][:, 1]; cur = {}; ob, f0 = rawio._block_obs, rawio._cond2_flux
        def obs(Y, lab, k, sl, clip_frac, base, sat=None): cur.update(m=lab[sl] == k, sl=sl, shape=Y.shape); return ob(Y, lab, k, sl, clip_frac, base, sat=sat)
        def stops(cls, r_um, o, u):
            s = L.shape[1] / cur["shape"][1]; ys, xs = np.nonzero(cur["m"]); ys, xs = (((q + sl.start + .5) * s).astype(int).clip(0, m - 1) for q, sl, m in ((ys, cur["sl"][0], L.shape[0]), (xs, cur["sl"][1], L.shape[1]))); j = np.unique(L[ys, xs]); j = j[(j > 0) & (A[j] > 0)]
            return float(np.log2(F[j].sum() / A[j].sum() + 1)) if len(j) else f0(cls, r_um, o, u)
        rawio._block_obs, rawio._cond2_flux = obs, stops
    if kind == "丁": rawio.reconstruct_highlights = measured_rgb(np.load(f"{fl}/safe_{sid}.npz"), rawio.reconstruct_highlights)
    if kind == "戊": Z = np.load(f"{fl}/safe_{sid}.npz"); reds = red_lamps(Z); rawio.reconstruct_highlights = measured_rgb({**{q: Z[q] for q in ("L", "raw", "M")}, "flux": reds[1]}, rawio.reconstruct_highlights, reds[0])
    m, kw, _ = P.setup(sid, size); k = e0 / NOW
    class E(Engine):
        @property
        def _back_reflect(self): return super()._back_reflect * k
    e = E(Params(**kw))
    if kind == "戊": emissive(e, Z["L"], reds[0], i == 0 and sid)
    Image.fromarray(P.srgb(e.scan(e.develop_negative(m)))).save(f"{out}/{sid}_{i}.png"); return a


if __name__ == "__main__":
    import multiprocessing as mp; fl, out, size, S = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]; os.makedirs(out, exist_ok=True)
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p: print(len(list(p.imap_unordered(job, [(fl, out, size, s, i) for s in S for i in range(len(V))]))), "完成")
