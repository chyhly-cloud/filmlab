"""T69 第 4 节: 保守的数码眩光场 (只用数码数据)。A_c·r^-2 ⊗ [未过曝画面 (截断到 1) + 过曝块的光通量]。
过曝块的光通量: 直径 ≥ 160 µm、扇区四分位差 ≤ 1.5 档的灯用眩光测得值; 其余取 T39 实测条件分布, 且不超过眩光给的上限。
FILMLAB_DATA=… python3 safe_field.py EPFL目录 输出目录 [帧 …]      → safe_<帧>.npz: g 眩光 (相机原始三通道, 半尺寸), flux 每块每通道的光通量, L, M, raw"""
import sys
from pathlib import Path
import numpy as np
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval/t68"), str(R0 / "tools/eval"), str(R0)]


def job(a_):
    d, out, sid = a_; import bulb, lampflux as lf; from scipy.ndimage import binary_dilation, uniform_filter; from filmlab import generation, rawio
    generation.use("t62_base"); p = f"{d}/digital/P1480{lf.RAWS[sid]}.RW2"; a, s = bulb.raw_half(p); first = lambda q: (q[0] if isinstance(q, tuple) else q).astype(float); load = lambda **k: first(rawio.load_raw(p, max_size=4000, denoise_raw=False, **k))
    clip, rec = load(highlights="clip"), load(seed=0); rawio.HIGHLIGHT_RECON, rawio.STOPS_SIZE = "measured_cond2", None; r39 = load(seed=0); generation.use("t62_base")
    ok = ~s.any(-1) & (a.max(-1) > .02) & (a.max(-1) < .3); M = np.linalg.lstsq(a[ok], clip[ok], rcond=None)[0].T; Mi = np.linalg.inv(M).T; ex, e39 = np.maximum((rec - clip) @ Mi, 0), np.maximum((r39 - clip) @ Mi, 0); sat = s.any(-1); near = binary_dilation(sat); g, F, TT = np.zeros(a.shape), None, {}
    for c in range(3):
        e = np.where(near, ex[..., c], 0) + 1e-9 * sat; S = lf.Scene(e, sat, c); K = lf.field(np.minimum(a[..., c], 1), c); o, _ = S.solve(S.sample(uniform_filter(a[..., c], 5)), S.sample(K)); T = S.table(o); n = S.L.max() + 1; f39 = np.bincount(S.L.ravel(), np.where(near, e39[..., c], 0).ravel(), minlength=n); fx = f39.copy()
        an = np.log2(np.maximum(T[:, 6], 1e-3) / np.maximum(T[:, 5], 1e-3)); good = np.isfinite(T[:, 4]) & (an <= 1.5) & (T[:, 2] >= 160); j = T[:, 0].astype(int); fx[j] = np.where(good, T[:, 3] * T[:, 4], np.where(np.isfinite(T[:, 8]), np.minimum(f39[j], T[:, 3] * T[:, 8]), f39[j]))
        phi = np.bincount(S.L.ravel(), e.ravel(), minlength=n); g[..., c] = K + lf.field(e * (fx / np.maximum(phi, 1e-12))[S.L] * (S.L > 0), c); F = np.zeros((n, 3)) if F is None else F; F[:, c] = fx; TT[f"T{c}"] = T
    np.savez_compressed(f"{out}/safe_{sid}.npz", g=g.astype(np.float32), raw=a.astype(np.float32), L=S.L.astype(np.int32), M=M, flux=F, **TT); return sid


if __name__ == "__main__":
    import multiprocessing as mp, lampflux as lf
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for s in p.imap(job, [(*sys.argv[1:3], s) for s in (sys.argv[3:] or lf.RAWS)]): print("done", s, flush=True)
