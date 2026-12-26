"""T59 (诊断): 灯旁光晕按灯的大小分组, 模型 (t46_base) 与真实扫描。输入 = t32_epfl_trace.py 存档 (数码几何)。
每块灯芯: 环带 [r0, r1) 内线性 RGB 的中位减去远背景 (450–700 µm) → R 增量与 G 增量; 只用环带里最近灯芯就是本灯的像素。
用法: python3 small_lamps.py 存档目录 场景…"""
import sys, glob
import numpy as np
from scipy.ndimage import label, distance_transform_edt
RINGS = [(30, 80), (80, 130), (130, 200), (200, 300)]; SIZES = [(0, 40), (40, 80), (80, 160), (160, 1e9)]
acc = {}
for sid in sys.argv[2:]:
    z = np.load(glob.glob(f"{sys.argv[1]}/{sid}_*.npz")[0]); px = float(z["px_um"]); core = z["core"]
    real, out = z["real"], z["out"]
    lab, n = label(core, np.ones((3, 3))); dist, idx = distance_transform_edt(~core, return_indices=True)
    own = lab[idx[0], idx[1]]; dist = dist * px; area = np.bincount(lab.ravel(), minlength=n + 1)
    order = np.argsort(own.ravel()); so = own.ravel()[order]; st = np.searchsorted(so, np.arange(n + 2))
    rr, oo, dd = real.reshape(-1, 3)[order], out.reshape(-1, 3)[order], dist.ravel()[order]
    for k in range(1, n + 1):
        s = slice(st[k], st[k + 1]); r, o, d = rr[s], oo[s], dd[s]; ok = np.isfinite(r).all(-1); r, o, d = r[ok], o[ok], d[ok]
        far = (d > 450) & (d < 700)
        if far.sum() < 40: continue
        b = [np.median(a[far], 0) for a in (r, o)]
        if max(x.max() for x in b) > 0.25: continue
        D = 2 * np.sqrt(area[k] * px * px / np.pi); g = next(i for i, (a, c) in enumerate(SIZES) if a <= D < c)
        v = []
        for a, c in RINGS:
            m = (d >= a) & (d < c)
            v.append([np.median(r[m], 0) - b[0], np.median(o[m], 0) - b[1]] if m.sum() >= 4 else np.full((2, 3), np.nan))
        acc.setdefault((sid, g), []).append(v); acc.setdefault(("全部", g), []).append(v)
for (sid, g), v in sorted(acc.items()):
    v = np.array(v, float)                                      # 灯 × 环 × (真实, 模型) × RGB
    if len(v) < 5: continue
    q = np.nanmedian(v, 0); f = lambda a: " ".join(f"{x:+.3f}" for x in a)
    print(f"{sid:8s} 直径 {SIZES[g][0]}–{SIZES[g][1]} µm n={len(v):4d} | R−背景 真实 {f(q[:,0,0])}  模型 {f(q[:,1,0])} | G 真实 {f(q[:,0,1])}  模型 {f(q[:,1,1])}")
