"""T77 第 10 节: 用灯自己的颜色 (未过曝的边缘) 反推过曝灯的亮度; 用短曝光帧检验。只用数码, 半尺寸像素, 相机原始通道 ÷ 截断。
python3 ratio.py EPFL数码目录 通量目录"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, find_objects
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval/t68"), str(R0)]


def flux(raw, sat, L):
    """raw (H, W, 3) ÷ 截断; sat 同形逐通道过曝; L 过曝块编号 → F[块, 通道] 超出截断读数的光通量, info[块] = (颜色 3, 全饱和像素比例, 有无颜色)"""
    n = L.max() + 1; F, info = np.zeros((n, 3)), np.zeros((n, 5)); any_ = sat.any(-1)
    for j, sl in enumerate(find_objects(L), start=1):
        if sl is None: continue
        p = 14; q = tuple(slice(max(s.start - p, 0), s.stop + p) for s in sl); own = L[q] == j; a, s = raw[q], sat[q]; free = ~any_[q] & (L[q] == 0)
        near = binary_dilation(own, iterations=4) & free; far = binary_dilation(own, iterations=12) & ~binary_dilation(own, iterations=7) & free
        if near.sum() < 6 or far.sum() < 6: continue
        c = np.maximum(a[near].sum(0) - near.sum() * np.median(a[far], 0), 0); top = c.max()
        if top <= .02 * near.sum(): continue
        c = np.maximum(c / top, 1e-3); x, sx = a[own], s[own]; m = np.max(np.minimum(x, 1) / c, -1); F[j] = np.maximum(c * m.sum() - np.minimum(x, 1).sum(0), 0); info[j] = (*c, sx.all(-1).mean(), 1)
    return F, info


def main(D, FL):
    import bulb, brackets as br, cv2; g = np.load(f"{FL}/safe_R1-05-6.npz"); L = g["L"]; D = f"{D}/P1480"; a, sa = bulb.raw_half(D + "506.RW2"); a = a.astype(float); print("sat 形状", sa.shape); F, info = flux(a, sa, L); n = L.max() + 1; T = np.full((n, 3), np.nan); kn = np.zeros((n, 3), bool); h, w = L.shape
    for no, dv in ((505, 1), (508, 2), (507, 3)):
        b, sb = bulb.raw_half(f"{D}{no}.RW2"); b = b.astype(float); k = 2.0 ** dv; H, _ = br.warp_to(a, b, k); W = lambda q: cv2.warpPerspective(q.astype(np.float32), H, (w, h), flags=cv2.INTER_LINEAR, borderValue=np.nan); bw = W(b) * k; sw = np.nan_to_num(W(sb.astype(np.float32)), nan=1) > .02
        for j, sl in enumerate(find_objects(L), start=1):
            if sl is None: continue
            q = tuple(slice(max(s.start - 5, 0), s.stop + 5) for s in sl); own = L[q] == j; reg = binary_dilation(own, iterations=3) & ((L[q] == 0) | own); v = bw[q][reg]
            if not np.isfinite(v).all(): continue
            for c in range(3):
                if kn[j, c]: continue
                T[j, c] = v[:, c].sum() - np.minimum(a[q][reg], 1)[:, c].sum(); kn[j, c] = not sw[q][reg][:, c].any()
    A = np.bincount(L.ravel(), minlength=n).astype(float); r = np.arange(n); top = info[:, :3].argmax(-1); lum = lambda f: np.log2(np.maximum(f[r, top], 0) / np.maximum(A, 1) + 1); t, e, old = lum(T), lum(F), lum(g["flux"]); have = info[:, 4] > 0; ok = have & kn[r, top] & (r > 0)
    G = np.zeros((n, 3))
    for c in range(3): z = g[f"T{c}"]; G[z[:, 0].astype(int), c] = z[:, 3] * z[:, 4]
    gl = lum(np.nan_to_num(G)); rg = info[:, 0] / np.maximum(info[:, 1], 1e-3); print("块", n - 1, "有颜色", int(have.sum()), "有真值", int(ok.sum())); err = lambda x, m: f"n {int(m.sum())} 中位绝对误差 {np.median(np.abs(x - t)[m]):.2f} 中位偏差 {np.median((x - t)[m]):+.2f}" if m.any() else "无"
    for nm, m in (("全部", ok), ("红绿比 ≥ 3", ok & (rg >= 3)), ("真值 ≥ 1 档", ok & (t >= 1)), ("全饱和像素 < 5%", ok & (info[:, 3] < .05)), ("≥ 50%", ok & (info[:, 3] >= .5))): print(f"{nm}: 色比 {err(e, m)} | 眩光+条件分布 {err(old, m)}")
    z = L[478:499, 575:596]; j = np.bincount(z[z > 0]).argmax(); print("信标 块", j, "面积", A[j], "颜色", info[j].round(3), "真值是否已知", kn[j], "\n  真值/下限 档", t[j].round(2), T[j].round(0), "\n  色比", e[j].round(2), F[j].round(0), "\n  眩光直接测", gl[j].round(2), G[j].round(0), "\n  现用", old[j].round(2), g["flux"][j].round(0)); return


if __name__ == "__main__": main(*sys.argv[1:3])
