"""T77 第 5 节: levels.py 的四档成片与真实扫描逐盏比。FILMLAB_DATA=… python3 score_levels.py 成片目录 存档目录(t62_base) 通量目录
真灯 = 眩光各向同性的亮灯 (T68: 直径 ≥ 160 µm, 扇区四分位差 ≤ 1.5 档, 只用数码数据判断); 其余过曝块 = 窗、灯箱、亮面、小光点。"""
import glob, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label
sys.path.insert(0, str(Path(__file__).resolve().parent)); import judge as J                                                     # noqa: E402

lin = lambda f: (lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4))(np.asarray(Image.open(f).convert("RGB"), float) / 255)
if __name__ == "__main__":
    lv, tr, fl = sys.argv[1:4]; NL = len(glob.glob(f"{lv}/R1-00-1_[0-9].png")); T = {}; G = {}
    for s in J.JUDGE + J.REPORT:
        z = np.load(glob.glob(f"{tr}/{s}_*.npz")[0]); core, px = z["core"], float(z["px_um"]); R = J.reals(s, z)["新配准, 不加有效区"]; F = np.load(f"{fl}/safe_{s}.npz"); L, t = F["L"], F["T1"]
        an = np.log2(np.maximum(t[:, 6], 1e-3) / np.maximum(t[:, 5], 1e-3)); good = t[np.isfinite(t[:, 4]) & (an <= 1.5) & (t[:, 2] >= 160), 0].astype(int); lab, n = label(core, np.ones((3, 3))); dist, ix = distance_transform_edt(~core, return_indices=True); own = lab[ix[0], ix[1]]; dist = dist * px; sy, sx = L.shape[0] / core.shape[0], L.shape[1] / core.shape[1]
        O = [lin(f"{lv}/{s}_{i}.png") for i in range(NL)]; assert O[0].shape == R.shape, (O[0].shape, R.shape)
        for i, o in enumerate(O): T.setdefault(i, {})[s] = J.one(R, o, core, px)
        for k in range(1, n + 1):
            y, x = np.where(lab == k); ids = L[np.clip((y * sy).astype(int), 0, L.shape[0] - 1), np.clip((x * sx).astype(int), 0, L.shape[1] - 1)]; real = np.isin(ids[ids > 0], good).mean() > .5 if (ids > 0).any() else False; D = 2 * np.sqrt(len(y) * px * px / np.pi)
            y0, y1, x0, x1 = max(y.min() - 24, 0), y.max() + 25, max(x.min() - 24, 0), x.max() + 25; w = own[y0:y1, x0:x1] == k; d = dist[y0:y1, x0:x1]; q = w & (d >= 60) & (d < 250) & np.isfinite(R[y0:y1, x0:x1]).all(-1)
            if q.sum() < 12: continue
            ex = lambda a: float(np.median(a[y0:y1, x0:x1][q][:, 0] - a[y0:y1, x0:x1][q][:, 1])); G.setdefault("真灯" if real else ("窗 / 亮面 ≥160 µm" if D >= 160 else "小光点 <160 µm"), []).append((s, ex(R), *[ex(o) for o in O]))
    print("档位 A .039 / B .094 / C .146 / D .230")
    for lb, S in (("判定 6 帧", J.JUDGE), ("去掉晃动失焦 4 帧", J.CLEAN), ("只报告 2 帧", J.REPORT)):
        for i in range(NL): a, b, c, e, f, _ = J.summary(T[i], S); print(f"{lb:12s} {'ABCD'[i]} 小灯外圈 {a:.2f} 小灯红圈 {b:.3f} 大灯 {c:.2f} | 全图 {e:.2f} 灯旁 {f:.2f}")
    print("\n离灯 60–250 µm 的偏红 (线性 R − G), 逐盏中位: 真片 | A B C D | 各档 |模型 − 真片| 的中位")
    for k, v in G.items():
        for lb, S in (("判定 6 帧", J.JUDGE), ("4 帧", J.CLEAN)):
            a = np.array([r[1:] for r in v if r[0] in S]); print(f"{k:16s} {lb} n={len(a):3d} | {np.median(a[:, 0]):+.3f} | {np.median(a[:, 1:], 0).round(3).tolist()} | {np.median(np.abs(a[:, 1:] - a[:, :1]), 0).round(3).tolist()} | 最接近的档 占比 {np.bincount(np.abs(a[:, 1:] - a[:, :1]).argmin(1), minlength=NL).tolist()}")
        if k == "真灯": print("   逐盏", [(r[0], *np.round(r[1:], 2).tolist()) for r in v])
