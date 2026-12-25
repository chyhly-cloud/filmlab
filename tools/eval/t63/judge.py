"""T63 判据 5: python3 judge.py 基准存档 候选存档 (t32_epfl_trace.py 的输出, 候选用 CAMERA=1)。
每帧: 5×5 平滑后逐像素 ΔE00 的平均 (画内、非灯芯); 24 px 格子的彩度比 (模型 C* / 真实 C*), 色相按真实扫描分组, 只取真实 C* > 12 的格子。"""
import glob, sys, warnings
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval"), str(R0)]
import colour, oracle_timing as ot
HUES = [("红", 345, 50), ("黄", 50, 110), ("绿", 110, 165), ("青", 165, 235), ("蓝", 235, 300), ("品红", 300, 345)]


def frame(f):
    z = np.load(f); sm = lambda a: np.stack([uniform_filter(np.nan_to_num(a[..., c].astype(float)), 5) for c in range(3)], -1)
    ok = (uniform_filter(np.isfinite(z["real"]).all(-1).astype(float), 5) > .999) & ~z["core"]; m, r = (ot.lab_lin(sm(z[k])) for k in ("out", "real"))
    C = 24; cells = [(np.median(m[y:y + C, x:x + C].reshape(-1, 3), 0), np.median(r[y:y + C, x:x + C].reshape(-1, 3), 0))
                     for y in range(0, ok.shape[0] - C + 1, C) for x in range(0, ok.shape[1] - C + 1, C) if ok[y:y + C, x:x + C].mean() > .95]
    return float(np.mean(colour.delta_E(m[ok], r[ok], method="CIE 2000"))), np.array(cells)


if __name__ == "__main__":
    A, B = ({Path(f).name.split("_")[0]: frame(f) for f in sorted(glob.glob(f"{d}/*.npz"))} for d in sys.argv[1:3]); ids = [s for s in A if s in B]
    for s in ids: print(f"{s:9s} ΔE {A[s][0]:6.2f} → {B[s][0]:6.2f}  {B[s][0] - A[s][0]:+.2f}")
    d = np.array([B[s][0] - A[s][0] for s in ids]); print(f"{len(ids)} 帧平均 {np.mean([A[s][0] for s in ids]):.3f} → {np.mean([B[s][0] for s in ids]):.3f} ({d.mean():+.3f}), 最差单帧 {d.max():+.2f}, 改善 {(d < 0).sum()} 帧")
    for n, a, b in HUES:
        q = [[], []]
        for s in ids:
            for i, X in enumerate((A, B)):
                c = X[s][1]; m, r = c[:, 0], c[:, 1]; h = np.degrees(np.arctan2(r[:, 2], r[:, 1])) % 360; Cr = np.hypot(r[:, 1], r[:, 2])
                k = (Cr > 12) & ((h >= a) & (h < b) if a < b else (h >= a) | (h < b))
                if k.sum() >= 8:
                    dh = np.degrees(np.arctan2(m[k, 2], m[k, 1])) - h[k]; q[i].append([np.median(np.hypot(m[k, 1], m[k, 2]) / Cr[k]), np.median(np.hypot(*(m[k, 1:] - r[k, 1:]).T)), np.median((dh + 180) % 360 - 180)])
        if q[0]: u, v = (np.mean(x, 0) for x in q); print(f"{n} {len(q[0]):2d} 帧  彩度比 {u[0]:.2f} → {v[0]:.2f}   ab 距离 {u[1]:.1f} → {v[1]:.1f}   色相差 {u[2]:+.0f}° → {v[2]:+.0f}°")
