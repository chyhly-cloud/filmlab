"""T76 第 3 节: 正向算晃动给灯旁的光带来多少变化 (不用反卷积)。灯 = 均匀椭圆, 镜头 = 小高斯 + A/r² 眩光 (T68: 1.43e-3), 半分辨率 15.6 µm / px。
    python3 tools/eval/t76/forward.py 输出.npz(shake.py)"""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.signal import fftconvolve
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shake as S                                                                                                              # noqa: E402

N, UM = 160, 15.625; yy, xx = np.mgrid[-N:N + 1, -N:N + 1]; r = np.hypot(yy, xx)
if __name__ == "__main__":
    a, b = S.path_at(np.load(sys.argv[1])["traj"], 1131, 219, (866, 1152)); K = S.spots(a, b, .3, 14); K /= K.sum(); glare = np.where(r > 0, 1.43e-3 / np.maximum(r, 1) ** 2, 0); G = np.exp(-.5 * (r / .67) ** 2); P = G / G.sum() * (1 - glare.sum()) + glare
    for stops in (2, 4, 6):                                                                      # 灯比饱和值亮多少档
        L = 2.0 ** stops * (((yy / 23.5) ** 2 + (xx / 10.5) ** 2) <= 1); q0 = fftconvolve(L, P, mode="same"); q1 = fftconvolve(q0, K, mode="same"); c0, c1 = q0 >= 1, q1 >= 1; d0, d1 = edt(~c0) * UM, edt(~c1) * UM; o = []
        for u, v in ((90, 160), (160, 240), (240, 340)):
            m0, m1 = (d0 >= u) & (d0 < v), (d1 >= u) & (d1 < v); side = np.abs(yy) < 12; o.append("%g–%g µm: %.3f → %.3f (×%.2f; 只看左右两侧 ×%.2f)" % (u, v, q0[m0].mean(), q1[m1].mean(), q1[m1].mean() / q0[m0].mean(), q1[m1 & side].mean() / q0[m0 & side].mean()))
        print(f"灯 +{stops} 档 | 饱和宽 × 高 {np.ptp(np.where(c0.any(0))[0]) + 1}×{np.ptp(np.where(c0.any(1))[0]) + 1} → {np.ptp(np.where(c1.any(0))[0]) + 1}×{np.ptp(np.where(c1.any(1))[0]) + 1} px |", " | ".join(o))
