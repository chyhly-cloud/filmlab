"""T63: 对 LibRaw 表中全部三通道机型的矩阵做推算, 看修正量是否落在实测相机的范围内。python3 robust.py colordata.cpp"""
import re, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from filmlab import camera, lights, spectral

t = re.sub(r"//[^\n]*", "", open(sys.argv[1]).read()); known, mats = camera._prior(); T = lights.training_reflectances()
tab = [(f"{m} {n}", np.array([int(x) for x in re.findall(r"-?\d+", v)][:9], float)) for m, n, v in re.findall(r'LIBRAW_CAMERAMAKER_(\w+)\s*,\s*"([^"]*)"\s*,\s*-?\w+\s*,\s*-?\w+\s*,\s*\{([^}]*)\}', t) if len(re.findall(r"-?\d+", v)) == 9]
Ls = [(c.key, L) for c in lights.classes() if c.key != "daylight" for _, L in c.members[:2]]


def change(N, s):
    """各人造光下 libraw 线性 sRGB 被修正的量: |Δlog10 亮度色度| 的 95 分位 (合成反射率, 该相机自己的响应)。"""
    cam = camera.Camera("", N, s); out = []
    for _, L in Ls:
        rgb = (T * L @ s) / (spectral.illuminant("D65") @ s) @ np.linalg.inv(N).T; k = rgb.min(1) > .02 * rgb.max(1); a, b = rgb[k], cam.observe(rgb[k], L)
        out.append(np.quantile(np.abs(np.log10(np.maximum(b, 1e-6) / a) - np.log10(np.maximum(b, 1e-6) / a).mean(1, keepdims=True)).max(1), .95))
    return max(out)


ref = np.array([change(mats[k], known[k]) for k in mats]); P = np.stack([m[:, :2].ravel() for m in mats.values()]); C = np.linalg.inv(np.cov(P.T)); mu = P.mean(0); maha = lambda N: float(np.sqrt((N[:, :2].ravel() - mu) @ C @ (N[:, :2].ravel() - mu)))
rm = np.array([maha(m) for m in mats.values()]); print(f"实测 {len(ref)} 台: 修正量 中位 {np.median(ref):.3f} 最大 {ref.max():.3f}; 矩阵离群距离 中位 {np.median(rm):.1f} 最大 {rm.max():.1f}")
r = []
for n, m in tab:
    N = camera.raw_to_cam(m.reshape(3, 3))
    if N is None: r.append((np.inf, np.inf, n)); continue
    s = camera.infer(N, known, mats); r.append((change(N, s), maha(N), n))
v = np.array([(a, b) for a, b, _ in r]); f = np.isfinite(v[:, 0]); print(f"全表 {len(r)} 台, 矩阵不可用 {(~f).sum()}; 修正量 中位 {np.median(v[f, 0]):.3f} 95% {np.quantile(v[f, 0], .95):.3f} 最大 {v[f, 0].max():.3f}; 超过实测最大值的 {(v[f, 0] > ref.max()).sum()} 台; 离群距离超过实测最大的 {(v[f, 1] > rm.max()).sum()} 台")
for a, b, n in sorted((x for x in r if np.isfinite(x[0])), reverse=True)[:12]: print(f"  {a:.3f}  距离 {b:5.1f}  {n}")
for lim in (rm.max(), 1.5 * rm.max()): k = f & (v[:, 1] <= lim); print(f"离群距离 ≤ {lim:.1f}: {k.sum()} 台, 修正量最大 {v[k, 0].max():.3f}")
