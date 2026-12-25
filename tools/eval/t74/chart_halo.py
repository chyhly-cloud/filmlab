"""T74: 真实底片上的色卡 → 光晕能量 (docs/tasks/T74_CHART_HALATION.md 第 3–5 节)。
数据 (不入库): https://github.com/alchemy-color/athanor 的 data/film_patches、data/charts、data/illuminants (Paulo Cunha Martins - Alchemy Color, CC BY-SA 4.0)
    python3 tools/eval/t74/chart_halo.py ATHANOR目录 check|run"""
import re, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

W = np.arange(380, 781, 5.0)
RINGS = np.array([0, 30, 60, 150, 250, 400, 600, 1000, 3001.]); H68 = np.array([.003, .009, .046, .170, .364, .198, .151, .060]); H73 = np.array([.005, .005, .031, .110, .384, .190, .145, .130])
STOCK = {"800T": "kodak_vision3_500t", "50D": "kodak_vision3_50d", "400D": "kodak_vision3_250d", "Portra 400": "kodak_portra_400", "Gold 200": "kodak_gold_200", "UltraMax 400": "kodak_ultramax_400"}
FILES = {"800T": ("cs800t_hr1", "A"), "800T LED": ("cs800t_led_hr1", "LED"), "50D": ("cs50d_hr1", "LED"), "400D": ("cs400d_hr1", "LED"), "Portra 400": ("portra_hr1", "LED"), "Gold 200": ("gold_hr1", "LED"), "UltraMax 400": ("ultramax_hr1", "LED")}


def cgats(path):
    """→ (名字, 反射率或发光, 在 W 上; 范围外取端点)"""
    t = Path(path).read_text(encoding="utf8", errors="replace"); f = re.search(r"BEGIN_DATA_FORMAT\s*(.*?)\s*END_DATA_FORMAT", t, re.S).group(1).split(); rows = [r.split("\t") if "\t" in r else r.split() for r in re.search(r"BEGIN_DATA\s*\n(.*?)\n\s*END_DATA", t, re.S).group(1).splitlines() if r.strip()]
    k = [(i, float(re.sub(r"\D", "", n))) for i, n in enumerate(f) if re.match(r"(SPECTRAL_|nm|SPECTRAL_NM)\D*\d{3}$", n)]; w = np.array([x for _, x in k]); y = np.array([[float(r[i]) for i, _ in k] for r in rows]); j = f.index("SAMPLE_NAME")
    return [r[j].strip('"') for r in rows], np.stack([np.interp(W, w, q) for q in y])


def xy(n): m = re.match(r"(\d?)([A-Z])(\d+)$", n); return (26 * (int(m.group(1)) - 1) if m.group(1) else 0) + ord(m.group(2)) - 65, int(m.group(3)) - 1


def sensitivity(film):
    from filmlab.stocks import WAVELENGTHS, load_stock
    if STOCK[film] == "kodak_vision3_500t": from film800t import optics as O; w, s = O.official_sensitivity(); s = s * w[:, None]                 # → 按能量计
    else: w, s = WAVELENGTHS, 10.0 ** load_stock(STOCK[film]).log_sensitivity
    s = np.stack([np.interp(W, w, np.nan_to_num(s[:, i])) for i in range(3)], 1); return s / s.max(0)


def exposure(R, light, S): e = (R * light) @ S; return e / ((light @ S))                          # 相对完全反射的白


# ---------------------------------------------------------------- 邻格权重
def kernels(pitch=.75, shares=H68, nx=39, ny=29, m=15):
    """→ (光晕, 近处眩光) 的格间权重 (2ny−1, 2nx−1): 某格发出单位曝光时, 相隔 (dy, dx) 格的格中心 30% 收到多少。光晕全平面积分 = 1; 眩光核 = r⁻² (r > 0.35 mm), 单位 1/mm²"""
    dens = shares / (np.pi * np.diff(RINGS ** 2)) * 1e6                                           # 每 mm²
    u = (np.arange(m) + .5) / m - .5; v = np.array([-.1, 0, .1]); X = pitch * (u[:, None] - v).ravel(); dx = np.arange(-nx + 1, nx) * pitch; dy = np.arange(-ny + 1, ny) * pitch; h, g = np.zeros((2, len(dy), len(dx))); da = (pitch / m) ** 2 / len(v) ** 2
    XX = (dx[:, None] + X) ** 2
    for i, y in enumerate(dy):
        for b in (y + X) ** 2:
            r = np.sqrt(XX + b); h[i] += np.where(r < RINGS[-1] / 1000, dens[np.minimum(np.searchsorted(RINGS / 1000, r, "right") - 1, len(dens) - 1)], 0).sum(1) * da; g[i] += np.where(r > .35, 1 / np.maximum(r, 1e-3) ** 2, 0).sum(1) * da
    return h, g


def spread(x, P, K):
    """x (格, 3) 按邻格权重相加 (卡外 = 0)"""
    from scipy.signal import fftconvolve
    nx, ny = P[:, 0].max() + 1, P[:, 1].max() + 1; G = np.zeros((ny, nx, 3)); G[P[:, 1], P[:, 0]] = x; o = np.stack([fftconvolve(G[..., c], K)[ny - 1:2 * ny - 1, nx - 1:2 * nx - 1] for c in range(3)], -1); return o[P[:, 1], P[:, 0]]


# ---------------------------------------------------------------- 反解
def basis(y, order=4):
    z = (y - y.mean(0)) / y.std(0); return np.stack([z[:, 0] ** i * z[:, 1] ** j * z[:, 2] ** k for i in range(order + 1) for j in range(order + 1 - i) for k in range(order + 1 - i - j)], 1)


def residual(p, x, hx, gx, D, w, order, keep=None):
    E = x + hx * p[:3] + gx * p[3] + x.mean(0) * p[4]; B = basis(np.log10(np.maximum(E, 1e-6)), order); k = slice(None) if keep is None else keep; q, _ = np.linalg.qr(B[k]); Y = D[:, k].transpose(1, 0, 2).reshape(q.shape[0], -1); r = Y - q @ (q.T @ Y); return (r.reshape(q.shape[0], -1, 3) * w).ravel()


def solve(x, P, D, pitch=.75, shares=H68, order=4, keep=None, flip=(0, 0), p0=None):
    """D (帧, 格, 3) → (ε_R, ε_G, ε_B, A, U), 残差 RMS (每通道, D)"""
    h, g = kernels(pitch, shares, P[:, 0].max() + 1, P[:, 1].max() + 1)
    if flip != (0, 0): Q = P.copy(); Q[:, 0] = P[:, 0].max() - P[:, 0] if flip[0] else P[:, 0]; Q[:, 1] = P[:, 1].max() - P[:, 1] if flip[1] else P[:, 1]; idx = {tuple(a): i for i, a in enumerate(P)}; s = np.array([idx[tuple(a)] for a in Q]); hx, gx = spread(x, P, h)[s], spread(x, P, g)[s]
    else: hx, gx = spread(x, P, h), spread(x, P, g)
    w = np.ones(3); lo = [-.2, -.2, -.2, 0, 0]; hi = [.6, .6, .6, .02, .1]
    for _ in range(3): s = least_squares(residual, [.02, .01, .01, 1e-3, 5e-3] if p0 is None else p0, args=(x, hx, gx, D, w, order, keep), bounds=(lo, hi), x_scale=[.02, .02, .02, .002, .01], diff_step=1e-3); r = s.fun.reshape(-1, 3) / w; rms = r.std(0); w = 1 / rms; p0 = np.clip(s.x, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
    return s.x, rms


def blocks(P, rng):
    b = P[:, 0] // 7 + 10 * (P[:, 1] // 6); u = np.unique(b); return np.concatenate([np.where(b == q)[0] for q in rng.choice(u, len(u))])


def load(root, film):
    f, light = FILES[film]; root = Path(root); names, R = cgats(root / "data/charts/HR-1_i1Pro3_M0.cgats.txt"); z = np.load(root / f"data/film_patches/{f}.npz"); L = cgats(root / "data/illuminants" / ("GE_tungsten_2580K.cgats.txt" if light == "A" else "Yujiled_D50_LED.cgats.txt"))[1][0]; at = {n: i for i, n in enumerate(names)}; n = [str(a) for a in z["names"]]; R = R[[at[a] for a in n]]; return np.array([xy(a) for a in n]), R / (100 if R.max() > 2 else 1), L, z["D"].astype(float), [str(a) for a in z["frames"]]


def synthetic(R, L, P, eps, rng, film="800T", shift=4.0, glare=(1.3e-3, 4e-3), noise=.02, frames=5):
    """合成底片: 感光度整体移 shift nm (反解时不知道), 曲线与层间效应取一个简单的 S 形 + 抑制矩阵"""
    S = sensitivity(film); S = np.stack([np.interp(W - shift, W, S[:, i]) for i in range(3)], 1); x = exposure(R, L, S); h, g = kernels(.75, H68, 39, 29); E = x + spread(x, P, h) * np.array([eps, eps * .15, 0]) + spread(x, P, g) * glare[0] + x.mean(0) * glare[1]; out = []
    for k in range(frames): u = np.log10(E) + .3 * (k - 1); d = 2.2 / (1 + np.exp(-(u + .55) / .42)); d = d - .10 * (d.sum(1, keepdims=True) - d); out.append(np.stack([d[:, 0] + .06 * d[:, 1], d[:, 1] + .12 * d[:, 0] + .05 * d[:, 2], d[:, 2] + .15 * d[:, 1]], 1) + rng.normal(0, noise, d.shape))
    return np.array(out)


def main(root, what):
    P, R, L, D, fr = load(root, "800T"); rng = np.random.default_rng(0); x = exposure(R, L, sensitivity("800T")); f = lambda p: "ε R %.4f G %.4f B %.4f | A %.4f U %.4f" % tuple(p)
    h, g = kernels(); print("光晕权重: 总和 %.3f, 本格 %.3f, 四邻 %.3f, 四角 %.3f" % (h.sum(), h[28, 38], h[28, [37, 39]].sum() + h[[27, 29], 38].sum(), h[np.ix_([27, 29], [37, 39])].sum()), "格数", len(P), "曝光范围 (红)", np.round(np.percentile(x[:, 0], [1, 50, 99]), 3).tolist())
    if what == "check":
        for eps in (0, .039, .094): s, rms = solve(x, P, synthetic(R, L, P, eps, rng)); ok = abs(s[0] - eps) <= max(.25 * eps, .008); print("V0 合成 ε_R =", eps, "→", f(s), "残差", rms.round(3).tolist(), "通过" if ok else "不通过", flush=True)
        return
    for film in ("Portra 400", "Gold 200", "UltraMax 400", "50D", "400D", "800T LED", "800T"):
        P, R, L, D, fr = load(root, film); st = film.replace(" LED", ""); x = exposure(R, L, sensitivity(st)); s, rms = solve(x, P, D); b = np.array([solve(x, P, D, keep=blocks(P, np.random.default_rng(i)), p0=np.clip(s, [-.19, -.19, -.19, 1e-6, 1e-6], [.59, .59, .59, .019, .099]))[0] for i in range(40)]); print(f"== {film} ({len(D)} 帧):", f(s), "| ε_R 95%% [%.4f, %.4f]" % tuple(np.percentile(b[:, 0], [2.5, 97.5])), "残差", rms.round(3).tolist(), flush=True)
        if film != "800T": continue
        for n, d in zip(fr, D): print("  V3", n, f(solve(x, P, d[None])[0]))
        for fl in ((1, 0), (0, 1), (1, 1)): print("  V2 翻转", fl, f(solve(x, P, D, flip=fl)[0]))
        for k in (dict(pitch=.65), dict(pitch=.80), dict(shares=H73), dict(order=3)): print("  敏感性", {a: (v if np.isscalar(v) else "H73") for a, v in k.items()}, f(solve(x, P, D, **k)[0]), flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
