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


# ---------------------------------------------------------------- 反解 (第 7 节修订后的量法)
def basis(y, order=4):
    z = (y - y.mean(0)) / y.std(0); return np.stack([z[:, 0] ** i * z[:, 1] ** j * z[:, 2] ** k for i in range(order + 1) for j in range(order + 1 - i) for k in range(order + 1 - i - j)], 1)


def field(P, n): u = P / P.max(0) * 2 - 1; return np.stack([u[:, 0] ** i * u[:, 1] ** j for i in range(n + 1) for j in range(n + 1 - i) if i + j > 0], 1)


def targets(P): return np.where((P[:, 0] > 0) & (P[:, 0] < 38) & (P[:, 1] > 0) & (P[:, 1] < 28) & ~((P[:, 0] == 19) & (P[:, 1] == 16)))[0]


def solve(x, P, D, pitch=.75, shares=H68, order=4, keep=None, flip=(0, 0), p0=None, iters=6, halo_x=None):
    """D (帧, 格, 3) → (ε_R, ε_G, ε_B, A, U, 照度场 14 项), 稳健残差 (3,)。halo_x: 产生光晕的曝光 (默认同 x)"""
    h, g = kernels(pitch, shares, P[:, 0].max() + 1, P[:, 1].max() + 1); hx, gx = spread(x if halo_x is None else halo_x, P, h), spread(x, P, g); m = x.mean(0); T = targets(P) if keep is None else keep
    if flip != (0, 0): Q = P.copy(); Q[:, 0] = P[:, 0].max() - P[:, 0] if flip[0] else P[:, 0]; Q[:, 1] = P[:, 1].max() - P[:, 1] if flip[1] else P[:, 1]; idx = {tuple(a): i for i, a in enumerate(P)}; s = np.array([idx[tuple(a)] for a in Q]); hx, gx = hx[s], gx[s]
    V, C, Y = field(P, 4)[T], field(P, 2)[T], D[:, T].transpose(1, 0, 2); nf = V.shape[1]; w = np.ones((len(T), D.shape[0], 1)); sg = np.full(3, .01); x, hx, gx = x[T], hx[T], gx[T]

    def res(p, full=False):
        E = x + hx * p[:3] + gx * p[3] + m * p[4]; B = np.c_[basis(np.log10(np.maximum(E, 1e-6)) + (V @ p[5:])[:, None], order), C]; r = np.empty_like(Y)
        for f in range(Y.shape[1]): q, _ = np.linalg.qr(B * w[:, f]); y = Y[:, f] * w[:, f]; r[:, f] = y - q @ (q.T @ y)
        return r / np.maximum(w, 1e-9) if full else (r / sg).ravel()
    lo, hi = np.r_[[-.2] * 3, 0, 0, [-.5] * nf], np.r_[[.6] * 3, .02, .1, [.5] * nf]; p = np.r_[.02, .01, .01, 1e-3, 5e-3, np.zeros(nf)] if p0 is None else np.clip(p0, lo + 1e-7, hi - 1e-7)
    for _ in range(iters):
        p = least_squares(res, p, bounds=(lo, hi), x_scale=np.r_[.02, .02, .02, .002, .01, [.05] * nf], diff_step=1e-3, max_nfev=12).x; r = res(p, True); sg = 1.4826 * np.median(np.abs(r), (0, 1)); w = (1 / np.sqrt(1 + ((r / (2 * sg)) ** 2).mean(-1, keepdims=True))) ** .5; p = np.clip(p, lo + 1e-7, hi - 1e-7)
    return p, sg


def blocks(P, rng):
    T = targets(P); b = P[T, 0] // 7 + 10 * (P[T, 1] // 6); u = np.unique(b); return np.concatenate([T[b == q] for q in rng.choice(u, len(u))])


def quality(x, P, d):
    """ε = 0 时一帧的稳健残差: 只用来挑方向对的那份提取"""
    T = targets(P); B = np.c_[basis(np.log10(x[T] + x.mean(0) * .004)), field(P, 4)[T]]; w = np.ones((len(T), 1))
    for _ in range(8): q, _ = np.linalg.qr(B * w); r = d[T] - (q @ (q.T @ (d[T] * w))) / w; s = 1.4826 * np.median(np.abs(r), 0); w = (1 / np.sqrt(1 + ((r / (2 * s)) ** 2).mean(1, keepdims=True))) ** .5
    return s


def load(root, film):
    """→ 格坐标, 反射率, 灯光谱, 密度 (帧, 格, 3), 帧名; 每帧取残差小的那份提取, 都 > 0.025 D 的帧去掉"""
    f, light = FILES[film]; root = Path(root); names, R = cgats(root / "data/charts/HR-1_i1Pro3_M0.cgats.txt"); L = cgats(root / "data/illuminants" / ("GE_tungsten_2580K.cgats.txt" if light == "A" else "Yujiled_D50_LED.cgats.txt"))[1][0]; at = {n: i for i, n in enumerate(names)}; P = np.array([xy(a) for a in names]); x = exposure(R, L, sensitivity(film.replace(" LED", ""))); best = {}
    for suf in ("", "_00", "_10"):
        q = root / f"data/film_patches/{f}{suf}.npz"
        if not q.exists(): continue
        z = np.load(q); o = np.argsort([at[str(a)] for a in z["names"]])
        for n, d in zip(z["frames"], z["D"]):
            d = d.astype(float)[o]; s = float(quality(x, P, d).max())
            if s < best.get(str(n), (9,))[0]: best[str(n)] = (s, d, suf)
    use = [n for n in best if best[n][0] <= .025]; print(f"   {film}: 用", {n.split("_")[-1][:-4] + best[n][2]: round(best[n][0], 4) for n in use}, "不用", {n.split("_")[-1][:-4]: round(best[n][0], 3) for n in best if n not in use}, flush=True); return P, R, L, np.array([best[n][1] for n in use]), use


def synthetic(R, L, P, eps, rng, film="800T", shift=4.0, glare=(1.3e-3, 4e-3), noise=.02, frames=5):
    """合成底片: 感光度整体移 shift nm (反解时不知道), 曲线与层间效应取一个简单的 S 形 + 抑制矩阵"""
    S = sensitivity(film); S = np.stack([np.interp(W - shift, W, S[:, i]) for i in range(3)], 1); x = exposure(R, L, S); h, g = kernels(.75, H68, 39, 29); u = P / P.max(0) - .5; V = -.35 * (u ** 2).sum(1, keepdims=True) + .06 * u[:, :1]; E = x + spread(x, P, h) * np.array([eps, eps * .15, 0]) + spread(x, P, g) * glare[0] + x.mean(0) * glare[1]; out = []
    for k in range(frames): u = np.log10(E) + V + .3 * (k - 1); d = 2.2 / (1 + np.exp(-(u + .55) / .42)); d = d - .10 * (d.sum(1, keepdims=True) - d); out.append(np.stack([d[:, 0] + .06 * d[:, 1], d[:, 1] + .12 * d[:, 0] + .05 * d[:, 2], d[:, 2] + .15 * d[:, 1]], 1) + rng.normal(0, noise, d.shape))
    out = np.array(out); bad = rng.choice(len(P), len(P) // 100, replace=False); out[:, bad] += rng.normal(0, .15, (1, len(bad), 3)); return out


def main(root, what):
    P, R, L, D, fr = load(root, "800T"); rng = np.random.default_rng(0); x = exposure(R, L, sensitivity("800T")); f = lambda p: "ε R %.4f G %.4f B %.4f | A %.4f U %.4f" % tuple(p[:5])
    h, g = kernels(); print("光晕权重: 总和 %.3f, 本格 %.3f, 四邻 %.3f, 四角 %.3f" % (h.sum(), h[28, 38], h[28, [37, 39]].sum() + h[[27, 29], 38].sum(), h[np.ix_([27, 29], [37, 39])].sum()), "格数", len(P), "曝光范围 (红)", np.round(np.percentile(x[:, 0], [1, 50, 99]), 3).tolist())
    if what == "check":
        for eps in (0, .039, .094): s, rms = solve(x, P, synthetic(R, L, P, eps, rng)); ok = abs(s[0] - eps) <= max(.25 * eps, .008); print("V0 合成 ε_R =", eps, "→", f(s), "残差", rms.round(3).tolist(), "通过" if ok else "不通过", flush=True)
        return
    for film in ("Portra 400", "Gold 200", "UltraMax 400", "50D", "400D", "800T"):
        P, R, L, D, fr = load(root, film); x = exposure(R, L, sensitivity(film)); s, rms = solve(x, P, D); b = np.array([solve(x, P, D, keep=blocks(P, np.random.default_rng(i)), p0=s, iters=2)[0] for i in range(40)]); print(f"== {film} ({len(D)} 帧):", f(s), "| ε_R 95%% [%.4f, %.4f]" % tuple(np.percentile(b[:, 0], [2.5, 97.5])), "残差", rms.round(3).tolist(), flush=True)
        if film != "800T": continue
        for n, d in zip(fr, D): print("  V3", n, f(solve(x, P, d[None])[0]))
        for fl in ((1, 0), (0, 1), (1, 1)): print("  V2 翻转", fl, f(solve(x, P, D, flip=fl)[0]))
        for k in (dict(pitch=.65), dict(pitch=.80), dict(shares=H73), dict(order=3)): print("  敏感性", {a: (v if np.isscalar(v) else "H73") for a, v in k.items()}, f(solve(x, P, D, **k)[0]), flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
