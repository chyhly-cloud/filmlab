"""T76: 由小光点拟合相机晃动 (刚体轨迹), 反卷积 RAW 的四个色面。只用数码原片。
    python3 tools/eval/t76/shake.py 原片.RW2 输出.npz   → 轨迹, 反卷积后的马赛克 (减黑电平前的码值), 有效性 V1–V3"""
import sys
import numpy as np
import rawpy
from scipy import ndimage as N
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

BLACK, SAT, R, NT = 143.0, 3940.0, 12, 48
FIT = {0: (878, 841, 1), 3: (806, 977, 1), 7: (827, 621, 2), 9: (788, 1256, 2), 10: (728, 1063, 2), 11: (754, 533, 1), 4: (828, 875, 2), 8: (749, 477, 1), 16: (814, 1304, 1)}      # 光点: 行, 列 (半分辨率), 光源个数
HOLD = (927, 509); BEACON = (454, 1904)


def planes(path):
    with rawpy.imread(path) as r: a = r.raw_image_visible.astype(np.float64) - BLACK
    h, w = a.shape[0] // 2, a.shape[1] // 2; return a[:2 * h, :2 * w].reshape(h, 2, w, 2).transpose(1, 3, 0, 2).copy()               # (2, 2, h, w)


def traj(q):
    """12 个节点的线性插值 → NT 个时刻的 (y, x, 转角 × 1000 像素)"""
    k = q.reshape(3, -1); t = np.linspace(0, 1, NT); return np.stack([np.interp(t, np.linspace(0, 1, k.shape[1]), a) for a in k])


def path_at(T, y, x, c): return T[0] + T[2] * (x - c[1]) / 1000, T[1] - T[2] * (y - c[0]) / 1000


def spots(dy, dx, s, n=R):
    g = np.arange(-n, n + 1.0); return np.einsum("ti,tj->ij", np.exp(-.5 * ((g[None] - dy[:, None]) / s) ** 2), np.exp(-.5 * ((g[None] - dx[:, None]) / s) ** 2)) / len(dy) / (2 * np.pi * s * s)


def patch(g, y, x): p = g[y - R:y + R + 1, x - R:x + R + 1]; return p


def solve_amp(cols, p, w):
    A = np.stack([c.ravel() for c in cols] + [np.ones(p.size)], 1) * w[:, None]; return np.linalg.lstsq(A, p.ravel() * w, rcond=None)[0]


def fit(g, c, nodes=8):
    ids = list(FIT); P = [patch(g, FIT[i][0], FIT[i][1]) for i in ids]; P = [p / p.max() for p in P]; ns = [FIT[i][2] for i in ids]; yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    W = [np.where(np.hypot(yy, xx) < 9.5, 1.0, .0).ravel() for _ in P]; off = np.cumsum([0] + [2 * n for n in ns]); q0 = np.r_[np.linspace(-4.5, 4.5, nodes), np.linspace(-1.5, 1.5, nodes), np.zeros(nodes), .9]
    init = np.concatenate([[0, 0] if n == 1 else [0, 0, 0, {4: -6, 7: -6, 10: 3}.get(i, 6)] for i, n in zip(ids, ns)]).astype(float)
    def model(q, j, full=False):
        T = traj(q[:3 * nodes]); y, x, n = FIT[ids[j]]; a, b = path_at(T, y, x, c); o = q[3 * nodes + 1:][off[j]:off[j + 1]].reshape(-1, 2); cols = [spots(a + u, b + v, abs(q[3 * nodes]) + .3) for u, v in o]; z = solve_amp(cols, P[j], W[j]); return sum(k * m for k, m in zip(z, cols)) + z[-1]
    def res(q): k = q[:3 * nodes].reshape(3, nodes); return np.concatenate([((model(q, j) - P[j]).ravel() * W[j]) for j in range(len(P))] + [.02 * np.diff(k, 2, axis=1).ravel(), .01 * k.mean(1)])
    s = least_squares(res, np.r_[q0, init], loss="soft_l1", f_scale=.1, max_nfev=60); cc = [np.corrcoef(model(s.x, j).ravel()[W[j] > 0], P[j].ravel()[W[j] > 0])[0, 1] for j in range(len(P))]; return s.x[:3 * nodes], abs(s.x[3 * nodes]) + .3, dict(zip(ids, np.round(cc, 3)))


def check18(g, q, sg, c):
    p = patch(g, *HOLD); p = p / p.max(); a, b = path_at(traj(q), *HOLD, c); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; m = np.hypot(yy, xx) < 9.5; best = -1
    for u in np.arange(-3, 3.01, .25):
        for v in np.arange(-3, 3.01, .25): best = max(best, np.corrcoef(spots(a + u, b + v, sg)[m], p[m])[0, 1])
    return best


def deblur(I, T, c, it=40, tile=192, pad=48):
    """每块一个核的 Richardson–Lucy; 过曝像素: 预测已超过饱和值就不再推动, 否则按饱和值推。I 可以有小负值 (噪声), 加常数处理。"""
    h, w = I.shape; out = np.zeros_like(I); wt = np.zeros_like(I); b0 = 30.0; ramp = lambda n: np.minimum(np.minimum(np.arange(n) + 1, n - np.arange(n)) / pad, 1.0)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, y1, x0, x1 = max(y - pad, 0), min(y + tile + pad, h), max(x - pad, 0), min(x + tile + pad, w); a, b = path_at(T, (y0 + y1) / 2, (x0 + x1) / 2, c); K = spots(a, b, .45, 14); K /= K.sum(); D = np.maximum(np.pad(I[y0:y1, x0:x1], 16, mode="reflect") + b0, 1.0); S = D >= SAT + b0 - 5; u = D.copy()
            for _ in range(it): p = np.maximum(fftconvolve(u, K, mode="same"), 1e-3); r = np.where(S, np.maximum(D / p, 1.0), D / p); u = u * np.maximum(fftconvolve(r, K[::-1, ::-1], mode="same"), 0)
            q = np.outer(ramp(y1 - y0), ramp(x1 - x0)); out[y0:y1, x0:x1] += q * (u[16:-16, 16:-16] - b0); wt[y0:y1, x0:x1] += q
    return out / wt


def beacon(p):
    y, x = BEACON; q = p[y - 40:y + 41, x - 40:x + 41]; q = q - np.median(q); return 2 * np.sqrt((q > min(q.max(), SAT) / 2).sum() / np.pi)


def detail(g):
    q = np.clip(g, 0, 3900); hp, lp = q - N.gaussian_filter(q, 1), N.gaussian_filter(q, 1) - N.gaussian_filter(q, 4); s = (N.gaussian_filter(q, 4) > 200) & (N.maximum_filter(g, 15) < 3900); return hp[s].std() / lp[s].std()


if __name__ == "__main__":
    from multiprocessing import Pool
    A = planes(sys.argv[1]); h, w = A.shape[2:]; c = (h / 2, w / 2); green = (A[0, 1] + A[1, 0]) / 2; col = [A[0, 0], A[0, 1], A[1, 0], A[1, 1]]; g = A.sum((0, 1)); g = g - N.median_filter(g[::2, ::2], 15).repeat(2, 0).repeat(2, 1)[:h, :w]
    q, sg, cc = fit(g, c); T = traj(q); T[:2] -= T[:2].mean(1, keepdims=True); T[2] -= T[2].mean(); print("拟合的光点 相关", cc, "点扩散 σ %.2f px" % sg)
    for n, r in (("路灯", (1131, 219)), ("光点 18", HOLD), ("画面中心", c), ("信标", BEACON)): a, b = path_at(T, *r, c); print(f"  {n}: 晃动范围 竖 {np.ptp(a):.1f} 横 {np.ptp(b):.1f} px")
    v1 = check18(g, q, sg, c); print("V1 留出光点 18 相关 %.3f" % v1, "通过" if v1 >= .95 else "不通过", flush=True)
    with Pool(4) as p: U = np.array(p.starmap(deblur, [(I, T, c) for I in col])).reshape(A.shape)
    ir = [(i, j) for i in (0, 1) for j in (0, 1)]; red = max(ir, key=lambda k: A[k][BEACON[0] - 8:BEACON[0] + 9, BEACON[1] - 8:BEACON[1] + 9].sum()); d0, d1 = beacon(A[red]), beacon(U[red]); e0, e1 = detail(green), detail((U[0, 1] + U[1, 0]) / 2)
    print("V2 信标半高直径 %.1f → %.1f px" % (d0, d1), "通过" if d1 <= 7.8 else "不通过"); print("V3 细节 %.2f → %.2f" % (e0, e1), "通过" if e1 >= .5 else "不通过"); np.savez_compressed(sys.argv[2], traj=T, U=U.astype(np.float32))
