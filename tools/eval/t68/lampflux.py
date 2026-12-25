"""T68 第 11 节: 由数码 RAW 自己的镜头眩光测每盏过曝灯的光通量 (相对先验的倍数 x)。不用胶片。
眩光 = 光通量 ⊗ A·r^-2 (半尺寸像素), A 由同一晚、同一机身的灯泡组标定 (f/4 与 f/8 之间取 f/5.6; 64–860 像素内 r^-2 成立)。
  python3 lampflux.py check EPFL目录                 有效性一: 灯泡帧 (光通量已知) 应得 x = 1 ± 25%
  python3 lampflux.py night EPFL目录 输出目录 代际    → 输出目录/flux_<帧>.npz: L 灯的标号图, x 每灯 (NaN = 测不出), T 每灯一行 (见 COLS);
                                                      同时做有效性二: 同一布局上放已知光通量的多盏灯, 看能否找回"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import bulb
from scipy.ndimage import binary_dilation, distance_transform_edt as edt, find_objects, label, uniform_filter
from scipy.optimize import nnls
from scipy.signal import fftconvolve
A = np.array([1.28, 1.43, 1.47]) * 1e-3; UM = 36000 / 2304                       # f/5.6 的眩光系数; 半尺寸像素 ↔ 胶片 µm
RAWS = {"R1-00-1": 514, "R1-01-2": 513, "R1-02-3": 512, "R1-03-4": 511, "R1-04-5": 509, "R1-05-6": 506, "R1-06-7": 504, "R1-07-8": 502}
EDGE = np.geomspace(5, 64, 11); NS, ERR = 12, .12                                # 离过曝边缘的距离档; 扇区数; 眩光核的相对误差 (灯泡帧 0.9–1.1)
COLS = "标号 面积 直径µm 先验通量 x 下四分位 上四分位 有效扇区 上限 y x坐标".split()


def field(T, c):
    h, w = T.shape; Y, X = np.mgrid[-h:h + 1, -w:w + 1]; r2 = Y ** 2.0 + X ** 2; r2[h, w] = np.inf; return A[c] * fftconvolve(T, 1 / r2, mode="same")


class Scene:
    """一帧的灯与取样格: cells (灯, 扇区, 距离档, y, x, 自己的眩光), G (格 × 灯) = 先验光通量下每盏灯在每格的眩光。"""
    def __init__(s, ex, sat, c=1, minarea=3):
        h, w = sat.shape; s.L, n = label(binary_dilation(sat, iterations=1), np.ones((3, 3))); L = s.L; s.area = np.bincount(L.ravel(), sat.ravel(), minlength=n + 1); s.phi = np.bincount(L.ravel(), ex.ravel(), minlength=n + 1); obj = find_objects(L); s.id = [j for j in range(1, n + 1) if s.area[j] >= minarea and s.phi[j] > 0]; s.c, s.cells, s.pix, s.pos, by, bx, bq, bj = c, [], [], [], [], [], [], []
        for i_, j in enumerate(s.id):
            sl, m = obj[j - 1], 66; y0, y1, x0, x1 = max(sl[0].start - m, 0), min(sl[0].stop + m, h), max(sl[1].start - m, 0), min(sl[1].stop + m, w); sub = L[y0:y1, x0:x1]; own = sub == j; e = np.where(own, ex[y0:y1, x0:x1], 0); py, px = np.nonzero(e); q = e[py, px]
            k = (py + y0) // 6 * 100000 + (px + x0) // 6; u, inv = np.unique(k, return_inverse=True); t = np.bincount(inv, q); by.append(np.bincount(inv, q * (py + y0)) / t); bx.append(np.bincount(inv, q * (px + x0)) / t); bq.append(t); bj.append(np.full(len(u), i_))      # 远处的灯按 6×6 像素的块算
            if len(q) > 1500: k = np.random.default_rng(0).choice(len(q), 1500, False, p=q / q.sum()); py, px, q = py[k], px[k], np.full(1500, s.phi[j] / 1500)
            dj = edt(~own); oth = (sub > 0) & ~own; do = edt(~oth) if oth.any() else np.full(own.shape, 1e9); ys, xs = np.nonzero((dj >= EDGE[0]) & (dj < EDGE[-1]) & (do >= 5)); cy, cx = np.nonzero(own); cy, cx = cy.mean(), cx.mean(); s.pos.append((y0 + cy, x0 + cx))
            key = (np.degrees(np.arctan2(ys - cy, xs - cx)) % 360 // (360 / NS)).astype(int) * 100 + np.digitize(dj[ys, xs], EDGE) - 1; o = np.argsort(key, kind="stable"); key, ys, xs = key[o], ys[o], xs[o]; st = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]
            for a, b in zip(st[:-1], st[1:]):
                if b - a < 6: continue
                k = np.linspace(a, b - 1, min(b - a, 40)).astype(int); yy, xx = ys[k], xs[k]; s.cells.append((i_, key[a] // 100, key[a] % 100, A[c] * float(np.median((q[None] / ((py[None] - yy[:, None]) ** 2.0 + (px[None] - xx[:, None]) ** 2)).sum(1))))); s.pix.append((yy + y0, xx + x0))
        s.cells = np.array(s.cells); cy, cx = (np.array([p[k].mean() for p in s.pix]) for k in (0, 1)); by, bx, bq, bj = map(np.concatenate, (by, bx, bq, bj)); st = np.r_[0, np.nonzero(np.diff(bj))[0] + 1]; s.G = np.zeros((len(cy), len(s.id)), np.float32)
        for a in range(0, len(cy), 1000): s.G[a:a + 1000] = A[c] * np.add.reduceat(bq / np.maximum((cy[a:a + 1000, None] - by) ** 2 + (cx[a:a + 1000, None] - bx) ** 2, 4.0), st, axis=1)
        s.own = s.cells[:, 0].astype(int); s.G[np.arange(len(cy)), s.own] = s.cells[:, 3]

    def sample(s, I): return np.array([np.median(I[p]) for p in s.pix])

    def solve(s, y, kn, iters=60):
        """y 实测, kn 已知部分的眩光 (都在格上)。逐扇区 I = x·g + b; 亮度 ÷ 眩光最小处以内是灯壳 (自己发光), 不用。联立到收敛。"""
        n = len(s.id); x = np.zeros(n); g = s.cells[:, 3]; bnd = np.r_[np.searchsorted(s.own, np.arange(n)), len(g)]; sec = s.cells[:, 1].astype(int); D = [None] * n
        for it in range(iters):
            tot = s.G @ x; ot = kn + tot - x[s.own] * g; r, sg = y - ot, ERR * ot + 3e-5; new = np.zeros(n)
            for j in range(n):
                a, b = bnd[j], bnd[j + 1]; X, ups = [], []
                for t in range(NS):
                    k = np.arange(a, b)[sec[a:b] == t]
                    if len(k) < 5: continue
                    q = (np.maximum(r[k], 0) + sg[k]) / g[k]; ups.append(q.min()); k = k[q.argmin():]; wt = 1 / np.hypot(sg[k], .1 * np.maximum(r[k], 0)); X.append((nnls(np.c_[g[k] * wt, wt], np.maximum(r[k], 0) * wt)[0][0] if len(k) >= 3 and g[k[0]] >= 1.6 * g[k[-1]] else max(r[k[0]], 0) / g[k[0]], float(sg[k[0]] / g[k[0]])))
                if X: v = np.array(X); D[j] = (v, np.quantile(ups, .1)); new[j] = min(np.median(v[:, 0]), D[j][1] * 1.3)
            d = np.abs(new - x).max(initial=0); x = x + .4 * (new - x)
            if d < .02 * max(x.max(initial=0), 1): break
        o = np.full((n, 5), np.nan)
        for j in range(n):
            if D[j] is None: continue
            v, u = D[j]; o[j, 3:] = len(v), u; ok = len(v) >= 4 and np.median(v[:, 1]) <= .5 * x[j]                # 自己的眩光要明显大于其他部分的误差, 否则测不出
            if ok: o[j, :3] = x[j], *np.quantile(v[:, 0], [.25, .75])
        return o, x

    def table(s, o): return np.array([(j, s.area[j], 2 * np.sqrt(s.area[j] / np.pi) * UM, s.phi[j], *o[i], *s.pos[i]) for i, j in enumerate(s.id)]).reshape(-1, len(COLS))


def check(d):
    src, _ = bulb.source_maps(d); cy, cx = bulb.LAMP; h, w = src[1].shape[:2]; yy, xx = np.mgrid[:h, :w]; disc = np.hypot(yy - cy, xx - cx) < 62; CORE = {3: .41, 2: .51}; V = []
    for (lv, N), n in {(3, 4): 501, (3, 8): 498, (2, 4): 500, (2, 8): 497}.items():
        a, s = bulb.raw_half(f"{d}/digital/P1480{n}.RW2"); T = src[lv].copy(); T[int(cy), int(cx)] += CORE[lv] * T[disc].sum(0); sat = s.any(-1) & disc; k = np.where(s.any(-1)[..., None], np.minimum(a, 1), a)
        for c in (0, 1, 2): S = Scene(np.where(sat, np.maximum(T[..., c] - k[..., c], 0), 0), sat, c, 200); r = S.table(S.solve(S.sample(uniform_filter(a[..., c], 5)), S.sample(field(k[..., c], c)))[0]); r = r[r[:, 1].argmax()]; V.append(r[4]); print(f"档 {lv} f/{N} {'RGB'[c]}: x {r[4]:.2f} [{r[5]:.2f}, {r[6]:.2f}] 有效扇区 {r[7]:.0f} 上限 {r[8]:.2f}", flush=True)
    V = np.array(V); print("有效性一 (各项 1 ± 25%):", "通过" if (abs(V - 1) <= .25).all() else "不过", "中位 %.2f" % np.median(V))


def night(a_):
    d, out, sid, gen = a_; from filmlab import generation, rawio; generation.use(gen); p = f"{d}/digital/P1480{RAWS[sid]}.RW2"; a, s = bulb.raw_half(p); first = lambda q: (q[0] if isinstance(q, tuple) else q).astype(float); rec, clip = first(rawio.load_raw(p, max_size=4000, denoise_raw=False, seed=0)), first(rawio.load_raw(p, max_size=4000, highlights="clip", denoise_raw=False))
    ok = ~s.any(-1) & (a.max(-1) > .02) & (a.max(-1) < .3); M = np.linalg.lstsq(a[ok], clip[ok], rcond=None)[0].T; ex = np.maximum((rec - clip) @ np.linalg.inv(M).T, 0); c = 1; sat = s.any(-1); ex = np.where(binary_dilation(sat), ex[..., c], 0); I = uniform_filter(a[..., c], 5); K = field(np.minimum(a[..., c], 1), c)
    S = Scene(ex, sat, c); y, kn = S.sample(I), S.sample(K); o, x = S.solve(y, kn); scene = np.maximum(y - kn - S.G @ x, 0); rng = np.random.default_rng(1); syn = []                                   # 有效性二: 场景 = 扣掉眩光后剩下的亮度; 灯的光通量换成已知的随机倍数 (中位 1.5, 标准差 1.2 档)
    for t in range(3): xt = 1.5 * 2.0 ** rng.normal(0, 1.2, len(S.id)); e = rng.normal(1, .06, len(y)); so, _ = S.solve(scene + (kn + S.G @ xt) * e, kn); syn.append(np.c_[xt, so, 2 * np.sqrt(S.area[S.id] / np.pi) * UM])
    X = np.full(S.L.max() + 1, np.nan); X[S.id] = o[:, 0]; U = np.full(S.L.max() + 1, 1.0); U[S.id] = x; np.savez_compressed(f"{out}/flux_{sid}.npz", L=S.L.astype(np.int32), T=S.table(o), x=X, xall=U, syn=np.concatenate(syn)); return sid


if __name__ == "__main__":
    if sys.argv[1] == "check": check(sys.argv[2]); sys.exit()
    import multiprocessing as mp; d, out, gen = sys.argv[2:5]; T, Y = [], []
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for sid in p.imap(night, [(d, out, s, gen) for s in RAWS]): z = np.load(f"{out}/flux_{sid}.npz"); T.append(z["T"]); Y.append(z["syn"]); print(sid, "灯", len(T[-1]), "测得出", int(np.isfinite(T[-1][:, 4]).sum()), flush=True)
    Y = np.concatenate(Y); k = np.isfinite(Y[:, 1]); q = np.log2(np.maximum(Y[k, 1], 1e-3) / Y[k, 0]); print("有效性二: 已知多灯 n %d, 找回 ÷ 真值 中位 %.2f, 四分位 [%.2f, %.2f]" % (k.sum(), *(2.0 ** np.quantile(q, [.5, .25, .75]))), "通过" if abs(2.0 ** np.median(q) - 1) <= .25 else "不过")
    T = np.concatenate(T); k = np.isfinite(T[:, 4]); print("测得出的灯 (相对先验):")
    for a, b in ((15, 60), (60, 160), (160, 400), (400, 900), (900, 1e9)):
        q = k & (T[:, 2] >= a) & (T[:, 2] < b); al = ((T[:, 2] >= a) & (T[:, 2] < b)).sum()
        if q.sum() >= 3: L = np.log2(T[q, 3] * T[q, 4] / T[q, 1] + 1); P = np.log2(T[q, 3] / T[q, 1] + 1); f = lambda v: np.quantile(v, [.25, .5, .75]).round(2); print(f"  直径 {a:4d}+ µm n {q.sum():3d}/{al:3d} | x {f(T[q, 4])} | 平均亮度 ÷ 截断 (档) 先验 {f(P)} 测得 {f(L)}")
