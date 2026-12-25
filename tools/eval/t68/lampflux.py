"""T68 第 11 节: 由数码 RAW 自己的镜头眩光测每盏过曝灯的光通量 (相对先验的倍数 x)。不用胶片。
眩光 = 光通量 ⊗ A·r^-2 (半尺寸像素), A 由同一晚、同一机身的灯泡组标定 (f/4 与 f/8 之间取 f/5.6)。
  python3 lampflux.py check EPFL目录                 有效性: 灯泡帧 (光通量已知) 应得 x = 1 ± 25%
  python3 lampflux.py night EPFL目录 输出目录 代际    → 输出目录/flux_<帧>.npz (L 灯的标号图, T 每灯一行: 标号 面积 直径µm 先验通量 x 四分位 有效扇区 上限 y x)"""
import sys, zlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import bulb
from scipy.ndimage import binary_dilation, distance_transform_edt as edt, find_objects, label, uniform_filter
from scipy.optimize import nnls
from scipy.signal import fftconvolve
A = np.array([1.28, 1.43, 1.47]) * 1e-3; UM = 36000 / 2304                       # f/5.6 的眩光系数; 半尺寸像素 ↔ 胶片 µm
RAWS = {"R1-00-1": 514, "R1-01-2": 513, "R1-02-3": 512, "R1-03-4": 511, "R1-04-5": 509, "R1-05-6": 506, "R1-06-7": 504, "R1-07-8": 502}
EDGE = np.geomspace(5, 64, 11); NS = 12


def field(T, c):
    h, w = T.shape; Y, X = np.mgrid[-h:h + 1, -w:w + 1]; r2 = Y ** 2.0 + X ** 2; r2[h, w] = np.inf; return A[c] * fftconvolve(T, 1 / r2, mode="same")


def solve(I, known, ex, sat, c=1, iters=4, minarea=3):
    """I 实测, known 已知部分的眩光, ex 先验给的溢出 (每像素), 都是通道 c。→ 标号图, 每灯一行。"""
    h, w = sat.shape; L, n = label(binary_dilation(sat, iterations=1), np.ones((3, 3))); area = np.bincount(L.ravel(), sat.ravel(), minlength=n + 1); phi = np.bincount(L.ravel(), ex.ravel(), minlength=n + 1); D, obj = edt(L == 0), find_objects(L); J = []
    for j in range(1, n + 1):
        if area[j] < minarea or phi[j] <= 0: continue
        sl, m = obj[j - 1], 66; y0, y1, x0, x1 = max(sl[0].start - m, 0), min(sl[0].stop + m, h), max(sl[1].start - m, 0), min(sl[1].stop + m, w); own = L[y0:y1, x0:x1] == j; e = np.where(own, ex[y0:y1, x0:x1], 0); py, px = np.nonzero(e); q = e[py, px]
        if len(q) > 3000: k = np.random.default_rng(0).choice(len(q), 3000, False, p=q / q.sum()); py, px, q = py[k], px[k], np.full(3000, phi[j] / 3000)
        dj = edt(~own); oth = np.where(own, 0, L[y0:y1, x0:x1]) > 0; do = edt(~oth) if oth.any() else np.full(own.shape, 1e9); z = (dj >= EDGE[0]) & (dj < EDGE[-1]) & (do >= 5); ys, xs = np.nonzero(z); cy, cx = np.nonzero(own); az = (np.degrees(np.arctan2(ys - cy.mean(), xs - cx.mean())) % 360 // (360 / NS)).astype(int); b = np.digitize(dj[ys, xs], EDGE) - 1; cells = []
        for s in range(NS):
            for i in range(len(EDGE) - 1):
                k = np.nonzero((az == s) & (b == i))[0]
                if len(k) < 6: continue
                if len(k) > 60: k = np.random.default_rng(s * 9 + i).choice(k, 60, False)
                cells.append((s, i, ys[k] + y0, xs[k] + x0, A[c] * np.array([(q / ((py - u) ** 2 + (px - v) ** 2)).sum() for u, v in zip(ys[k], xs[k])])))
        J.append((j, cells, y0 + cy.mean(), x0 + cx.mean()))
    x = np.ones(n + 1); R = {}
    for it in range(iters):
        T = known + field(ex * x[L], c); new = x.copy()
        for j, cells, *_ in J:
            P = {}
            for s, i, yy, xx, g in cells: P.setdefault(s, []).append((i, np.median((I - T)[yy, xx] + x[j] * g), np.median(g)))
            X, up = [], []
            for v in P.values():                                            # 亮度 ÷ 眩光最小处以内是灯壳 (自己发光), 只用它以外的点: 眩光 + 平缓的背景
                v = np.array(v); q = np.maximum(v[:, 1], 0) / v[:, 2]; up += list(q); v = v[q.argmin():]
                if len(q) < 5: continue
                wt = 1 / np.maximum(v[:, 1], 2e-4); X.append(nnls(np.c_[v[:, 2] * wt, wt], np.maximum(v[:, 1], 0) * wt)[0][0] if len(v) >= 3 and v[0, 2] >= 1.6 * v[-1, 2] else q.min())      # 一路下降 = 看不到背景, 最小比值就是 x
            U = np.quantile(up, .05) if up else np.nan; ok = len(X) >= 4; R[j] = (np.median(X) if ok else np.nan, *(np.quantile(X, [.25, .75]) if ok else (np.nan, np.nan)), len(X), U); new[j] = R[j][0] if ok else min(1.0, U if np.isfinite(U) else 1.0)
        x = new
    return L, np.array([(j, area[j], 2 * np.sqrt(area[j] / np.pi) * UM, phi[j], *R[j], y, xc) for j, _, y, xc in J]).reshape(-1, 11), x


def box(a, k=5): return uniform_filter(a, k)


def check(d):
    src, _ = bulb.source_maps(d); cy, cx = bulb.LAMP; h, w = src[1].shape[:2]; yy, xx = np.mgrid[:h, :w]; disc = np.hypot(yy - cy, xx - cx) < 62; CORE = {3: .41, 2: .51}; V = []
    for (lv, N), n in {(3, 4): 501, (3, 8): 498, (2, 4): 500, (2, 8): 497}.items():
        a, s = bulb.raw_half(f"{d}/digital/P1480{n}.RW2"); T = src[lv].copy(); T[int(cy), int(cx)] += CORE[lv] * T[disc].sum(0); sat = s.any(-1) & disc; k = np.where(s.any(-1)[..., None], np.minimum(a, 1), a)
        for c in (0, 1, 2):
            ex = np.where(sat, np.maximum(T[..., c] - k[..., c], 0), 0); L, R, _ = solve(box(a[..., c]), field(k[..., c], c), ex, sat, c, minarea=200); r = R[R[:, 1].argmax()]; V.append(r[4]); print(f"档 {lv} f/{N} {'RGB'[c]}: x {r[4]:.2f} [{r[5]:.2f}, {r[6]:.2f}] 有效扇区 {r[7]:.0f} 上限 {r[8]:.2f}", flush=True)
    V = np.array(V); print("有效性 (各项 1 ± 25%):", "通过" if (abs(V - 1) <= .25).all() else "不过", "中位 %.2f" % np.median(V))


def night(a_):
    d, out, sid, gen = a_; from filmlab import generation, rawio; generation.use(gen); p = f"{d}/digital/P1480{RAWS[sid]}.RW2"; a, s = bulb.raw_half(p); first = lambda q: (q[0] if isinstance(q, tuple) else q).astype(float); rec, clip = first(rawio.load_raw(p, max_size=4000, denoise_raw=False, seed=0)), first(rawio.load_raw(p, max_size=4000, highlights="clip", denoise_raw=False))
    ok = ~s.any(-1) & (a.max(-1) > .02) & (a.max(-1) < .3); M = np.linalg.lstsq(a[ok], clip[ok], rcond=None)[0].T; ex = np.maximum((rec - clip) @ np.linalg.inv(M).T, 0); ex[edt(~s.any(-1)) > 3] = 0; c = 1; L, T, x = solve(box(a[..., c]), field(np.minimum(a[..., c], 1), c), np.where(binary_dilation(s.any(-1)), ex[..., c], 0), s.any(-1), c)
    np.savez_compressed(f"{out}/flux_{sid}.npz", L=L.astype(np.int32), T=T, x=x); return sid, T


if __name__ == "__main__":
    if sys.argv[1] == "check": check(sys.argv[2]); sys.exit()
    import multiprocessing as mp; d, out, gen = sys.argv[2:5]
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for sid, T in p.imap(night, [(d, out, s, gen) for s in RAWS]): q = np.isfinite(T[:, 4]); print(sid, "灯", len(T), "有测量值", q.sum(), "| x 中位", *("%g+ µm: %.2f (%d)" % (u, np.median(T[k, 4]), k.sum()) for u, v in ((60, 160), (160, 400), (400, 900)) if (k := q & (T[:, 2] >= u) & (T[:, 2] < v)).sum() >= 3), flush=True)
