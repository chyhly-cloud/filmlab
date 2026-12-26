"""T72: EPFL 配对的配准 = 单应 (oracle_timing.geometry) + 平滑的局部位移场。只用数码原始输入与扫描的梯度图, 不看颜色, 不用模型成片。
python3 register_dense.py [场景…]          算场并用 SIFT 残差验收 (没有参与求场), 写 <GEO>/dense_<场景>.npz
python3 register_dense.py --apply 源目录 目标目录   把存档 (t32_epfl_trace.py) 里的 real 换成新配准, 其余原样
map: 数码几何 (h, w) → 扫描缩图 (1600 px) 的 (x, y)。docs/tasks/T72_EVAL_REGISTRATION.md"""
import glob, os, sys, warnings
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO / "tools/eval"), str(REPO)]
SCENES = ["R1-00-1", "R1-01-2", "R1-02-3", "R1-03-4", "R1-04-5", "R1-05-6", "R1-06-7", "R1-07-8", "R1-17-18", "R1-20-21", "R1-26-27", "R1-27-28",
          "R1-28-29", "R1-30-31", "R1-31-32", "R1-32-33", "R1-33-34", "R1-35-36"]


def pair(sid):
    """→ 数码线性 RGB (h, w, 3), 扫描缩图 (sRGB 0–1), 单应"""
    import oracle_timing as ot, pair_compare as pc
    from t32_epfl_trace import wedge_geometry
    rgb = pc.load_digital(ot.sources(sid)[0], 1400)[0]; H, real = wedge_geometry(rgb.shape) if sid == "R1-17-18" else ot.geometry(sid); return rgb, real, np.asarray(H)


def feature(y, s=1.0):
    """亮度 → 局部归一化的梯度幅值 (强弱边等权; 对影调与曝光不敏感)"""
    g = np.hypot(*np.gradient(gaussian_filter(np.log(np.maximum(y, 0) + 0.02), s))); return g / (gaussian_filter(g, 24) + 0.01)


def blocks(a, b, ok, B, lim):
    """把 a 对到 b 的块位移 [(y, x, dy, dx, 相关)]"""
    from skimage.registration import phase_cross_correlation
    W = np.outer(np.hanning(B), np.hanning(B)); o = []
    for y in range(0, a.shape[0] - B + 1, B // 3):
        for x in range(0, a.shape[1] - B + 1, B // 3):
            s = (slice(y, y + B), slice(x, x + B))
            if ok[s].mean() < .9: continue
            p, q = a[s] * ok[s], b[s] * ok[s]; p, q = (p - p.mean()) * W, (q - q.mean()) * W
            if p.std() < .05 or q.std() < .05: continue
            d, _, _ = phase_cross_correlation(q, p, upsample_factor=10, normalization=None)
            if np.hypot(*d) > lim: continue
            i = np.round(d).astype(int); c = (np.roll(p, i, (0, 1)) * q).sum() / np.sqrt((p ** 2).sum() * (q ** 2).sum())
            if c > .45: o.append((y + B / 2, x + B / 2, d[0], d[1], c))
    return np.array(o).reshape(-1, 5)


def smooth(v, shape, B):
    """离群剔除 (邻域中位) → 稳健仿射 + 高斯加权残差, 远离数据处退回仿射"""
    D = np.hypot(v[:, None, 0] - v[None, :, 0], v[:, None, 1] - v[None, :, 1]); med = np.array([np.median(v[D[i] < 1.2 * B][:, 2:4], 0) for i in range(len(v))]); v = v[np.hypot(*(v[:, 2:4] - med).T) < np.maximum(1.5, B / 48)]
    if len(v) < 6: return None
    h, w = shape; X = np.stack([np.ones(len(v)), v[:, 0] / h - .5, v[:, 1] / w - .5], 1); W = v[:, 4] ** 2
    for _ in range(8): C = np.linalg.lstsq(X * W[:, None] ** .5, v[:, 2:4] * W[:, None] ** .5, rcond=None)[0]; r = np.hypot(*(v[:, 2:4] - X @ C).T); W = v[:, 4] ** 2 / (1 + (r / 2.0) ** 2)
    yy, xx = np.mgrid[:h:8, :w:8].astype(float); A = np.stack([np.ones(yy.size), yy.ravel() / h - .5, xx.ravel() / w - .5], 1) @ C; k = np.exp(-((yy.ravel()[:, None] - v[:, 0]) ** 2 + (xx.ravel()[:, None] - v[:, 1]) ** 2) / (2 * (.45 * B) ** 2)) * v[:, 4] ** 2
    f = (A + k @ (v[:, 2:4] - X @ C) / (k.sum(1, keepdims=True) + .15)).reshape(*yy.shape, 2); Y, Z = np.mgrid[:h, :w]; return np.stack([map_coordinates(f[..., i], [Y / 8, Z / 8], order=1, mode="nearest") for i in (0, 1)], -1)


def sample(im, m, order=1, cval=np.nan):
    return np.stack([map_coordinates(im[..., c], [m[..., 1], m[..., 0]], order=order, cval=cval) for c in range(im.shape[-1])], -1) if im.ndim == 3 else map_coordinates(im, [m[..., 1], m[..., 0]], order=order, cval=cval)


def dense(rgb, real, H):
    """累积位移 D: 数码 p 处对应单应在 p − D(p) 的取值 (解析, 图边不截断)"""
    import colour
    h, w = rgb.shape[:2]; yy, xx = np.mgrid[:h, :w].astype(float); D = np.zeros((h, w, 2)); lum = lambda a: a @ [.2126, .7152, .0722]
    def at(D): q = np.stack([xx - D[..., 1], yy - D[..., 0], np.ones_like(xx)], -1) @ H.T; return q[..., :2] / q[..., 2:]
    y = lum(rgb); fb = feature(y / np.percentile(y, 97)); ys = lum(colour.models.eotf_sRGB(real)); ys = ys / np.percentile(ys, 97); log = []
    for B, n in ((288, 2), (192, 3), (128, 2), (96, 2), (64, 2)):
        for _ in range(n):
            a = sample(ys, at(D)); ok = np.isfinite(a); fa = feature(np.where(ok, a, 0)); ok = gaussian_filter(ok.astype(float), 3) > .99; v = blocks(fa, fb, ok, B, B / 3)
            d = smooth(v, (h, w), max(B, 96)) if len(v) >= 6 else None
            if d is None: continue
            log.append((B, len(v), round(float(np.median(np.hypot(*v[:, 2:4].T))), 2))); D = d + np.stack([map_coordinates(D[..., i], [yy - d[..., 0], xx - d[..., 1]], order=1, mode="nearest") for i in (0, 1)], -1)
    J = (1 - np.gradient(D[..., 0], axis=0)) * (1 - np.gradient(D[..., 1], axis=1)) - np.gradient(D[..., 0], axis=1) * np.gradient(D[..., 1], axis=0)
    return at(D).astype(np.float32), at(D * 0).astype(np.float32), float(J.min()), log


def matches(rgb, real):
    """数码 ↔ 扫描的 SIFT 匹配 (比值 0.75, 互为最近): 数码 (y, x), 扫描 (x, y), 特征尺度 σ"""
    from skimage.exposure import equalize_adapthist
    from skimage.feature import SIFT, match_descriptors
    y = rgb @ [.2126, .7152, .0722]; K = []
    for im in (np.clip(y / np.percentile(y, 99), 0, 1) ** (1 / 2.2), real @ [.2126, .7152, .0722]): t = SIFT(); t.detect_and_extract(equalize_adapthist(im)); K.append((t.keypoints, t.descriptors, t.sigmas))
    m = match_descriptors(K[0][1], K[1][1], max_ratio=.75, cross_check=True); return K[0][0][m[:, 0]], K[1][0][m[:, 1]][:, ::-1], K[0][2][m[:, 0]]


def sift_check(H, maps, M):
    """残差 (数码像素): 中位, 90%。只用细特征 (σ < 5; 不足 20 对时全用): 大尺度特征自身的定位误差就有 1 px 以上"""
    p, q, sg = M; s = np.sqrt(abs(np.linalg.det(H[:2, :2]))); r = [np.hypot(*(np.stack([map_coordinates(m[..., i], p.T, order=1) for i in (0, 1)], -1) - q).T) / s for m in maps]; k = np.min(r, 0) < 40
    if (k & (sg < 5)).sum() >= 20: k &= sg < 5
    return int(k.sum()), [(float(np.median(e[k])), float(np.quantile(e[k], .9))) for e in r]


def quality(rgb, real, m, B=64):
    """零位移的块相关 (中位): 只比较梯度图, 用来在几个初值里选"""
    import colour
    lum = lambda a: a @ [.2126, .7152, .0722]; y, ys = lum(rgb), lum(colour.models.eotf_sRGB(real)); a = sample(ys / np.percentile(ys, 97), m); ok = np.isfinite(a); fa, fb = feature(np.where(ok, a, 0)), feature(y / np.percentile(y, 97)); ok = gaussian_filter(ok.astype(float), 3) > .99; c = []
    for y0 in range(0, ok.shape[0] - B, B // 2):
        for x0 in range(0, ok.shape[1] - B, B // 2):
            s = (slice(y0, y0 + B), slice(x0, x0 + B))
            if ok[s].mean() < .95 or fb[s].std() < .3: continue
            p, q = fa[s] - fa[s].mean(), fb[s] - fb[s].mean(); c.append((p * q).sum() / np.sqrt((p ** 2).sum() * (q ** 2).sum()))
    return float(np.median(c)) if len(c) >= 10 else 0.0


def valid(rgb, real, m, B=48, st=8, edge=.05, share=.04, cmin=.6):
    """有效区: 每个像素看最近的"有边缘的块" (B px, 强边占比 ≥ share), 该块零位移相关 ≥ cmin 才算对准。没有对准的地方 (视差、遮挡、画外) 不参与比较。
    强边 = log 亮度 (σ 1.5 px) 梯度 > edge; 只看几何, 不比较影调与颜色。"""
    import colour
    from scipy.ndimage import distance_transform_edt, uniform_filter
    lum = lambda a: a @ [.2126, .7152, .0722]; y, ys = lum(rgb), lum(colour.models.eotf_sRGB(real)); y = y / np.percentile(y, 97); a = sample(ys / np.percentile(ys, 97), m); ok = np.isfinite(a); a = np.where(ok, a, 0)
    inner = distance_transform_edt(ok) > 4; g = lambda v: np.hypot(*np.gradient(gaussian_filter(np.log(np.maximum(v, 0) + .02), 1.5))); ga, gb = g(a) * inner, g(y) * inner; f = lambda v: uniform_filter(v, B, mode="constant")
    n = lambda q: q / (gaussian_filter(q, 24) + .01); u, v = n(ga), n(gb); mu, mv = f(u), f(v); c = (f(u * v) - mu * mv) / np.sqrt(np.maximum(f(u * u) - mu ** 2, 1e-9) * np.maximum(f(v * v) - mv ** 2, 1e-9))
    tex = f(((ga > edge) | (gb > edge)).astype(float)) >= share; tex &= f(inner.astype(float)) > .6; s = np.zeros_like(tex); s[B // 2::st, B // 2::st] = True; tex &= s
    if tex.sum() < 10: return ok
    i = distance_transform_edt(~tex, return_distances=False, return_indices=True); return (c >= cmin)[i[0], i[1]] & inner


def job(sid):
    import oracle_timing as ot
    from skimage.measure import ransac
    from skimage.transform import AffineTransform, SimilarityTransform
    rgb, real, H = pair(sid); M = matches(rgb, real); init = {"单应": H}; r0 = sift_check(H, (dense_none(rgb, H),), M)[1][0]
    if r0[1] > 5:                                                         # 单应在部分区域错得多: 加两个不带透视的初值
        for n, T, thr in (("相似", SimilarityTransform, 15), ("仿射", AffineTransform, 10)):
            mod, inl = ransac((M[0][:, ::-1], M[1]), T, min_samples=4, residual_threshold=thr, max_trials=20000, rng=0)
            if mod is not None and inl.sum() >= 12: init[n] = mod.params
    c = {n: dense(rgb, real, h) for n, h in init.items()}; Q = {n: quality(rgb, real, v[0]) if v[2] > .5 else 0.0 for n, v in c.items()}; b = max(Q, key=Q.get); m, _, J, log = c[b]; m0 = c["单应"][1]
    n, ((a, e), (u, d)) = sift_check(H, (m0, m), M); ok = u <= 1.0 and (d < e or d <= 2.5) and J > .5
    ok = ok or (u < a and d < e and J > .5); w = valid(rgb, real, m if ok else m0); inside = np.isfinite(sample(real[..., 1], m if ok else m0))
    np.savez_compressed(f"{ot.GEO}/dense_{sid}.npz", map=m if ok else m0, ok=ok, m=m, m0=m0, valid=w); return f"{sid:9s} SIFT {n:4d} 对: 中位 / 90% (px) 单应 {a:5.2f} / {e:5.2f} → {u:5.2f} / {d:5.2f} | 雅可比最小 {J:.2f} | {'达标' if u <= 1.0 and (d < e or d <= 2.5) else '优于单应' if ok else '保留单应'} | 有效 {w.sum() / inside.sum():.0%} | 初值 {b} {({k: round(v, 3) for k, v in Q.items()})}"


def dense_none(rgb, H):
    yy, xx = np.mgrid[:rgb.shape[0], :rgb.shape[1]].astype(float); q = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.asarray(H).T; return q[..., :2] / q[..., 2:]


def apply(src, dst):
    import colour, oracle_timing as ot
    os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(f"{src}/*.npz")):
        sid = os.path.basename(f).split("_")[0]; g = f"{ot.GEO}/dense_{sid}.npz"
        if not os.path.exists(g): print("没有位移场, 跳过", sid); continue
        z = dict(np.load(f)); _, real, _ = pair(sid); G = np.load(g); z["real"] = np.where(G["valid"][..., None], sample(colour.models.eotf_sRGB(real), G["map"]), np.nan).astype(np.float32); np.savez_compressed(f"{dst}/{os.path.basename(f)}", **z); print("已换", sid, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--apply"]: apply(*sys.argv[2:4]); sys.exit()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", "4")), maxtasksperchild=1) as p:
        for r in p.imap(job, sys.argv[1:] or SCENES): print(r, flush=True)
