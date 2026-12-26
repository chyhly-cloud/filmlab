"""T68 第 8 节: 两张平面已知光源旁的红层光晕倍数 m。ISO 15739 灰阶卡 (R1-18-19, 亮块在中灰底上) 与灰阶楔 (R1-17-18, 白纸在黑布上)。
判据见 docs/tasks/T68_HALATION_KNOWN_SOURCE.md。几何只存单应 (cards.json, 由 register.py 生成); 照片不进仓库。
python3 cards.py EPFL目录 输出目录      (目录含 film/ digital/, 由 ../fetch_epfl.py 下载)

估计量 (两张卡、真实与合成都走同一函数):
  1. 数码 RAW 去镜头眩光 → 单应变换到胶片网格 → 层曝光 H0 (光源图) 与某个核的光晕 B;
  2. 胶片扫描值先按 (1.6 mm 空间块 × 距离档) 平均, 压掉颗粒, 再经经验曲线读成曝光。曲线由卡上自己的灰阶块定;
  3. R = ρ(x, y)·G + m·(B − κρG): 绿层带着镜头眩光与照明不均, 红层多出来的就是片基光晕。"""
import json, sys
from dataclasses import replace
import numpy as np
import bulb
from bulb import HERE, raw_half, to_input, film_lin

SID = {"ISO": "R1-18-19", "楔": "R1-17-18"}
# 数码镜头眩光 A·r^−q (半尺寸像素), 由灯泡中、亮两档的暗房间拟合, 光源含灯芯多出的光通量 (衍射测得, 灯盘的 0.41 / 0.51 倍)。
# 图卡都是 f/11, 取 f/8 (1.24, 1.39, 1.41) 与 f/16 (1.47, 1.56, 1.54) ×1e-3 的几何平均。首版漏计灯芯, 系数高 1.45 倍 (第 8.3 节)
GLARE = dict(q=2.0, A=np.array([.00135, .00147, .00148]))
PX, GAM, BLK = 13.2, .066, 120                                  # 胶片 2×2 合并后的像素 µm; 绿层光晕 / 红层光晕 (现行链); 空间块边长 (像素)
BIN = np.array([60, 100, 150, 200, 250, 300, 400, 500, 650, 1000, 1500, 2600.0])
COS4, COS2 = (4.0, 130.0, .094), (2.0, 130.0, .094)             # (散射角指数 n, 片基厚 µm, 多次往返保留 ρ); COS4 = 现行


def engine(d, T=3000):
    from filmlab import camera, generation
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    generation.use("t62_base"); c = camera.for_raw(f"{d}/digital/P1480{bulb.RAW[2]}.RW2")
    return Engine(Params(**{**recipe("cinestill_800t"), "camera": c, "timing": "frame", "roll": None, "grain": 0, "scene_lights": None, "scene_illuminant": f"BB{T}"}))


def exposures(d, sid, e, M, glare=1.0):
    """数码帧 → 胶片网格上的层曝光 H0 (h, w, 3) 与真实扫描 (线性)。glare = 数码眩光系数的倍数 (C3)。"""
    from scipy.ndimage import map_coordinates
    from scipy.signal import fftconvolve
    from filmlab import film, rawio
    g = json.load(open(HERE / "cards.json"))[sid]; a, sat = raw_half(f"{d}/digital/P1480{g['raw']}.RW2"); assert not sat.any()
    h, w = a.shape[:2]; Y, X = np.mgrid[-h:h + 1, -w:w + 1]; r = np.hypot(Y, X); r[h, w] = 1; K = r ** -GLARE["q"]; K[h, w] = 0; T = a.copy()
    for _ in range(3 if glare else 0): T = np.maximum(a - np.stack([glare * GLARE["A"][c] * fftconvolve(T[..., c], K, mode="same") for c in range(3)], -1), 0)
    h, w = g["size"]; B = np.array(g["H"]); y, x = np.mgrid[:h, :w].astype(float); D = B[2, 0] * x + B[2, 1] * y + B[2, 2]; u = ((B[1, 0] * x + B[1, 1] * y + B[1, 2]) / D, (B[0, 0] * x + B[0, 1] * y + B[0, 2]) / D)
    q = np.stack([map_coordinates(T[..., c], u, order=1, mode="nearest") for c in range(3)], -1); e.px_um = PX
    H = film.emulsion_scatter(e._expose_lin(e.p.camera.observe(np.maximum(q @ M.T, 0) * 10.0 ** rawio.SESSION_LOG_SCALE, e._scene_spec), e.M), PX)
    return H.astype(np.float32), film_lin(d, sid)[:2 * h, :2 * w].reshape(h, 2, w, 2, 3).mean((1, 3)).astype(np.float32)


def patches(H, er=14, lo=.004):
    """灰阶块内部: 对数曝光平坦的连通区。→ [(切片, 掩膜)]"""
    from scipy.ndimage import binary_erosion, find_objects, gaussian_filter, label
    g = gaussian_filter(np.log2(np.maximum(H[..., 1], 2e-3)), 3.0); L, _ = label(binary_erosion((np.hypot(*np.gradient(g)) < .03) & (H[..., 1] > lo), iterations=er))
    return [(sl, q) for i, sl in enumerate(find_objects(L), 1) if (q := L[sl] == i).sum() >= 500]


def curve(lh, s, lam=1e-5):
    """定标点 (log2 曝光, 扫描线性值) → 平滑样条 (扫描 → log2 曝光), 域外按端点斜率外推。
    构造由定标点自己的留一误差选出 (十种里两张卡合计最小, 0.08 档; 分段插值 0.10 档), 没有用 m 选。"""
    from scipy.interpolate import make_smoothing_spline
    enc = lambda v: np.clip(v, 1e-5, 1.2) ** (1 / 2.4); u, k = np.unique(np.round(enc(s), 5), return_inverse=True); y = np.bincount(k, lh) / np.bincount(k)
    g = make_smoothing_spline(u, y, lam=lam); d0, d1 = g.derivative()(u[0]), g.derivative()(u[-1])
    def f(v): t = enc(v); c = np.clip(t, u[0], u[-1]); return g(c) + np.where(t < u[0], d0, d1) * (t - c)
    return f


def paper(H):
    """灰阶楔: 白纸 (连同右上胶带) 的掩膜, 只由数码图定。"""
    from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label
    g = gaussian_filter(H[..., 1].astype(float), 1.5); m = binary_fill_holes(binary_closing(g > 2.2 * np.median(g[:300, 1200:1700]), iterations=6)); L, _ = label(m); s = np.bincount(L.ravel()); s[0] = 0; return L == s.argmax()


class Card:
    """一张卡的几何 (只由数码图定) + 一幅扫描 (真实或合成) 的分组平均。"""
    def __init__(s, kind, H, real, S0):
        from scipy.ndimage import binary_erosion, distance_transform_edt as edt, gaussian_filter
        s.kind, s.H, s.S0 = kind, H, S0; h, w = H.shape[:2]; yy, xx = np.mgrid[:h, :w]; s.P = patches(H)
        if kind == "ISO":
            br = H[..., 1] > 1.0; s.dist = edt(~br) * PX; g = gaussian_filter(np.log2(np.maximum(H[..., 1], 1e-4)), 1.0)
            sur = binary_erosion(~br, iterations=3) & (np.hypot(*np.gradient(g)) < .05) & (H[..., 1] > .2) & (H[..., 1] < .55); sur &= np.abs(np.log2(np.maximum(H[..., 1], 1e-4) / np.median(H[..., 1][sur]))) < .35
        else:
            obj = paper(H); s.dist = edt(~obj) * PX; has = obj.any(0); top = int(np.median(obj.argmax(0)[has])); sur = ~obj & (s.dist >= 40); sur[:top + 120] = False      # 上缘 (胶带、布面反光) 整条不用
            s.P = [(sl, q) for sl, q in s.P if obj[sl][q].all()]; ys, xs = np.where(obj); y1, x0, x1 = np.quantile(ys, .9999), np.quantile(xs, .0001), np.quantile(xs, .9999); far = sur & (s.dist > 1000) & (s.dist < 2600)
            s.P += [((slice(None), slice(None)), q) for q in (far & (xx > x1) & (yy < y1), far & (yy > y1) & (xx > x0) & (xx < x1), far & (xx < x0) & (yy < y1))]       # 右 / 下 / 左 的远处黑布, 暗端定标点
        s.sur = sur; s.hp = np.array([np.median(H[sl][q], 0) for sl, q in s.P]); b = np.digitize(s.dist, BIN) - 1; ok = s.ok = sur & (b >= 0) & (b < len(BIN) - 1)
        _, s.inv, n = np.unique((((yy // BLK) * 1000 + xx // BLK) * 20 + b)[ok], return_inverse=True, return_counts=True); s.use = n >= 60; s.n = n[s.use].astype(float); s._n = n
        s.x, s.y, s.d = s.mean(xx / w - .5), s.mean(yy / h - .5), s.mean(s.dist); s.scan_of(real); s._B = {}

    def mean(s, a): return (np.bincount(s.inv, a[s.ok]) / s._n)[s.use]

    def scan_of(s, real):
        s.sp = np.array([real[sl][q].mean(0) for sl, q in s.P]); s.scan = np.stack([s.mean(real[..., c].astype(float)) for c in range(3)], -1); return s

    def halo(s, a):
        """核 (n, 片基厚, ρ) 在现行总幅度下的红层光晕 (整图) 与均匀面自身的光晕 / 直接曝光 κ。"""
        from scipy.signal import fftconvolve
        if a not in s._B:
            from filmlab import film
            v, S = s.S0; k = S * film.layer_halation_kernel(PX, replace(v, forward=a[0], base_um=a[1]), a[2]); m = k.shape[0] // 2; s._B[a] = (fftconvolve(np.pad(s.H[..., 0].astype(float), m, mode="edge"), k, mode="valid"), float(k.sum()))
        return s._B[a]

    def fit(s, a, lo=100, hi=1000, deg=2):
        """→ m (相对现行总幅度), 每组残差等。"""
        B, kap = s.halo(a); Bc = s.mean(B); PB = np.array([B[sl][q].mean() for sl, q in s.P]); sel = (s.d >= lo) & (s.d <= hi); far = s.d > 1000; W = np.sqrt(s.n); A = .4; pol = np.stack([s.x ** i * s.y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)
        for _ in range(8):                                                  # 定标点自身也带光晕, 与 m 一起迭代
            hr, hg = (s.hp[:, 0] + A * PB) / (1 + A * kap), (s.hp[:, 1] + GAM * A * PB) / (1 + GAM * A * kap * np.median(s.hp[:, 0] / s.hp[:, 1])); R, G = 2.0 ** curve(np.log2(hr), s.sp[:, 0])(s.scan[:, 0]), 2.0 ** curve(np.log2(hg), s.sp[:, 1])(s.scan[:, 1])
            rho = np.median((R / G)[far]); X = np.concatenate([(Bc - kap * rho * G)[:, None], pol * G[:, None]], 1); c, *_ = np.linalg.lstsq((X * W[:, None])[sel], (R * W)[sel], rcond=None); Ap = c[0] / (1 - GAM * rho); A = Ap / (1 - Ap * kap)
        r = X @ c - R; b = [float(np.average(r[k], weights=s.n[k]) * 1e3) for u, v in zip(BIN[:-1], BIN[1:]) if (k := (s.d >= max(u, lo)) & (s.d < min(v, hi))).any()]
        return dict(kernel=a, m=float(A), energy=float(A * kap), rms=float(np.sqrt((r[sel] ** 2 * s.n[sel]).sum() / s.n[sel].sum())), by_distance=np.round(b, 2).tolist(), ratio=float(rho), groups=int(sel.sum()))


def synthetic(card, real, e, m, a, seed=2):
    """C1: 模型以已知 (m, 核) 生成的扫描。影调在真实灰阶块上拟合; 底色统一成远处的中性比 (数码残余眩光的颜色不进合成场景); 加与真实同幅的噪声。"""
    import oracle_timing as ot
    from scipy.optimize import least_squares
    H = card.H.astype(float).copy(); far = card.sur & (card.dist > 1000) & (card.dist < 2600); q = card.sur | ((card.dist > PX) & (H[..., 1] < 1.0) & (H[..., 1] > .2)) if card.kind == "ISO" else card.dist > PX
    H[q] = H[q][:, 1:2] * np.median(H[far] / H[far][:, 1:2], 0); B = card.halo(a)[0]; K = np.stack([B, GAM * B, 0 * B], -1); kp = np.array([K[sl][k].mean(0) for sl, k in card.P]); rc = np.array([real[sl][k].mean(0) for sl, k in card.P]); sd = np.array([real[sl][k].std(0) for sl, k in card.P]); L = ot.lab_lin(rc); best = None
    c = type("C", (), dict(eng=e, px=PX))()
    for ev in np.arange(-2, 1.01, .5):
        D = bulb.Frame.dn_of(c, 2.0 ** ev * (card.hp + m * kp))
        def res(x): e.scanner.timing = bulb.timing(e, x); return np.nan_to_num(ot.lab_lin(e.scanner.to_rgb(D)) - L, nan=50.0).ravel()
        for k0 in (-.6, -.3, 0.0, .3):
            o = least_squares(res, [k0, 0, 0], loss="soft_l1", f_scale=3.0)
            if best is None or o.cost < best[0]: best = (o.cost, ev, o.x)
    _, ev, x = best; e.scanner.timing = bulb.timing(e, x); S = np.concatenate([np.clip(e.scanner.to_rgb(bulb.Frame.dn_of(c, 2.0 ** ev * (H[i:i + 256] + m * K[i:i + 256]))), 0, 1) for i in range(0, H.shape[0], 256)]); rng = np.random.default_rng(seed); N = S.copy()
    for ch in range(3): i = np.argsort(rc[:, ch]); N[..., ch] += rng.normal(size=S.shape[:2]) * np.interp(S[..., ch], rc[i, ch], np.maximum(sd[i, ch], 1e-3))
    return N.astype(np.float32)


def main(d, out):
    from pathlib import Path
    from filmlab import film
    Path(out).mkdir(parents=True, exist_ok=True); e = engine(d); base = e._lab_base; M, _ = to_input(d); x = np.full((1, 3), .184); S0 = (e.v, float(e._halo_source(e.halo, x)[0, 0] / e._expose_lin(x, e.M)[0, 0])); rho = film.bounce_retention(e.e.stock, e.v)[0]; assert abs(rho - COS4[2]) < 2e-3, rho; res = {}
    show = lambda t, r: print(f"  {t:<14} n={r['kernel'][0]:g} ρ={r['kernel'][2]:g} | m {r['m']:.3f} 总能量 {r['energy']:.4f} | 残差 {r['rms']:.5f} 逐距离 ×1e3 {r['by_distance']}", flush=True)
    for kind, sid in SID.items():
        H, real = exposures(d, sid, e, M); np.savez(f"{out}/{sid}.npz", H0=H, real=real); c = Card(kind, H, real, S0); o = res[kind] = dict(real={}, control={}, glare={}); print(kind, sid, "定标点", len(c.P), "红层曝光", f"{c.hp[:, 0].min():.3f}–{c.hp[:, 0].max():.2f}", "组", len(c.n))
        for nm, a in (("cos4", COS4), ("cos2", COS2)): o["real"][nm] = r = c.fit(a); show("真实", r)
        for m, a in ((0.0, COS4), (.45, COS4), (1.0, COS4), (.30, COS2)):
            r = c.scan_of(synthetic(c, real, e, m, a)).fit(a); o["control"][f"{m:g}@n{a[0]:g}"] = r; show(f"合成 m={m:g}", r)
        for g in (.7, 1.3): Hg, _ = exposures(d, sid, e, M, g); r = Card(kind, Hg, real, S0).fit(COS4); o["glare"][f"{g:g}"] = r; show(f"眩光 ×{g:g}", r)
    mi, mw = (res[k]["real"]["cos4"]["m"] for k in SID); c1 = {k: [res[k]["control"][f"{m:g}@n4"]["m"] / m - 1 for m in (.45, 1.0)] for k in SID}; gl = [res[k]["glare"][g]["m"] for k in SID for g in ("0.7", "1.3")]
    v = dict(C1={k: dict(err=np.round(q, 3).tolist(), ok=max(map(abs, q)) <= .15) for k, q in c1.items()}, C2=dict(stops=round(abs(float(np.log2(mi / mw))), 3), ok=abs(np.log2(mi / mw)) <= .35), C3=dict(m=np.round(gl, 3).tolist(), ok=all((q <= .7) == (min(mi, mw) <= .7) for q in gl)), m=dict(ISO=round(mi, 3), 楔=round(mw, 3), 几何均值=round(float(np.sqrt(mi * mw)), 3)))
    v["结论"] = "m_卡 ≤ 0.7: 现行核在近处过强, 按第 9 节改" if all(q["ok"] for q in v["C1"].values()) and v["C2"]["ok"] and v["C3"]["ok"] and max(mi, mw) <= .7 else "有效性或判据未全部满足"
    print(json.dumps(v, ensure_ascii=False, default=bool)); json.dump(dict(res=res, verdict=v), open(f"{out}/cards.json", "w"), ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
