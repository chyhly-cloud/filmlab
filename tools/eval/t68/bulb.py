"""T68: 已知亮度的光源 (EPFL R1-08…16: 一盏可调光灯, 三档亮度 × 三个光圈) 上 800T 的光晕能量与形状。
判据与方法见 docs/tasks/T68_HALATION_KNOWN_SOURCE.md。几何只存数字 (geometry.json, 由 register.py 生成); 照片不进仓库。
python3 bulb.py EPFL目录 输出目录 [帧 …]     (EPFL 目录含 film/ digital/, 由 ../fetch_epfl.py 下载)"""
import json, os, sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; R0 = HERE.parents[2]; sys.path[:0] = [str(R0), str(R0 / "tools/eval")]
CLIP, BLACK = 4095, 143
FRAMES = {"R1-08-9": (3, 4), "R1-09-10": (3, 8), "R1-10-11": (3, 16), "R1-11-12": (2, 16), "R1-12-13": (2, 8), "R1-13-14": (2, 4),
          "R1-14-15": (1, 4), "R1-15-16": (1, 8), "R1-16-17": (1, 16)}         # 胶片帧 → (灯的亮度档, 光圈; 由灯内结构与星芒判定)
RAW = {1: 496, 2: 497, 3: 498}                                              # 光源图用 f/8 三帧 (景深够, 星芒短)
BINS = np.array([60, 100, 150, 200, 250, 300, 400.0]); LAMP = (865.8, 1150.7); CCT = {1: 2230, 2: 2830, 3: 2990}      # 灯心 (半尺寸像素); 三档灯的实测色温
SECT = {"上": (-90, 50, 0), "左": (180, 40, 15), "右": (0, 40, 15), "下": (90, 50, 0)}          # 中心方位 (图像坐标, 下为 +90°), 半宽, 避开水平的半宽


def raw_half(path):
    """RW2 → 半尺寸线性 (黑电平扣除, 截断 = 1) 与逐通道饱和。"""
    import rawpy
    with rawpy.imread(str(path)) as w:
        a = w.raw_image_visible.astype(float) - BLACK; c = w.raw_colors_visible; h, d = (s - s % 2 for s in a.shape); a, c = a[:h, :d], c[:h, :d]
        o, sat = np.zeros((h // 2, d // 2, 3)), np.zeros((h // 2, d // 2, 3), bool)
        for y in (0, 1):
            for x in (0, 1): k = int(c[y, x]); i = 1 if k == 3 else k; q = a[y::2, x::2]; o[..., i] += q * (.5 if i == 1 else 1); sat[..., i] |= q >= CLIP - BLACK - 8
    return o / (CLIP - BLACK), sat


def source_maps(d, core=1.0):
    """三档灯的无截断光源图 (相机原始通道, 截断 = 1) → {档: (h, w, 3)}, 以及实测亮度比与灯芯统计。"""
    D = {k: raw_half(f"{d}/digital/P1480{n}.RW2") for k, n in RAW.items()}; a1, s1 = D[1]; ratio = {}
    for k in (2, 3):
        a, s = D[k]; ref, sr = (a1, s1) if k == 2 else D[2]
        ratio[k] = np.array([np.median((a[..., c] / ref[..., c])[~s[..., c] & ~sr[..., c] & (a[..., c] > .01) & (a[..., c] < .85) & (ref[..., c] > .01) & (ref[..., c] < .85)]) for c in range(3)])
    ratio[3] = ratio[3] * ratio[2]                                          # 相对暗档
    m = ~s1.any(-1) & (a1[..., 1] > .4); rb = np.array([np.median(a1[..., c][m] / a1[..., 2][m]) for c in range(3)])
    d1 = a1.copy(); part = s1[..., :2].any(-1) & ~s1[..., 2]; full = s1.all(-1)
    for c in (0, 1): q = part & s1[..., c]; d1[..., c][q] = np.maximum(a1[..., 2][q] * rb[c], 1.0)
    d1[full] = np.maximum(rb * core, 1.0 if core == 1 else 0)
    out = {1: d1}
    for k in (2, 3):
        a, s = D[k]; from scipy.ndimage import maximum_filter
        bad = maximum_filter((s | (a > .85)).any(-1), 3); out[k] = np.where(bad[..., None], np.maximum(d1 * ratio[k], 0), a)
    return out, dict(ratio_log2={k: np.log2(v).round(3).tolist() for k, v in ratio.items()}, rgb_over_b=rb.round(3).tolist(), sat_any=int(s1.any(-1).sum()), sat_all=int(full.sum()))


def to_input(d):
    """相机原始通道 → rawio 的线性 sRGB (日光白平衡) 的 3×3 (线性回归; LibRaw 乘白平衡后红蓝先到顶, 只用 < 0.3 的像素, 残差应 ≈ 0)。"""
    from filmlab import rawio
    p = f"{d}/digital/P1480{RAW[2]}.RW2"; a, s = raw_half(p); o = rawio.load_raw(p, max_size=4000, highlights="clip", denoise_raw=False); o = o[0] if isinstance(o, tuple) else o
    assert o.shape == a.shape, (o.shape, a.shape)
    ok = ~s.any(-1) & (a.max(-1) > .02) & (a.max(-1) < .3); M = np.linalg.lstsq(a[ok], o[ok].astype(float), rcond=None)[0].T
    return M, float(np.sqrt(((a[ok] @ M.T - o[ok]) ** 2).mean()) / o[ok].std())


def film_lin(d, sid):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; f = np.asarray(Image.open(f"{d}/film/A002382raphael-{sid}.TIF").convert("RGB")).astype(np.float32) / 255
    return np.where(f <= .04045, f / 12.92, ((f + .055) / 1.055) ** 2.4)


def deglare(d, core=1.0):
    """减去数码镜头眩光后的三档光源图。眩光 = 灯 ⊗ A_c·r^−q, 由灯上方的暗房间拟合 (q 与 A 三档共用, 取自中、亮两档)。"""
    from scipy.signal import fftconvolve
    src, info = source_maps(d, core); cy, cx = LAMP; h, w = src[1].shape[:2]; yy, xx = np.mgrid[:h, :w]; r = np.hypot(yy - cy, xx - cx); az = np.degrees(np.arctan2(yy - cy, xx - cx)); up = (az > -150) & (az < -30)
    e = np.array([64, 68, 72, 78, 85, 95, 110, 130, 155, 185]); rings_ = [up & (r >= u) & (r < v) for u, v in zip(e[:-1], e[1:])]; Y, X = np.mgrid[-h:h + 1, -w:w + 1]; rr = np.hypot(Y, X); rr[h, w] = 1
    def G(k, q): K = rr ** -q; K[h, w] = 0; return np.stack([fftconvolve(np.where(r < 62, src[k][..., c], 0), K, mode="same") for c in range(3)], -1)
    best = None
    for q in np.arange(1.7, 2.41, .1):
        o = {k: G(k, q) for k in (2, 3)}; L = np.array([[[np.log(max(np.median(src[k][..., c][m]), 1e-6) / np.median(o[k][..., c][m])) for c in range(3)] for m in rings_] for k in (2, 3)]); A = L.mean((0, 1)); v = (L - A).std()
        if best is None or v < best[0]: best = (v, q, np.exp(A))
    v, q, A = best; g = {k: G(k, q) * A for k in src}; info["glare"] = dict(q=round(float(q), 2), A=A.tolist(), log_rms=round(float(v), 4)); return {k: np.maximum(src[k] - g[k], 0) for k in src}, info


class Frame:
    """一帧胶片: 窗口内的真实扫描 (2×2 合并)、模型输入 (已去数码眩光)、S1 的线性曝光。"""
    def __init__(s, d, sid, src, M, geo, eng, dy=0.0, dx=0.0, real=None):
        from scipy.ndimage import map_coordinates
        from filmlab import film, rawio
        g = geo[sid]; lv = FRAMES[sid][0]; s.sid, s.eng = sid, eng[lv]; e = s.eng; H, W = g["size"]; cy, cx = g["lamp_center"]; s.R = g["rim_px"]
        y0, y1, x0, x1 = (int(max(cy - 720, 0)), int(min(cy + 880, H)), int(max(cx - 2000, 0)), int(min(cx + 1150, W))); h, w = (y1 - y0) // 2, (x1 - x0) // 2
        s.px = 2 * 36000.0 / W; yy, xx = np.mgrid[:h, :w]; Y, X = y0 + 2 * yy + .5, x0 + 2 * xx + .5
        if real is None: real = film_lin(d, sid)[y0:y0 + 2 * h, x0:x0 + 2 * w].reshape(h, 2, w, 2, 3).mean((1, 3))
        s.real = real; r = np.hypot(Y - cy, X - cx); s.dist = (r - s.R) * s.px / 2; s.az = np.degrees(np.arctan2(Y - cy, X - cx)); s.r = r; q = np.zeros((h, w, 3)); t = np.clip((r / s.R - 1.25) / .3, 0, 1)[..., None]
        for A, k in ((np.array(g["lamp"]), 1 - t), (np.array(g["table"]), t)):
            u = (A[0, 0] * (Y + dy) + A[0, 1] * (X + dx) + A[0, 2], A[1, 0] * (Y + dy) + A[1, 1] * (X + dx) + A[1, 2]); q += k * np.stack([map_coordinates(src[lv][..., c], u, order=1, mode="nearest") for c in range(3)], -1)
        x = np.maximum(q @ M.T, 0) * 10.0 ** rawio.SESSION_LOG_SCALE; e.px_um = s.px; o = e.p.camera.observe(x, e._scene_spec); s.inp = x
        s.H0 = film.emulsion_scatter(e._expose_lin(o, e.M), s.px); s.src = np.clip(e._halo_source(e.halo, o), 0, None); ill = e.p.scene_illuminant; s.src_tr = np.clip(film.halation_response_transport(e.e.stock, ill, None, e.v, e._back_reflect, e._map_method(ill))(o), 0, None); s.halo = {}
        s.table = (Y > cy + 330) & (r > s.R + 600 / (s.px / 2)); s.crop = (slice(max(int((cy - 560 - y0) / 2), 0), int((cy + 560 - y0) / 2)), slice(max(int((cx - 560 - x0) / 2), 0), int((cx + 560 - x0) / 2)))

    def kernel(s, name):
        """该核下的光晕曝光 (m = 1): cos4 (现行) / cos1.5 / transport (T43); 名字后 @ 片基厚 µm。"""
        from filmlab import film
        if name not in s.halo:
            e = s.eng; z = np.zeros_like(s.H0)
            if name == "transport": s.halo[name] = film.halation_transport(z, s.src_tr, s.px)
            else:
                v = replace(e.v, forward=float(name[3:].split("@")[0]), base_um=float(name.split("@")[1]) if "@" in name else e.v.base_um)
                s.halo[name] = film.halation(z, s.src, s.px, v, film.bounce_retention(e.e.stock, v), oblique_densities=e._halo_oblique_densities(), oblique_ws=e._halo_oblique_ws(), return_gains=e._halo_extra()[0], plate=e._halo_extra()[1], plate_diffuse=e._plate_diffuse())
        return s.halo[name]

    def dn_of(s, H):
        """层曝光 (线性) → 显影 → 扫描测量的底片密度 Dn。二维图带层间扩散, (n, 3) 视为各自均匀的大块。"""
        from filmlab.negative import Negative
        e = s.eng; e.px_um = s.px; L = e._log_exposure(np.clip(H, 1e-9, None)); st = e._develop(L, blur_px=12.0 / s.px if H.ndim == 3 else 0.0)
        D = Negative(film=e.e, state=st, spectral=e._transmittance, log_exposure=L, base=e._transmittance_base()).measure(e.scanner.normalized_density, 1 << 17); return e._scan_psf(D) if H.ndim == 3 else D


def timing(eng, x):
    t0 = eng._lab_base; off, r = t0.M if t0.M is not None else (np.zeros(3), np.ones(3)); return replace(t0, K=np.asarray(t0.K, float) + x[0], M=(np.asarray(off) + [x[1], 0.0, x[2]], r))


def cells(a, m, n=8):
    h, w = (q // n for q in m.shape); ok = m[:h * n, :w * n].reshape(h, n, w, n).all((1, 3)); return a[:h * n, :w * n].reshape(h, n, w, n, -1).mean((1, 3))[ok]


def fit_tone(f, evs, kern="cos4", m=1.0):
    """桌面 (离灯壳 > 600 µm) 上拟合曝光 (档) 与光号 K, R, B。→ dict"""
    import oracle_timing as ot
    from scipy.optimize import least_squares
    rc = ot.lab_lin(cells(f.real, f.table)); keep = (rc[:, 0] > 5) & (rc[:, 0] < 97); best = None; C = {}
    for ev in evs:
        dc = cells(f.dn_of(2.0 ** ev * (f.H0 + m * f.kernel(kern))), f.table)
        def res(x): f.eng.scanner.timing = timing(f.eng, x); return np.nan_to_num((ot.lab_lin(f.eng.scanner.to_rgb(dc)) - rc)[keep], nan=50.0)
        q = min((least_squares(lambda x: res(x).ravel(), [k0, 0, 0], loss="soft_l1", f_scale=3.0) for k0 in (0.0, -.3, .3)), key=lambda q: q.cost); C[ev] = q.cost / keep.sum(); e = res(q.x); L = rc[keep][:, 0]
        if best is None or C[ev] < best["cost"]: best = dict(ev=float(ev), x=q.x.tolist(), cost=C[ev], n=int(keep.sum()), dL=float(np.median(np.abs(e[:, 0]))), bias=[float(np.median(e[(L >= a) & (L < b), 0])) if ((L >= a) & (L < b)).sum() > 5 else None for a, b in ((5, 20), (20, 40), (40, 60), (60, 80), (80, 97))])
    best["costs"] = {f"{k:g}": round(v, 3) for k, v in C.items()}; return best


def rings(f):
    """→ [(方位区, 下界, 上界, 窗口掩膜)]"""
    for nm, (c, hw, av) in SECT.items():
        a = np.abs((f.az - c + 180) % 360 - 180); s = (a < hw) & (np.minimum(np.abs(f.az), 180 - np.abs(f.az)) > av)
        for lo, hi in zip(BINS[:-1], BINS[1:]): yield nm, lo, hi, s & (f.dist >= lo) & (f.dist < hi)


def photometer(f, tone, gamma):
    """胶片作光度计: 成片 (R, G, B) → (眩光 g, 光晕 h), 层曝光 = g·灯色 + h·(1, γ, 0), 以红层曝光为单位。→ 解函数 (主, 下界 γ = 0 只用 R G, 上界 g = 0 只用 R)"""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.optimize import least_squares
    b = f.table & (f.H0[..., 1] > np.quantile(f.H0[..., 1][f.table], .8)); L = np.median(f.H0[b] / f.H0[b][:, :1], 0); f.eng.scanner.timing = timing(f.eng, tone["x"]); a = np.r_[-14, np.arange(-9, 4.01, .25)]; t = 2.0 ** a; t[0] = 0
    def table(gm):
        g, h = np.meshgrid(t, t, indexing="ij"); H = g[..., None] * L + h[..., None] * np.array([1, gm, 0]); o = f.eng.scanner.to_rgb(f.dn_of(H.reshape(-1, 3))).reshape(*H.shape); x = np.r_[-9.25, a[1:]]
        return RegularGridInterpolator((x, x), np.clip(o, 0, 1) ** (1 / 2.2), bounds_error=False, fill_value=None)
    T, T0 = table(gamma), table(0.0); un = lambda u: 0.0 if u <= -9.2 else float(2.0 ** u)
    def solve(q):
        q = np.clip(np.asarray(q, float), 0, 1) ** (1 / 2.2); lim = ([-9.25, -9.25], [4, 4])
        s = lambda F, w: min((least_squares(lambda u: (F(u)[0] - q) * w, x0, bounds=lim, diff_step=1e-3) for x0 in ([-4, -1], [-2, -2], [-7, 0], [-3, -5])), key=lambda r: r.cost)
        m, l = s(T, np.ones(3)), s(T0, np.array([1, 1, 0.0])); u = np.linspace(-9.25, 4, 1200); hi = u[np.abs(T(np.c_[np.full(1200, -9.25), u])[:, 0] - q[0]).argmin()]
        return dict(g=un(m.x[0]), h=un(m.x[1]), res=float(np.abs(m.fun).max()), h_lo=un(l.x[1]), g_lo=un(l.x[0]), h_hi=un(hi))
    return solve, L


def measure(f, tone, kern="cos4"):
    """逐格: 真实扫描 → 眩光 g 与红层光晕 h (现行曝光单位, 已除去这一帧的曝光档数) → m = h ÷ 模型光晕。"""
    ev = 2.0 ** tone["ev"]; hk = f.kernel(kern); w = f.src.reshape(-1, 3).sum(0); from filmlab import film; k = [film.layer_halation_kernel(10.0, f.eng.v, r).sum() for r in film.bounce_retention(f.eng.e.stock, f.eng.v)]
    gamma = float(w[1] * k[1] / (w[0] * k[0])) if kern != "transport" else float(np.median(hk[f.dist > 0][:, 1] / np.maximum(hk[f.dist > 0][:, 0], 1e-12)))
    solve, L = photometer(f, tone, gamma); hc, rc = cells(ev * (f.H0 + hk), f.table)[:, 0], cells(f.real, f.table)[:, 0]; o = np.argsort(hc); n = max(len(o) // 40, 8)
    W = np.array([(np.median(np.log2(np.maximum(hc[o[i:i + n]], 1e-6))), np.median(rc[o[i:i + n]])) for i in range(0, len(o) - n + 1, n)]); wx, wy = W[:, 0], np.maximum.accumulate(W[:, 1]); dark = (f.dist > 1200) & (f.az < -20) & (f.az > -160); bg = np.median(f.real[dark], 0) if dark.sum() > 500 else np.zeros(3); T = []
    for nm, lo, hi, q in rings(f):
        if q.sum() < 30: continue
        c = np.median(f.real[q], 0); s = solve(c); a = float(np.median(hk[q][:, 0])) * ev; hw = 2.0 ** float(np.interp(c[0], wy + np.arange(len(wy)) * 1e-9, wx)) - s["g"]
        T.append(dict(s=nm, lo=float(lo), hi=float(hi), n=int(q.sum()), real=c.round(5).tolist(), halo=a / ev, g=s["g"] / ev, h=s["h"] / ev, res=s["res"], m=s["h"] / a, m_lo=s["h_lo"] / a, m_hi=s["h_hi"] / a, mw=hw / a, ok=bool(bg[0] + .01 < c[0] < .90 and a > .01)))
    ok = [t for t in T if t["ok"]]; md = lambda k: float(np.median([t[k] for t in ok])) if ok else None
    return dict(bg=bg.tolist(), gamma=gamma, light=L.tolist(), cells=T, **{k: md(k) for k in ("m", "m_lo", "m_hi", "mw")}, wedge=dict(log2H=wx.round(3).tolist(), R=wy.round(4).tolist()))


def engine(d, dT=0, grain=0):
    """每档灯一个引擎: 现行默认链, 光源 = 实测色温的黑体, 相机修正打开。"""
    from filmlab import camera, generation
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    generation.use("t62_base"); c = camera.for_raw(f"{d}/digital/P1480{RAW[2]}.RW2")
    return {k: Engine(Params(**{**recipe("cinestill_800t"), "camera": c, "timing": "frame", "roll": None, "grain": grain, "scene_lights": None, "scene_illuminant": f"BB{T + dT}"})) for k, T in CCT.items()}


def tone_of(f, kern="cos4"):
    t = fit_tone(f, np.arange(-1.5, 1.51, .5), kern); c = t["ev"]; t2 = fit_tone(f, (c - .25, c + .25), kern); t2["costs"] = {**t["costs"], **t2["costs"]}; return t2 if t2["cost"] < t["cost"] else {**t, "costs": t2["costs"]}


def report(f, t, q):
    r = lambda v: None if v is None else round(v, 2)
    print(f.sid, FRAMES[f.sid], f"曝光 {t['ev']:+.2f} 档 K/R/B {np.round(t['x'], 3).tolist()} 桌面 |ΔL| {t['dL']:.1f} 分段 {[r(b) for b in t['bias']]} | m {r(q['m'])} [{r(q['m_lo'])}, {r(q['m_hi'])}] 旁证 {r(q['mw'])} 有效格 {sum(c['ok'] for c in q['cells'])}", flush=True)


def main(d, out, sids):
    os.makedirs(out, exist_ok=True); geo = json.load(open(HERE / "geometry.json")); eng = engine(d); M, r = to_input(d); src, info = deglare(d); print("光源图", json.dumps(info, ensure_ascii=False), "线性回归残差", f"{r:.1e}", flush=True)
    for sid in sids or FRAMES:
        f = Frame(d, sid, src, M, geo, eng); t = tone_of(f); q = measure(f, t); json.dump(dict(sid=sid, level=FRAMES[sid], px=f.px, tone=t, **q), open(f"{out}/{sid}.json", "w"), ensure_ascii=False); report(f, t, q)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3:])
