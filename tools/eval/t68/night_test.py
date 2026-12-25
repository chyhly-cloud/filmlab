"""T68 第 11 节: 夜景支持哪个光晕核。胶片红晕 h (整条显影 + 扫描链的三维反解) ÷ 预测 P (数码眩光测得的灯光通量 ⊗ 核)。
FILMLAB_DATA=… [SYN=1] python3 night_test.py 存档目录 通量目录 输出目录
  存档 = t32_epfl_trace.py 的 t62_base (CAMERA=1); 通量 = lampflux.py night 的 flux_<帧>.npz。
  SYN=1: 模型自己的成片冒充真实扫描, 灯按先验 (x = 1) → 旧核应得 Q = 1。
  SYN=旧 / SYN=新: 扫描换成 "该核 + 实测通量" 的合成值 (曝光与光号取自真实帧的拟合) → 该核应得 Q = 1; 查亮灯旁饱和的环被排除是否带来偏差。"""
import glob, os, sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(Path(__file__).resolve().parent), str(R0 / "tools/eval"), str(R0)]
KER = {"旧": (4.0, .094, 1.0), "新": (4.0, .341, .303)}                       # (n, ρ, 总能量倍数)
RING = ((90, 160), (160, 240), (240, 340), (340, 500), (500, 700)); GAM = .066  # 离灯 µm; 绿层光晕 ÷ 红层光晕
JUDGE = ("R1-00-1", "R1-01-2", "R1-02-3", "R1-04-5", "R1-05-6", "R1-06-7"); REPORT = ("R1-03-4", "R1-07-8")


def tone(e, px, H, real, tab):
    """远离灯的平滑处: 拟合这一帧的曝光 (档) 与光号 K R B → 反解函数 (扫描 RGB, 先验曝光) → 三层曝光。"""
    import bulb, oracle_timing as ot
    from scipy.interpolate import RegularGridInterpolator
    from scipy.optimize import least_squares
    f = type("F", (), dict(eng=e, px=px))(); dn = lambda q: bulb.Frame.dn_of(f, q); rc, hc = bulb.cells(np.nan_to_num(real), tab, 4), bulb.cells(H, tab, 4); L = ot.lab_lin(rc); rg = np.random.default_rng(0)
    pick = np.concatenate([rg.permutation(np.where((L[:, 0] >= a) & (L[:, 0] < a + 5))[0])[:120] for a in range(2, 98, 5)]); hc, L = hc[pick], L[pick]
    def out(q, x): e.scanner.timing = bulb.timing(e, x); return e.scanner.to_rgb(q)
    best = None
    for ev in np.arange(-2.0, 3.01, .25):
        d = dn(2.0 ** ev * hc); r = lambda x: np.nan_to_num(ot.lab_lin(out(d, x)) - L, nan=50.0); q = min((least_squares(lambda x: r(x).ravel(), [k0, 0, 0], loss="soft_l1", f_scale=3.0) for k0 in (0.0, -.3, .3)), key=lambda q: q.cost)
        if best is None or q.cost < best[0]: best = (q.cost, ev, q.x, float(np.median(np.abs(r(q.x)[:, 0]))))
    _, ev, x0, dL = best; ev += float(os.environ.get("DEV", 0)); g = np.arange(-9, 5.01, .4); G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    if os.environ.get("DEV"): d = dn(2.0 ** ev * hc); x0 = least_squares(lambda x: np.nan_to_num(ot.lab_lin(out(d, x)) - L, nan=50.0).ravel(), x0, loss="soft_l1", f_scale=3.0).x
    tb = np.clip(out(dn(2.0 ** G), x0), 0, 1) ** (1 / 2.2); I = RegularGridInterpolator((g, g, g), tb.reshape(len(g), len(g), len(g), 3), bounds_error=False, fill_value=None)
    def inv(c, h0):
        c = np.clip(c, 0, 1) ** (1 / 2.2); z = np.clip(np.log2(np.maximum(h0, 2.0 ** -8.9) * 2.0 ** ev), -8.9, 4.9); st = (z, G[((tb - c) ** 2).sum(1).argmin()])
        q = min((least_squares(lambda u: np.r_[(I(np.clip(u, -9, 5))[0] - c) * 100, .03 * (u - z)], np.clip(u0, -8.95, 4.95), bounds=([-9] * 3, [5] * 3), diff_step=1e-3) for u0 in st), key=lambda q: q.cost); return 2.0 ** q.x / 2.0 ** ev
    return inv, ev, x0, dL, lambda q: out(dn(2.0 ** ev * q), x0)


def job(a):
    tr, fl, sid, syn = a
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
    from scipy.signal import fftconvolve
    from filmlab import camera, film, generation, rawio
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    import oracle_timing as ot
    generation.use("t62_base"); Z = np.load(glob.glob(f"{tr}/{sid}_*.npz")[0]); inp = Z["inp"].astype(float); px = float(Z["px_um"]); real = np.where(np.isfinite(Z["real"]), Z["out"] if syn == "1" else Z["real"], np.nan).astype(float); rawp = ot.sources(sid)[0]
    e = Engine(Params(**{**recipe("cinestill_800t"), "camera": camera.for_raw(rawp), "timing": "frame", "roll": None, "grain": 0})); e.px_um = px; clip = rawio.load_raw(rawp, max_size=1400, highlights="clip"); clip = np.minimum((clip[0] if isinstance(clip, tuple) else clip) * 10.0 ** rawio.SESSION_LOG_SCALE, inp)
    src = lambda x: np.clip(e._halo_source(e.halo, e.p.camera.observe(x, e._scene_spec)), 0, None)[..., 0]; Sc = src(clip); Sx = np.maximum(src(inp) - Sc, 0)
    H0 = 10.0 ** (Z["logH"].astype(float) - (e.log_k - e.e.speed_loss + e.layer_cal)) * (1 - Z["halo_frac"].astype(float))      # 存档 logH 已含感光度系数, 换回 _expose_lin 的单位
    F = np.load(f"{fl}/flux_{sid}.npz"); T, x = F["T"], F["xall"]; h, w = Sc.shape; s = w / F["L"].shape[1]; yy, xx = np.mgrid[:h, :w]; Lm = F["L"][np.clip(((yy + .5) / s).astype(int), 0, F["L"].shape[0] - 1), np.clip(((xx + .5) / s).astype(int), 0, F["L"].shape[1] - 1)]
    dist, ix = edt(Lm == 0, return_indices=True); own = Lm[ix[0], ix[1]]; dist = dist * px; Sm = Sx * np.where(dist < 3 * px, np.ones_like(x)[own] if syn == "1" else x[own], 1.0); B = {}
    for k, (n, rho, amp) in KER.items(): K = amp * film.layer_halation_kernel(px, replace(e.v, forward=n), rho); m = K.shape[0] // 2; cv = lambda q: np.maximum(fftconvolve(np.pad(q, m, mode="edge"), K, mode="valid"), 0); B[k] = (cv(Sc), cv(Sx), cv(Sm))
    sm = np.hypot(*np.gradient(gaussian_filter(np.log2(np.maximum(H0[..., 1], 1e-5)), 1))) < .12; inv, ev, x0, dL, fwd = tone(e, px, H0 + (B["旧"][0] + B["旧"][1])[..., None] * np.array([1, GAM, 0]), real, (dist > 700) & np.isfinite(real).all(-1) & sm)
    if syn in KER:                                                                   # 合成: 直接曝光 + 该核的光晕 (红层, 绿层按 GAM), 逐像素过同一条链
        q = (H0 + (B[syn][0] + B[syn][2])[..., None] * np.array([1, GAM, 0])).reshape(-1, 3); real = np.where(np.isfinite(real), np.concatenate([fwd(q[i:i + 200000]) for i in range(0, len(q), 200000)]).reshape(real.shape), np.nan)
    idx = np.argsort(own.ravel(), kind="stable"); st = np.searchsorted(own.ravel()[idx], np.arange(len(x) + 1)); fl_ = lambda q: q.reshape(h * w, -1)[idx]; dd, R, HH, P = fl_(dist)[:, 0], fl_(real), fl_(H0), fl_(np.stack([q for k in KER for q in B[k]], -1)); o = []
    for t in T:
        j = int(t[0]); sl = slice(st[j], st[j + 1]); c = Lm == j
        if not c.any(): continue
        c0 = np.median(H0[c], 0); rl = float(np.clip(c0[0] / max(c0[1], 1e-6), .3, 6))
        for i, (u, v) in enumerate(RING):
            q = (dd[sl] >= u) & (dd[sl] < v) & np.isfinite(R[sl]).all(-1)
            if q.sum() < 8: continue
            rr, h0 = np.median(R[sl][q], 0), np.median(HH[sl][q], 0); z = inv(rr, h0); hx = ((z[0] - h0[0]) - rl * (z[1] - h0[1])) / max(1 - GAM * rl, .5); o.append((j, t[2], i, *rr, *z, *h0, rl, hx, *np.median(P[sl][q], 0), t[4], t[5], t[6], t[8]))
    return sid, ev, x0, dL, np.array(o)
# 每行: 0 灯 1 直径 2 环 3–5 扫描 6–8 反解曝光 9–11 直接曝光 12 灯色 R/G 13 h | 旧核 14 已知 15 先验 16 实测通量 | 新核 17 18 19 | 20 x 21 22 四分位 23 上限


def perlamp(D, k):
    """每盏灯: 三个环 (90–340 µm) h ÷ P 的中位。"""
    c = {"旧": (14, 16), "新": (17, 19)}[k]; o = []
    for key in np.unique(D[:, [-1, 0]], axis=0):
        q = (D[:, -1] == key[0]) & (D[:, 0] == key[1]) & (D[:, 2] < 3) & (D[:, 3] < .95)
        if q.sum() >= 2: o.append((*key, D[q][0, 1], np.median(D[q, 13] / (D[q, c[0]] + D[q, c[1]])), D[q][0, 20], np.log2(max(D[q][0, 22], 1e-3) / max(D[q][0, 21], 1e-3))))
    return np.array(o)


if __name__ == "__main__":
    import multiprocessing as mp; tr, fl, out = sys.argv[1:4]; syn = os.environ.get("SYN", ""); D = {}
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for sid, ev, x0, dL, o in p.imap(job, [(tr, fl, s, syn) for s in JUDGE + REPORT]): D[sid] = o; print(f"{sid} 曝光 {ev:+.2f} 档 K/R/B {np.round(x0, 3).tolist()} |ΔL| {dL:.1f} 环 {len(o)}", flush=True)
    np.savez(f"{out}/night_test{'_syn' + syn if syn else ''}{os.environ.get('DEV', '')}.npz", **D)
    for nm, S in (("判定 6 帧", JUDGE), ("只报告", REPORT)):
        A = np.concatenate([np.c_[D[s], np.full(len(D[s]), i)] for i, s in enumerate(S)])
        for k in KER:
            L = perlamp(A, k); ok = (L[:, 2] >= 160) & (np.isfinite(L[:, 4]) & (L[:, 5] <= 1) if syn != "1" else True); rng = np.random.default_rng(0)      # 第 11.2 节: 直径 ≥ 160 µm, 扇区四分位差 ≤ 1 档
            for lb, a, b in (("160–900 µm (判定)", 160, 900), ("160–400", 160, 400), ("400–900", 400, 900), ("≥ 900", 900, 1e9)):
                v = L[ok & (L[:, 2] >= a) & (L[:, 2] < b), 3]
                if len(v) >= 3: bs = np.array([np.median(rng.choice(v, len(v))) for _ in range(2000)]); print(f"{nm} {k}核 {lb:16s} n {len(v):3d} Q {np.median(v):.2f} 95% [{np.quantile(bs, .025):.2f}, {np.quantile(bs, .975):.2f}] 四分位 [{np.quantile(v, .25):.2f}, {np.quantile(v, .75):.2f}] log2 {np.log2(max(np.median(v), 1e-3)):+.2f}")
            if syn != "1" and len(L): print("   逐盏", k, " ".join(f"{S[int(t[0])]}/{t[2]:.0f}µm x{t[4]:.1f} Q{t[3]:.2f}" for t in L[ok]))
