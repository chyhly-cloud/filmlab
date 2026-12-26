"""T69 第 3 节 检验一: 夜景灯旁, 胶片收到的眩光是数码的几倍 (蓝层没有片基光晕, 是干净的眩光尺)。
FILMLAB_DATA=… python3 night_blue.py field EPFL目录 输出目录             → glare_<帧>.npz: 数码眩光 (相机原始三通道, 半尺寸), 灯的标号图, 每灯每通道的倍数
FILMLAB_DATA=… [SYN=0.25|1] [F0=0.25] python3 night_blue.py test 存档目录 眩光目录 输出.npz
  SYN = 用已知眩光倍数的合成扫描代替真实扫描 (有效性); F0 = 拟合影调时假设的倍数 (结果不应依赖它); FIELD = safe (safe_field.py 的保守场, 默认) 或 glare (第一次用的联立解场, 偏大约 2 倍)"""
import glob, os, sys, warnings
from dataclasses import replace
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0 / "tools/eval/t68"), str(R0 / "tools/eval"), str(R0)]
RING = ((90, 160), (160, 240), (240, 340), (340, 500), (500, 700))


def field(a_):
    """数码眩光 = A_c·r^-2 ⊗ (未过曝的画面 + 过曝灯实测的光通量), 三通道各自求解。"""
    d, out, sid = a_; import bulb, lampflux as lf; from scipy.ndimage import binary_dilation, uniform_filter; from filmlab import generation, rawio
    generation.use("t62_base"); p = f"{d}/digital/P1480{lf.RAWS[sid]}.RW2"; a, s = bulb.raw_half(p); first = lambda q: (q[0] if isinstance(q, tuple) else q).astype(float)
    rec, clip = first(rawio.load_raw(p, max_size=4000, denoise_raw=False, seed=0)), first(rawio.load_raw(p, max_size=4000, highlights="clip", denoise_raw=False)); ok = ~s.any(-1) & (a.max(-1) > .02) & (a.max(-1) < .3); M = np.linalg.lstsq(a[ok], clip[ok], rcond=None)[0].T
    ex = np.maximum((rec - clip) @ np.linalg.inv(M).T, 0); sat = s.any(-1); near = binary_dilation(sat); g, T, L = np.zeros(a.shape), [], None
    for c in range(3):
        e = np.where(near, ex[..., c], 0) + 1e-9 * sat; S = lf.Scene(e, sat, c); K = lf.field(np.minimum(a[..., c], 1), c); o, x = S.solve(S.sample(uniform_filter(a[..., c], 5)), S.sample(K)); X = np.ones(S.L.max() + 1); X[S.id] = x; g[..., c] = K + lf.field(e * X[S.L], c); T.append(S.table(o)); L = S.L
    np.savez_compressed(f"{out}/glare_{sid}.npz", g=g.astype(np.float32), raw=a.astype(np.float32), L=L.astype(np.int32), M=M, **{f"T{c}": T[c] for c in range(3)}); return sid


def setup(tr, gl, sid):
    """→ 引擎, 像素 µm, 真实扫描, 场景曝光 S (去眩光), 眩光曝光 V, 灯标号图, 灯表 (绿通道)。"""
    from filmlab import camera, film, generation, lights, rawio; from filmlab.engine import Engine, Params; from filmlab.recipes import recipe; from skimage.transform import resize; import oracle_timing as ot
    generation.use("t62_base"); Z = np.load(glob.glob(f"{tr}/{sid}_*.npz")[0]); inp, px, real = Z["inp"].astype(float), float(Z["px_um"]), Z["real"].astype(float); e = Engine(Params(**{**recipe("cinestill_800t"), "camera": camera.for_raw(ot.sources(sid)[0]), "timing": "frame", "roll": None, "grain": 0})); e.px_um = px
    G = np.load(f"{gl}/{os.environ.get('FIELD', 'safe')}_{sid}.npz"); h, w = inp.shape[:2]; k = 10.0 ** rawio.SESSION_LOG_SCALE; v = np.maximum(resize(G["g"].astype(float) @ G["M"].T * k, (h, w, 3), order=1, anti_aliasing=True), 0); ref = resize(G["raw"].astype(float) @ G["M"].T * k, (h, w, 3), order=1, anti_aliasing=True)
    H = lambda x: film.emulsion_scatter(e._expose_mixed(x)[0] * 2.0 ** e.p.exposure_ev, px); full = 10.0 ** (Z["logH"].astype(float) - (e.log_k - e.e.speed_loss + e.layer_cal)) * (1 - Z["halo_frac"].astype(float)); H1 = H(inp); m = np.isfinite(full).all(-1); chk = float(np.median(np.abs(np.log2(np.maximum(H1[m], 1e-6) / np.maximum(full[m], 1e-6))))); d = (inp > .01).all(-1) & (inp < .5).all(-1); chk2 = float(np.median(ref[d] / inp[d]))
    il, fe = lights.illumination_map, lights.feasibility; f_ = max(1, int(max(h, w) / 400)); sm = inp[::f_, ::f_]; sc = .08 * max(sm.shape[:2]); c_ = il(sm, sc), fe(sm, sc); lights.illumination_map, lights.feasibility = (lambda *a: c_[0]), (lambda *a, **k: c_[1])      # 光源分区沿用原图, S 与 V 才可相加
    S = H(np.maximum(inp - v, 1e-4 * np.maximum(inp, 0))); lights.illumination_map, lights.feasibility = il, fe; s = w / G["L"].shape[1]; yy, xx = np.mgrid[:h, :w]; Lm = G["L"][np.clip(((yy + .5) / s).astype(int), 0, G["L"].shape[0] - 1), np.clip(((xx + .5) / s).astype(int), 0, G["L"].shape[1] - 1)]; return e, px, inp, real, S, np.maximum(H1 - S, 0), Lm, G["T1"], (chk, chk2)


def job(a):
    tr, gl, sid, syn, f0 = a; import night_test as nt; from filmlab import film; from scipy.ndimage import distance_transform_edt as edt, gaussian_filter; from scipy.signal import fftconvolve
    e, px, inp, real, S, V, Lm, T, chk = setup(tr, gl, sid); h, w = Lm.shape; src = np.clip(e._halo_source(e.halo, e.p.camera.observe(inp, e._scene_spec)), 0, None)[..., 0]; n, rho, amp = nt.KER["旧"]; K = amp * film.layer_halation_kernel(px, replace(e.v, forward=n), rho); m = K.shape[0] // 2; B = np.maximum(fftconvolve(np.pad(src, m, mode="edge"), K, mode="valid"), 0)[..., None] * np.array([1, nt.GAM, 0])
    dist, ix = edt(Lm == 0, return_indices=True); own = Lm[ix[0], ix[1]]; dist = dist * px; H = S + f0 * V + B; sm = np.hypot(*np.gradient(gaussian_filter(np.log2(np.maximum(H[..., 1], 1e-5)), 1))) < .12; inv, ev, x0, dL, fwd = nt.tone(e, px, H, real, (dist > 700) & np.isfinite(real).all(-1) & sm)
    if syn: q = (S + syn * V + B).reshape(-1, 3); real = np.where(np.isfinite(real), np.concatenate([fwd(q[i:i + 200000]) for i in range(0, len(q), 200000)]).reshape(real.shape), np.nan)
    idx = np.argsort(own.ravel(), kind="stable"); st = np.searchsorted(own.ravel()[idx], np.arange(Lm.max() + 2)); fl = lambda q: q.reshape(h * w, -1)[idx]; dd, R, SS, VV, BB = fl(dist)[:, 0], fl(real), fl(S), fl(V), fl(B); o = []
    for t in T:
        j = int(t[0]); an = np.log2(max(t[6], 1e-3) / max(t[5], 1e-3)) if np.isfinite(t[4]) else 9
        if j > Lm.max(): continue
        sl = slice(st[j], st[j + 1])
        for i, (u, v) in enumerate(RING):
            q = (dd[sl] >= u) & (dd[sl] < v) & np.isfinite(R[sl]).all(-1)
            if q.sum() < 8: continue
            r, s_, v_, b_ = (np.median(y[sl][q], 0) for y in (R, SS, VV, BB)); z = inv(r, s_ + f0 * v_ + b_); o.append((j, t[2], i, *r, *z, *s_, *v_, *b_, float(np.isfinite(t[4]) and an <= 1 and t[2] >= 160)))
    return sid, ev, x0, dL, chk, np.array(o)
# 每行: 0 灯 1 直径 2 环 3–5 扫描 6–8 反解曝光 9–11 场景 (去眩光) 12–14 数码眩光 15–17 旧核光晕 18 光通量测得且各向同性


def perlamp(A, lim=.75):
    """每盏灯: 各环 f_B 的中位。只用眩光不小于场景一半、蓝色编码值 < lim 的环。"""
    enc = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055); q = (A[:, 18] == 1) & (A[:, 14] >= .5 * A[:, 11]) & (enc(A[:, 5]) < lim); o = []
    for j in np.unique(A[q, 0]): a = A[q & (A[:, 0] == j)]; o.append((j, a[0, 1], np.median((a[:, 8] - a[:, 11]) / a[:, 14]), len(a)))
    return np.array(o).reshape(-1, 4)


if __name__ == "__main__":
    import multiprocessing as mp; import night_test as nt; mode = sys.argv[1]; F = nt.JUDGE + nt.REPORT
    if mode == "field":
        with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
            for s in p.imap(field, [(*sys.argv[2:4], s) for s in F]): print("done", s, flush=True)
        sys.exit()
    tr, gl, out = sys.argv[2:5]; syn, f0 = float(os.environ.get("SYN", 0)), float(os.environ.get("F0", .25)); D = {}
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as p:
        for sid, ev, x0, dL, chk, o in p.imap(job, [(tr, gl, s, syn, f0) for s in F]): D[sid] = o; print(f"{sid} 曝光 {ev:+.2f} 档 K/R/B {np.round(x0, 3).tolist()} |ΔL| {dL:.1f} 核对 S1 {chk[0]:.3f} 档, 输入 {chk[1]:.2f} 环 {len(o)}", flush=True)
    np.savez(out, **D); rng = np.random.default_rng(0)
    for nm, fr in (("判定 6 帧", nt.JUDGE), ("只报告", nt.REPORT)):
        P = [(s, perlamp(D[s])) for s in fr]; v = np.concatenate([p[:, 2] for _, p in P]); print(nm, "灯", len(v), " ".join(f"{s}: " + ",".join("%.2f" % t for t in p[:, 2]) for s, p in P if len(p)))
        if len(v) >= 3: bs = np.array([np.median(rng.choice(v, len(v))) for _ in range(4000)]); print(f"   f_B 中位 {np.median(v):.2f} 95% [{np.quantile(bs, .025):.2f}, {np.quantile(bs, .975):.2f}]")
