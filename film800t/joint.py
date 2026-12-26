"""T73 §5.11 / 5.13: 用柯达对 5219 公布的全部测量 (特性曲线、摄影 MTF、48 µm 颗粒度, 加同类片的层间效应) 联合反推离样品 200 最近的配方。
A 阶段没有任何真实 800T 照片参与; 光晕能量只作预测, 连同由协方差传播的误差一起给出。B 阶段 (HALO=1) 把 T68 实测的光晕能量加为一个数据。
    FILMLAB_DATA=… [HALO=1] python3 -m film800t.joint 轮数 配方名 [起点配方名] """
import json, os, sys, time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import develop as V, identify as I, image as M, optics as O, recipe as R

SILVER = {"R": (2.47, .22), "G": (2.37, .18), "B": (1.40, .33)} if os.environ.get("SILVER") == "1" else {}          # T75 第 7 节: 每个记录的总银 g/m² (柯达公开配方的几何平均, 对数标准差)
USE_HALO = os.environ.get("HALO") == "1"                                                # B 阶段
WL = tuple(range(400, 661, 20)) + (670, 680, 690, 700, 710, 720, 740); ROOT = Path(__file__).resolve().parents[1]
LAY = ("快青", "中青", "慢青", "快品", "中品", "慢品", "快黄", "慢黄"); REC = ("R", "G", "B")
F_MTF = np.array([5, 10, 20, 30, 40, 50, 60, 70.])
MTF = np.array([[1.04, 1.04, .977, .867, .700, .590, .504, .435], [1.04, 1.04, .986, .867, .663, .520, .429, .350], [1.02, 1.00, .786, .573, .427, .322, .254, .202]])          # 官方 [O], 数字化见 T41 第 2.2 节
G_STOPS = (-3, 0, 2, 4); G_F = np.array([1.5, 5, 10, 16, 23.])
SD = dict(curve=.03, mtf=.04, grain=.10, inter=I.INTERIMAGE_SD)
RINGS = np.array([0, 30, 60, 150, 250, 400, 600, 1000, 3001.]); HALO = np.log(.039); SD_HALO = np.log(1.17); T_LAMP = 2830          # T68 实测: 返回 ÷ 直接 (0.034–0.046), 灯丝色温

# (名称, 先验中心, 标准差, 是否改变光学)
SPEC = [("k_d", np.log(.005), 1.5, 0), ("i50", np.log(5e-4), 2, 0), ("k_s", np.log(5e2), 2, 0), ("d_i", np.log(2.), .7, 0), ("k_y", np.log(.45), .35, 0), ("qe", np.log(V.QE), .4, 0), ("sig_q", np.log(.8), .5, 0), ("t", 0., .15, 1)] \
    + [(f"D {l}", 0., .3 if l == "快黄" else .2, 1) for l in LAY] + [(f"Ag {l}", 0., .25, 1) for l in LAY] + [(f"亚微米 {l} {i + 1}", -1., 2., 1) for l in I.LAYERS3 for i in range(2)] \
    + [(f"成色剂 {q}", 0., .3, 0) for q in "CMY"] + [(f"产率 {q}", np.log(m), s, 0) for q, m, s in (("C", .85, .2), ("M", .6, .35), ("Y", .9, .15))] + [(f"DIR {q}", 0., .4, 0) for q in "CMY"] + [(f"吸收染料 {q}", np.log(.03), 1.2, 1) for q in REC] \
    + [("混入", np.log(.025), .7, 1), ("粗糙", np.log(1.35), .25, 1), ("红染料峰位", 0., 1., 1), ("红染料长边", np.log(25.), .25, 1), ("红边", 0., 1., 1)]                  # 5.13: 峰位 655 + 10·x nm, 官方红边读图误差 2·x nm
if USE_HALO: SPEC.append(("洗剩", 0., 1.5, 1))                                              # 5.18: 800T 里吸收染料剩下的比例 = 1 / (1 + e^-x)
NAMES = [s[0] for s in SPEC]; PRIOR = np.array([s[1] for s in SPEC]); WIDTH = np.array([s[2] for s in SPEC], float); OPT = np.array([bool(s[3]) for s in SPEC]); IX = {n: i for i, n in enumerate(NAMES)}


def build(v):
    """参数 → dict(stack, absorber, kin, film 的其余参数)"""
    g = lambda n: float(np.exp(v[IX[n]])); a = lambda n: I.AG_MAX / (1 + np.exp(-v[IX[n]])); out = []
    for l in R.STACK:
        c = l.crystals
        if l.name in LAY: c = tuple(replace(x, D=x.D * g(f"D {l.name}"), ag=x.ag * g(f"Ag {l.name}"), t=x.t * g("t")) for x in c)
        if l.name in R.SUBMICRON: q, d, i = R.SUBMICRON[l.name]; c = c + tuple(R.Crystal(f"亚微米{q}{k + 1}", q, d[k], 0, a(f"亚微米 {l.name} {k + 1}"), i) for k in range(2))
        out.append(replace(l, crystals=c))
    return dict(stack=tuple(out), absorber={**{q: g(f"吸收染料 {q}") for q in REC}, "shape": {"R": (655. + 10 * float(v[IX["红染料峰位"]]), O.ABSORBER["R"][1], g("红染料长边"))}}, optics=dict(impurity=g("混入"), rough=g("粗糙")), wash=float(1 / (1 + np.exp(-v[IX["洗剩"]]))) if "洗剩" in IX else 1.0, edge=2 * float(v[IX["红边"]]), kin=V.Kinetics(k_d=g("k_d"), i50=g("i50"), k_s=g("k_s"), d_i=g("d_i"), k_y=g("k_y")),
                film=dict(sig_q=g("sig_q"), qe=g("qe"), load=tuple(g(f"成色剂 {q}") for q in "CMY"), gain=tuple(g(f"产率 {q}") for q in "CMY"), dir=tuple(g(f"DIR {q}") for q in "CMY")))


# ---------------------------------------------------------------- 光学 --
def _optics_job(a):
    """一组波长 × 全部变体 → (变体, 波长, 类, 1 + 频率 + 环): 直接吸收的光子数, 它在各频率的调制, 返回光在各环的吸收"""
    wl, variants, photons = a; out = []
    for st, ab, kw, shapes in variants:
        o = []
        for lam in wl: H = O.trace(int(lam), photons, seed=int(lam), stack=st, absorber=ab, shapes=shapes, **kw)["hist"]; h = H[:, 0]; c = np.cumsum(np.c_[np.zeros(len(H)), H[:, 1]], 1); o.append(np.c_[h.sum(1), [O.mtf(x, F_MTF) * x.sum() if x.sum() > 0 else 0 * F_MTF for x in h], np.diff([np.interp(RINGS, np.r_[O.EDGES, 3001.], y) for y in c], axis=1)])
        out.append(o)
    return np.array(out)


def shift_shape(shapes, e0, e1):
    """染料光谱形状 (在红边 e0 下自洽) → 红边 e1 下的形状"""
    if not shapes or e0 == e1: return shapes
    w, y = shapes["R"]; W = O.official_sensitivity(edge=e0)[0]; a, b = (np.interp(w, W, O.official_sensitivity(edge=e)[1][:, 0]) for e in (e0, e1)); return {**shapes, "R": (w, y * b / np.maximum(a, 1e-9))}


def optics(pool, builds, shapes, photons):
    """builds[0] 是形状自洽的那一个。B 阶段在最后一维再接上吸收染料只剩 wash 倍时的同样一组数 (只算 ≥ 600 nm)"""
    A = _optics(pool, builds, shapes, photons, WL)
    if not USE_HALO: return A
    red = [i for i, l in enumerate(WL) if l >= 600]; B = A.copy(); B[:, red] = _optics(pool, [dict(b, absorber={k: x if k == "shape" else x * b["wash"] for k, x in b["absorber"].items()}) for b in builds], shapes, photons, [WL[i] for i in red]); return np.concatenate([A, B], -1)


def _optics(pool, builds, shapes, photons, WL):
    sub = [WL[i::4] for i in range(4)]; va = [(b["stack"], b["absorber"], b["optics"], shift_shape(shapes, builds[0]["edge"], b["edge"])) for b in builds]; r = pool.map(_optics_job, [(s, va, photons) for s in sub], chunksize=1); n = min(x.shape[2] for x in r); out = np.empty((len(builds), len(WL), n, r[0].shape[3]))
    for i, q in enumerate(r): out[:, i::4] = q[:, :, :n]
    return out


def class_names(stack): return [c.name for l in stack for c in l.crystals if c.t] + [c.name for l in stack for c in l.crystals if not c.t]


def condense(b, A, T=3200):
    """(波长, 类, 1 + 频率) → 每 lx·s 每颗晶体吸收的光子数, 各类晶体的光学 MTF"""
    w = np.array(WL, float); q = np.einsum("l,lcf->cf", I.photons_per_lxs(w, T) * np.gradient(w), A); cr = I.crystals(b["stack"]); ab, m = {}, {}
    for n, x in zip(class_names(b["stack"]), q):
        if cr[n].record: ab[n] = float(x[0] / max(R.number_density(cr[n]), 1e-12)); m[n] = x[1:1 + len(F_MTF)] / max(x[0], 1e-30)
    return ab, m


def halo(b, A, T=T_LAMP, layer="快青"):
    """→ (ln(返回 ÷ 直接), 各环的份额), 与 T68 的实测同一定义: 红记录在暗处 (快层) 的光晕能量"""
    w = np.array(WL, float); q = np.einsum("l,lf->f", I.photons_per_lxs(w, T) * np.gradient(w), A[:, class_names(b["stack"]).index(layer)]); q = q[-(len(F_MTF) + len(RINGS)):]; r = q[1 + len(F_MTF):]; return float(np.log(max(r.sum(), 1e-12) / q[0])), r / max(r.sum(), 1e-12)


def reshape(b, A, shapes):
    """染料光谱形状走一步不动点: 快层直接吸收随波长的形状 → 官方光谱感光度 (optics.solve 的同一规则)"""
    W, s = O.official_sensitivity(edge=b["edge"]); wl = np.array(WL); n = class_names(b["stack"]); new, err = {}, []
    for c, q in enumerate(O.RECORDS):
        got = A[:, n.index({"R": "快青", "G": "快品", "B": "快黄-平板"}[q]), 0]; want = np.interp(wl, W, s[:, c]); band = (wl >= O.BANDS[q][0]) & (wl <= O.BANDS[q][1]) & (want > 1e-3); g, w = got / got[band].max(), want / want[band].max(); err.append(float(np.abs(g - w)[band].max()))
        ratio = np.clip(np.where(g > 1e-4, w / np.maximum(g, 1e-4), 1), .2, 5) ** .8; old = np.interp(wl[band], *(shapes[q] if shapes else (np.array([0., 1e4]), np.ones(2)))); new[q] = (wl[band].astype(float), old * ratio[band])
    return new, err


# ---------------------------------------------------------------- 观测量 --
@lru_cache(4)
def _dyes(agent):
    """现行链的染料光谱、片基与标准 Status M 响应"""
    from filmlab import generation
    before = generation.active(); generation.use("t62_base")
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe as rc
    from filmlab.stocks import WAVELENGTHS as W
    e = Engine(Params(**{**rc("cinestill_800t"), "process": "ECN-2" if agent == "CD-3" else "C-41", "roll": None, "grain": 0, "scene_lights": None, "exposure_ev": 0.0})); generation.use(before); d = json.load(open(ROOT / "tools/eval/t54/status_m.json")); w = np.arange(380, 781, 5.0)
    return e._dye_spectra(agent), np.stack([np.interp(W, *np.array(d[k]).T, left=0, right=0) for k in "rgb"], 1) * 10.0 ** -e.e.stock.base_density[:, None]


def status_m(D, agent="CD-3"):
    """峰值染料密度 (…, C M Y) → Status M 净密度"""
    S, m = _dyes(agent); return -np.log10(10.0 ** -((np.asarray(D, float) / I.PEAK) @ S.T) @ m / m.sum(0))


@lru_cache(1)
def official_grain():
    k = json.load(open(ROOT / "tools/eval/t45/k5219_gran.json")); return [(np.maximum.accumulate(np.array(k["density_" + c]) - k["density_" + c][0]) + 1e-9 * np.arange(len(k["logE"])), np.array(k["sigma_" + c])) for c in "RGB"]


def wave(film, k, S, f, p=V.ECN2, n=24, per=4):
    """S(x) 的函数 → 一排像素走显影; 返回 (像素, 3) 峰值密度与余弦"""
    px = 1000 / f / n; x = (np.arange(n * per) + .5) / n; c = np.cos(2 * np.pi * x)[None]; o = V.develop(film, S(c), k, p, px_um=px); return V.density(o).reshape(-1, 3), c[0], o


def amplitude(y, c, n=24): s = slice(n, 3 * n); return 2 * (y[s] * c[s, None]).mean(0)


def mtf(film, k, om, stop=1.0, mod=.5, freq=F_MTF):
    x = np.linspace(-9, 9, 145); D, _ = I.curve(film, k, x * np.log10(2)); neutral = status_m(D); H = 10.0 ** (stop * np.log10(2) + V.LOGH_0); dark = V.density(V.develop(film, film.silver({n: np.full(1, 1e-9) for n in film.absorbed}), k))[0]; out = []
    for i, f in enumerate(freq):
        D, c, o = wave(film, k, lambda c: film.silver({a: H * (1 + mod * om[a][i] * c) for a in film.absorbed}), f); D = D - dark; m = D.mean(0); D = m + (D - m) * V.cloud(film, k, V.ECN2, o, [f])[:, 0]; y = status_m(D)
        e = np.stack([2.0 ** np.interp(y[:, j], np.maximum.accumulate(neutral[:, j]) + 1e-9 * np.arange(len(x)), x) for j in range(3)], -1); out.append(amplitude(e, c) / e.mean(0) / mod)
    return np.array(out).T


def grain(film, k, stops=G_STOPS, p=V.ECN2, agent="CD-3", aperture=48.0):
    """48 µm 圆孔的 RMS (Status M) 与净密度: 每类晶体个数的起伏是白噪声, 经显影的线性响应 (含抑制剂横向扩散与染料云) 传到密度"""
    from scipy.special import j1
    pk = M.packing(film); dark = V.density(V.develop(film, film.silver({n: np.full(1, 1e-9) for n in film.absorbed}), k, p))[0]; f = np.linspace(.05, 45, 400); A = (2 * j1(np.pi * f * aperture / 1000) / (np.pi * f * aperture / 1000)) ** 2; sg, md = [], []
    for s in stops:
        H = 10.0 ** (s * np.log10(2) + V.LOGH_0); S0 = film.silver({n: np.full((1, 1), H) for n in film.absorbed}); D0, _, o0 = wave(film, k, lambda c: np.repeat(S0, c.shape[1], 1), 5.0); D0 = D0[0] - dark; J = np.array([(status_m(D0 + e) - status_m(D0 - e)) / .02 for e in .01 * np.eye(3)]); nps = np.zeros((len(G_F), 3)); cl = V.cloud(film, k, p, o0, G_F)
        for j, (_, c) in enumerate(film.classes):
            if S0[0, 0, j] < 1e-6: continue
            lam = film.absorbed[c.name] * H; P = S0[0, 0, j] / (c.ag / R.M_AG * 1e3); q = M.quantum_silver(c, lam, film.sig_q, film.qe) * R.RHO_AGBR / R.M_AGBR * 1e3 * (1 - P * (1 - pk[j]))
            for i, fi in enumerate(G_F): D, c_, _ = wave(film, k, lambda c_: S0 * (1 + .02 * c_[..., None] * (np.arange(S0.shape[-1]) == j)), fi, p, 16); nps[i] += ((amplitude(D, c_, 16) * cl[:, i] / (.02 * S0[0, 0, j])) @ J) ** 2 * q * S0[0, 0, j]
        sg.append([np.sqrt(np.trapezoid(np.interp(f, G_F, nps[:, c]) * A * 2 * np.pi * f, f) * 1e-6) for c in range(3)]); md.append(status_m(D0))
    return np.array(sg), np.array(md)


def make(b, ab): return V.Film(b["stack"], V.COUPLERS, ab, **b["film"]), b["kin"]


def observe(b, A):
    ab, om = condense(b, A); film, k = make(b, ab); D, g = I.curve_and_interimage(film, k); s, m = grain(film, k); o = np.array([[np.interp(m[i, c], *official_grain()[c]) for c in range(3)] for i in range(len(m))]); return dict(curve=D, inter=g, mtf=mtf(film, k, om), grain=s, grain_official=o, halo=halo(b, A))


def total_silver(stack): return {q: sum(c.ag for l in stack for c in l.crystals if c.record == q) for q in REC}


def residual(v, q): return np.r_[[np.log(total_silver(build(v)["stack"])[c] / m) / s for c, (m, s) in SILVER.items()], ((q["curve"] - I.official()) / SD["curve"]).ravel() * np.sqrt(8 / len(I.X)), ((q["mtf"] - MTF) / SD["mtf"]).ravel(), (np.log(q["grain"] / q["grain_official"]) / SD["grain"]).ravel(), (q["inter"] - I.INTERIMAGE) / SD["inter"], *([(q["halo"][0] - HALO) / SD_HALO] if USE_HALO else []), (v - PRIOR) / WIDTH]


def _obs_job(a): q = observe(build(a[0]), a[1]); return residual(a[0], q), q["halo"][0]


def errors(q):
    """四类数据的加权误差 (÷ 容许误差, 均方根)"""
    n = lambda x: float(np.sqrt(np.mean(np.square(x)))); return dict(曲线=n((q["curve"] - I.official()) / SD["curve"]), MTF=n((q["mtf"] - MTF) / SD["mtf"]), 颗粒=n(np.log(q["grain"] / q["grain_official"]) / SD["grain"]), 层间=n((q["inter"] - I.INTERIMAGE) / SD["inter"]))


SHOW_HALO = USE_HALO                                                                    # A 阶段反推途中不显示光晕, 锁定后才看


def report(v, q, head=""):
    e = errors(q); print(head, "加权误差", {a: round(x, 2) for a, x in e.items()}, "| 先验 %.2f" % np.sqrt(np.mean(((v - PRIOR) / WIDTH) ** 2)), *(["光晕 %.4f" % np.exp(q["halo"][0])] if SHOW_HALO else []), flush=True)


def identify(rounds=8, photons=50_000, v=None, verbose=True):
    """→ 参数, 观测量, 染料光谱形状, 光学表, (光晕能量对参数的导数, 参数的协方差)"""
    from multiprocessing import get_context
    _dyes("CD-3"); official_grain(); I.official(); O.official_sensitivity(); O.mask_density(); v = PRIOR.copy() if v is None else np.asarray(v, float); lam = 1.0; shapes = None; step = np.where(OPT, .5, .1) * WIDTH; post = None
    with get_context("fork").Pool(4) as pool:
        for i in range(3): b = build(v); A = optics(pool, [b], shapes, photons)[0]; shapes, err = reshape(b, A, shapes)
        A = optics(pool, [build(v)], shapes, 2 * photons)[0]; q = observe(build(v), A); r = residual(v, q); report(v, q, "起点")
        for it in range(rounds + 1):
            t = time.time(); var = [v + step * (np.arange(len(v)) == i) for i in np.where(OPT)[0]]; AA = optics(pool, [build(v)] + [build(x) for x in var], shapes, photons); jobs, j = [(v, AA[0])], 1
            for i in range(len(v)): x = v + step * (np.arange(len(v)) == i); jobs.append((x, AA[j] if OPT[i] else AA[0])); j += OPT[i]
            o = pool.map(_obs_job, jobs, chunksize=2); J = np.stack([(o[i + 1][0] - o[0][0]) / step[i] for i in range(len(v))], 1); jh = np.array([(o[i + 1][1] - o[0][1]) / step[i] for i in range(len(v))]); JW = J * WIDTH; post = (jh * WIDTH, np.linalg.inv(JW.T @ JW))
            if it == rounds: break
            for tr in range(5):
                d = -np.linalg.solve(JW.T @ JW + lam * np.eye(len(v)), JW.T @ r); d *= min(1, 1.5 / np.abs(d).max()); n = v + WIDTH * d; bn = build(n); An = optics(pool, [bn], shift_shape(shapes, build(v)["edge"], bn["edge"]), 2 * photons)[0]; qn = observe(bn, An); rn = residual(n, qn)
                if (rn ** 2).sum() < (r ** 2).sum(): lam = max(lam / 4, .05); break
                lam *= 5
            else: print("没有更好的一步, 停"); break
            gain = (r ** 2).sum() - (rn ** 2).sum(); sh = shift_shape(shapes, build(v)["edge"], bn["edge"]); v, q = n, qn; shapes, err = reshape(bn, An, sh); A = optics(pool, [bn], shapes, 2 * photons)[0]; q = observe(bn, A); r = residual(v, q)
            if verbose: report(v, q, f"第 {it + 1} 轮 总 {(r ** 2).sum():.0f} (降 {gain:.0f}, λ {lam:.2g}, 光谱 {np.round(err, 2).tolist()}, {time.time() - t:.0f} s)")
    return v, q, shapes, A, post


def show(v, q):
    print("离先验 (标准差):", {n: round(float(x), 1) for n, x in zip(NAMES, (v - PRIOR) / WIDTH) if abs(x) > .7}); b = build(v)
    for l in b["stack"]:
        if l.crystals: print("  ", l.name, "; ".join(f"{c.name} {c.D:.2f}×{c.t:.3f} {c.ag:.3f} g" if c.t else f"{c.name} {c.D:.2f} {c.ag:.3f} g" for c in l.crystals))
    print("   总银", {a: round(x, 2) for a, x in total_silver(b["stack"]).items()}); print("   800T 里吸收染料剩下", round(b["wash"], 3)); print("   吸收染料", {a: round(x, 3) for a, x in b["absorber"].items() if a != "shape"}, "红染料 峰位 / 短波半宽 / 长波半宽 nm", [round(x, 1) for x in b["absorber"]["shape"]["R"]], b["kin"], {a: np.round(x, 2).tolist() for a, x in b["film"].items()}); print("曲线 C M Y 预测 − 官方 (−6…+8 档, 每 2 档)", (q["curve"] - I.official())[4::4].round(3).T.tolist())
    for j, c in enumerate("RGB"): print("MTF", c, q["mtf"][j].round(2).tolist(), "官方", MTF[j].tolist())
    print("颗粒 预测 ÷ 官方 (−3 / 0 / +2 / +4 档)", (q["grain"] / q["grain_official"]).round(2).T.tolist(), "层间", q["inter"].round(2).tolist(), flush=True)


def start(name):
    """从存过的配方取起点; 旧配方没有的参数取先验"""
    from . import store
    old = store.load(name)["info"]["v"]; return np.array([old.get(n, p) for n, p in zip(NAMES, PRIOR)])


if __name__ == "__main__":
    from . import store
    v, q, shapes, A, (jh, C) = identify(int(sys.argv[1]), v=start(sys.argv[3]) if len(sys.argv) > 3 else None); b = build(v); ab, om = condense(b, A); e = errors(q)
    store.save(sys.argv[2], b, ab, source="docs/tasks/T73_800T_PHYSICAL.md: 样品 200 (US 6,815,153) 用柯达 5219 官方数据联合反推" + (", 光晕能量取自 T68 实测" if USE_HALO else ("; 总银取自公开配方" if SILVER else "") + "; 没有用任何 800T 照片"), optics=b["optics"], edge=b["edge"], wash=b["wash"], weighted_errors=e, v=dict(zip(NAMES, np.round(v, 5).tolist())), halo_sd_ln=float(np.sqrt(jh @ C @ jh)), halo_slopes=dict(zip(NAMES, np.round(jh, 3).tolist())), posterior_sd=dict(zip(NAMES, np.round(np.sqrt(np.diag(C)), 3).tolist()))); show(v, q)                              # 先存后印: 打印出错不能丢结果
