"""T73 §5.8: 由柯达官方 5219 ECN-2 特性曲线反推配方里没有公开的量 (13 个), 与光子追踪迭代到一致。
    FILMLAB_DATA=… python3 -m film800t.identify [轮数] [输出 json]"""
import json, sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import develop as V, optics as O, recipe as R

HERE = Path(__file__).resolve().parent
WL = tuple(range(400, 560, 20)) + tuple(range(560, 741, 10))
STOPS = np.arange(-8, 8.01, .5); X = STOPS * np.log10(2)                 # 档 → 档案 log 曝光轴 (0 档为原点)
PEAK = np.array([1.2, 1.418, 1.281])                                     # 官方染料光谱的峰值: 档案染料量 1 → 峰值密度 C M Y [O]
SUB = [(l, k) for l in ("慢青", "慢品", "慢黄") for k in range(2)]
KIN = ("k_d", "i50", "k_s")
SEP = np.arange(-2, 2.1, 1.0)                                            # 分色曝光的档数
INTERIMAGE = np.array([1.32, 1.53, 1.40]); INTERIMAGE_SD = .12           # 分色 γ ÷ 中性 γ (R G B): 柯达 US 6,210,870 实测 1.15–1.49 / 1.42–1.64 / 1.29–1.50 [P]
h_, c_, k_ = 6.626e-34, 2.998e8, 1.381e-23


def photons_per_lxs(w, T=3200):
    """每 lx·s、每 µm²、每 nm 的光子数 (普朗克谱; V(λ) 取高斯近似)"""
    l = np.arange(380, 781, 1.0); B = 1 / (l ** 5 * (np.exp(h_ * c_ / (l * 1e-9 * k_ * T)) - 1)); E = 1 / (683 * (B * 1.019 * np.exp(-285.4 * (l / 1000 - .559) ** 2)).sum()); x = np.asarray(w, float)
    return E / (x ** 5 * (np.exp(h_ * c_ / (x * 1e-9 * k_ * T)) - 1)) * x * 1e-9 / (h_ * c_) * 1e-12


def crystals(stack): return {c.name: c for l in stack for c in l.crystals}


def absorbed(sol, stack, T=3200):
    """每 lx·s 每颗晶体直接吸收的光子数"""
    w = sol["wl"].astype(float); A = np.einsum("l,l,lcr->c", photons_per_lxs(w, T), np.gradient(w), sol["hist"][:, :, 0]); c = crystals(stack)
    return {n: float(a / R.number_density(c[n])) for n, a in zip(sol["names"], A) if c[n].record}


def official(x=X):
    from filmlab.stocks import load_stock
    s = load_stock("kodak_vision3_500t"); return np.stack([np.interp(x, s.log_exposure, s.density_curves[:, c]) for c in range(3)], -1) * PEAK


def curve(film, k, x=X, p=V.ECN2, exposure=None):
    """净密度 (…, C M Y)。exposure: dict 晶体名 → 曝光倍数 (缺省 1: 只有直接光)"""
    H = 10.0 ** (np.r_[-9.0, x] + V.LOGH_0); f = exposure or {}; o = V.develop(film, film.silver({n: H * f.get(n, 1.0) for n in film.absorbed}), k, p); D = V.density(o); return D[1:] - D[:1], o


def curve_and_interimage(film, k, x=X, p=V.ECN2):
    """中性曝光的净密度, 与三层的 分色 γ ÷ 中性 γ (−2…+2 档的平均斜率)"""
    rec = {c.name: c.record for _, c in film.classes}; n, m = len(x), len(SEP); xs = SEP * np.log10(2); H = np.r_[0.0, 10.0 ** (np.r_[x, xs, xs, xs, xs] + V.LOGH_0)]; on = lambda q: np.r_[0.0, np.ones(n + m), np.repeat([float(q == c) for c in "RGB"], m)]
    D = V.density(V.develop(film, film.silver({c: H * on(q) for c, q in rec.items()}), k, p)); D = D[1:] - D[:1]; s = lambda d: ((xs - xs.mean()) @ d) / ((xs - xs.mean()) ** 2).sum()
    return D[:n], np.array([s(D[n + m * (1 + i):n + m * (2 + i), i]) / s(D[n:n + m, i]) for i in range(3)])


LAYERS3 = ("慢青", "慢品", "慢黄")
AG_MAX = .5                          # 每种亚微米晶体的银上限 g/m² [A]: 样品 200 全片 7.3 g/m², 三层都加满是 10.3


def unpack(v):
    a = AG_MAX / (1 + np.exp(-v[6:12])); return dict(kin=dict(zip(KIN, np.exp(v[:3]))), load=tuple(np.exp(v[3:6])), silver={l: (a[2 * i], a[2 * i + 1]) for i, l in enumerate(LAYERS3)}, fast=tuple(np.exp(v[12:15])), sig_q=float(np.exp(v[15])), dir=tuple(np.exp(v[16:19])), gain=tuple(np.exp(v[19:22])))


# 先验 (中心, 标准差): 动力学 3; 成色剂倍数 C M Y; 亚微米银 6; 快层直径 R G B; 效率散布; DIR 倍数 C M Y; 产率 C M Y
PRIOR = np.r_[np.log([.02, 5e-4, 5e3, 1, 1, 1]), [0.0] * 6, [0.0, 0.0, .3], np.log(.8), [0.0] * 3, np.log([.85, .6, .9])]; WIDTH = np.r_[[1.5, 2, 1.5, .3, .3, .3], [2.0] * 6, [.15, .15, .3], .5, [.4] * 3, .2, .35, .15]
FAST = {"快青": 0, "快品": 1, "快黄-三维": 2, "快黄-平板": 2}


def film_of(v, ab, fast0):
    """固定光子追踪得到的每颗吸收 (在直径倍数 fast0 下算的); 快层晶体放大时每颗的吸收按体积 (三维) / 面积 (平板) 变"""
    u = unpack(v); a = {n: q * (u["fast"][FAST[n]] / fast0[FAST[n]]) ** (3 if n == "快黄-三维" else 2) if n in FAST else q for n, q in ab.items()}; return V.Film(R.stack_5219(u["silver"], u["fast"]), V.COUPLERS, a, sig_q=u["sig_q"], load=u["load"], dir=u["dir"], gain=u["gain"]), V.Kinetics(**u["kin"])


def residual(v, ab, fast0, T):
    D, g = curve_and_interimage(*film_of(v, ab, fast0)); return np.r_[((D - T) / .03).ravel() / np.sqrt(len(X)), (g - INTERIMAGE) / INTERIMAGE_SD, .3 * (v - PRIOR) / WIDTH]


def inner(ab, fast0, v0, n=60):
    T = official(); best = None
    for s in ([v0] if v0 is not None else [PRIOR, PRIOR + np.r_[[2, -2, 0, 0, 0, 0], [-1] * 6, [0] * 3, -.3, [0] * 6], PRIOR + np.r_[[-1, 1, -1, .1, .1, .1], [1] * 6, [0, 0, .2], .3, [0] * 6]]):
        r = least_squares(residual, s, bounds=(PRIOR - 4 * WIDTH, PRIOR + 4 * WIDTH), max_nfev=n, args=(ab, fast0, T), x_scale=WIDTH); best = r if best is None or r.cost < best.cost else best
        print("    起点", np.round(2 * r.cost, 2), r.nfev, flush=True)
    return best.x


def identify(rounds=5, photons=80_000, verbose=True, base_density=0.0, v=None):
    first = v is None; v = PRIOR.copy() if first else np.asarray(v, float)
    for i in range(rounds):
        u = unpack(v); stack = R.stack_5219(u["silver"], u["fast"]); sol = O.solve(photons if i < rounds - 1 else 2 * photons, wl=WL, stack=stack, base_density=base_density); ab = absorbed(sol, stack)
        n = inner(ab, u["fast"], None if first else v); v = n if first or i == rounds - 1 else (v + n) / 2; first = False                                         # 半步更新
        if verbose: report(v, ab, u["fast"], f"第 {i + 1} 轮")
    film, k = film_of(v, ab, u["fast"]); return v, film, k, sol


def report(v, ab, fast0, head=""):
    film, k = film_of(v, ab, fast0); D, g = curve_and_interimage(film, k); e = D - official(); u = unpack(v); o = curve(film, k)[1]; i0, i5 = 1 + int(np.argmin(abs(STOPS))), 1 + int(np.argmin(abs(STOPS - 5))); tot = sum(c.ag for _, c in film.classes) / R.M_AG * 1e3; r = lambda q: np.round(q, 2).tolist()
    print(f"{head} RMS {np.sqrt(np.mean(e ** 2)):.4f} D (C M Y {np.sqrt((e ** 2).mean(0)).round(3)}); 分色 γ ÷ 中性 γ {g.round(2)}; 还原的银占全部 {o['silver'][i0].sum() / tot:.1%} (0 档) {o['silver'][i5].sum() / tot:.1%} (+5 档); 成色剂 ×{r(u['load'])}; 产率 {r(u['gain'])}; DIR ×{r(u['dir'])}; 亚微米银 {({a: np.round(q, 3).tolist() for a, q in u['silver'].items()})}; 快层直径 ×{r(u['fast'])}; 效率散布 {u['sig_q']:.2f}; " + ", ".join(f"{n_} {q:.3g}" for n_, q in u["kin"].items()), flush=True)


if __name__ == "__main__":
    v, film, k, sol = identify(int(sys.argv[1]) if len(sys.argv) > 1 else 5); D, o = curve(film, k); T = official(); u = unpack(v)
    for i in range(0, len(X), 2): print("%+.0f" % STOPS[i], D[i].round(3).tolist(), T[i].round(3).tolist())
    if len(sys.argv) > 2: json.dump(dict(v=v.tolist(), **{a: ({n: (list(map(float, q)) if isinstance(q, tuple) else float(q)) for n, q in b.items()} if isinstance(b, dict) else list(map(float, b)) if isinstance(b, tuple) else b) for a, b in u.items()}, absorbed=film.absorbed), open(sys.argv[2], "w"), ensure_ascii=False, indent=1); np.savez_compressed(sys.argv[2].replace(".json", ".npz"), wl=sol["wl"], names=sol["names"], record=sol["record"], hist=sol["hist"], escape=sol["escape"], angle=sol["angle"])
