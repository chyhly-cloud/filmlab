"""T73 第 5.16 节: 吸收染料剩下的比例 w。配方原样 (晶体、增感染料、成色剂都不动), 只让三种吸收染料的密度同乘 w。
    FILMLAB_DATA=… python3 tools/eval/t73/washed.py trace 配方名 缓存目录 [光子数]
    FILMLAB_DATA=… python3 tools/eval/t73/washed.py test  配方名 缓存目录 ATHANOR目录
    FILMLAB_DATA=… python3 tools/eval/t73/washed.py final 配方名 缓存目录 ATHANOR目录 800T配方名 [光子数]      第 5.18 节: w 取配方自己的值, 三项检验, 存下 800T 的配方与光学表"""
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE), str(HERE.parent / "t74")]
from film800t import develop as V, identify as I, optics as O, store                                                          # noqa: E402

GRID = (1.0, .7, .5, .35, .25, .12, 0.0); REAL = np.array([.0650, .0842, .1158, .1836, .2298])       # T74 第 8 节, −1 … +3 档
FAST = {"R": "快青", "G": "快品", "B": "快黄-平板"}


def washed_film(film, ref, now):
    """5219 → 洗掉一部分吸收染料的 800T: 各类晶体相对本层快层的吸收改变; 曝光仍以快层为准 (画面与灯泡的曝光都是按快层的有效曝光给的)"""
    rec = {q.name: q.record for _, q in film.classes}; return replace(film, absorbed={n: v * now[n] / ref[n] / (now[FAST[rec[n]]] / ref[FAST[rec[n]]]) for n, v in film.absorbed.items()})


def trace(name, cache, photons, grid=GRID):
    b = store.load(name); kw = dict(stack=b["stack"], absorber=b["absorber"], **b["info"].get("optics", {})); s = O.solve(photons, wl=I.WL, edge=b["info"].get("edge", 0.0), **kw); print("增感染料光谱定在 w = 1, 形状误差", np.round(s["spectral_error"], 3), flush=True)
    for w in grid:
        ab = {k: (v if k == "shape" else v * w) for k, v in b["absorber"].items()}
        with Pool(4) as p: out = p.map(O._solve_job, [(int(l), photons, s["shapes"], dict(kw, absorber=ab)) for l in I.WL], chunksize=1)
        r = dict(wl=np.array(I.WL), names=out[0]["names"], hist=np.array([o["hist"] for o in out]), escape=np.array([o["escape"] for o in out])); store.save_optics(Path(cache) / f"w{w:.2f}.json", r); print("w", w, flush=True)


def reference(s): H = np.einsum("l,lcdr->cdr", I.photons_per_lxs(s["wl"].astype(float), 3200) * np.gradient(s["wl"].astype(float)), s["hist"]); return dict(zip(s["names"], H[:, 0].sum(1)))


def shares(hist): import chart_halo as C; return np.diff(np.interp(C.RINGS, np.r_[O.EDGES, 3001.], np.r_[0, np.cumsum(hist)])) / max(hist.sum(), 1e-30)


class Chart:
    """T74 的色卡与底片; 曝光 = 每类晶体各自的直接光 + 邻格按该类晶体的光晕分布送来的返回光"""

    def __init__(self, root):
        import chart_halo as C
        self.C = C; self.P, self.R, self.L, self.D, self.frames = C.load(root, "800T"); self.x = C.exposure(self.R, self.L, C.sensitivity("800T")); p, _ = C.solve(self.x, self.P, self.D); self.V = C.field(self.P, 4) @ p[5:]; T = np.zeros(len(self.P), bool); T[C.targets(self.P)] = True
        r = self.R[:, (C.W >= 420) & (C.W <= 700)]; self.grey = np.where(T & (r.std(1) / r.mean(1) < .06))[0]

    def exposures(self, s, ref, film, halo=True):
        """→ dict 晶体名 → 等效曝光 (格), 单位 = w = 1 时 3200 K 的 lx·s (整体倍数任意)"""
        w = s["wl"].astype(float); S = np.stack([np.interp(w, self.C.W, q) for q in self.R * self.L]) * w * np.gradient(w); S *= 1 / np.interp(w, self.C.W, self.L * self.C.W).sum(); out = {}; self.ratio = {}
        for _, c in film.classes:
            j = s["names"].index(c.name); d = S @ s["hist"][:, j, 0].sum(-1); t = S @ s["hist"][:, j, 1].sum(-1)
            if halo: h, _ = self.C.kernels(.75, shares(np.einsum("l,lr->r", S.mean(0), s["hist"][:, j, 1]))); t = self.C.spread(np.repeat(t[:, None], 3, 1), self.P, h)[:, 0]
            out[c.name] = (d + (t if halo else 0)) / ref[c.name]; self.ratio[c.name] = float(t.mean() / d.mean())
        return out

    def negative(self, E, film, k, process, eng, off, keep, frames=5):
        """→ (帧, 格, 3) Status M 净密度。off: 三层各自的 log 曝光零点"""
        import c41
        rec = {c.name: "RGB".index(c.record) for _, c in film.classes}; lg = self.V[keep] + .30103 * np.arange(-1, frames - 1)[:, None]; H = {n: E[n][keep] * 10.0 ** (lg + off[rec[n]]) for n in E}; D = V.density(V.develop(film, film.silver(H), k, process)); dark = V.density(V.develop(film, film.silver({n: np.full(1, 1e-9) for n in E}), k, process))[0]
        return c41.status_m(eng, (D - dark).reshape(-1, 3), "CD-4").reshape(D.shape)

    def match(self, E, film, k, process, eng, p0=None):
        """灰格: 三层各自的 log 曝光零点 + 每通道的密度倍数 (相机读数 ÷ Status M) + 每帧每通道的灰雾差 → 残差最小"""
        Y = self.D[:, self.grey]
        def res(p):
            M = self.negative(E, film, k, process, eng, p[:3], self.grey) * p[3:6]; r = Y - M; return np.arcsinh((r - np.median(r, 1, keepdims=True)) / .03).ravel()
        f = min((least_squares(res, x0, x_scale=np.r_[[.1] * 3, [.1] * 3], diff_step=1e-3, loss="linear") for x0 in ([p0] if p0 is not None else [np.r_[[o] * 3, 1, 1, 1] for o in (-1.2, -.6, 0.)])), key=lambda f: f.cost); return f.x, float(np.sqrt(np.mean((np.sinh(f.fun) * .03) ** 2)))


def one(a):
    """一个 w: 三项检验"""
    w, name, cache, root = a; import c41, halo as HL
    b = store.load(name); film, k = store.make(b); eng = c41.setup(); pr = replace(V.C41, rate=b["info"]["cd4_ratio"]); s, s1 = (store.load_optics(Path(cache) / f"w{x:.2f}.json") for x in (w, 1.0)); ref, now = reference(s1), reference(s); c = Chart(root)
    E = c.exposures(s, ref, film); p, rms = c.match(E, film, k, pr, eng); D = c.negative(E, film, k, pr, eng, p[:3], np.arange(len(c.P))) * p[3:6] + np.random.default_rng(0).normal(0, .005, (5, len(c.P), 3)); eps = [c.C.solve(c.x, c.P, d[None])[0][:3] for d in D]
    lamps = [HL.bulbs(s, washed_film(film, ref, now), k, lv, verbose=False)[:2] for lv in ((2,), (3,))]
    return dict(w=w, eps=np.array(eps), off=p[:3], scale=p[3:6], rms=rms, fast=HL.summary(s, 3200)[0], ratio=c.ratio, lamps=lamps, speed={q: np.log10(now[FAST[q]] / ref[FAST[q]]) for q in "RGB"}, greys=len(c.grey))


def test(name, cache, root):
    with Pool(4) as p: out = p.map(one, [(w, name, cache, root) for w in GRID], chunksize=1)
    for o in out: show(o)


def show(o):
    e = o["eps"]; m = np.abs(np.log2(np.maximum(e[:, 0], 1e-4) / REAL)); print(f"w {o['w']:.2f} | ε 红 {e[:, 0].round(3).tolist()} 平均差 {m.mean():.2f} 档 | 绿 {e[:, 1].round(3).tolist()} | 3200 K 快 / 中 / 慢青 {[round(o['fast'][q], 3) for q in ('快青', '中青', '慢青')]}")
    print(f"        速度: 预测的变化 (红 绿 蓝) {[round(o['speed'][q], 3) for q in 'RGB']}; 灰格 {o['greys']} 个残差 {o['rms']:.3f} D, 密度倍数 {o['scale'].round(2).tolist()}, 三层零点 {o['off'].round(3).tolist()} → 红 − 蓝 {o['off'][0] - o['off'][2]:+.3f}, 绿 − 蓝 {o['off'][1] - o['off'][2]:+.3f} | 灯泡 中 {o['lamps'][0][0]:.2f} 亮 {o['lamps'][1][0]:.2f} 档", {f"{a}{b}": round(v, 2) for (a, b), v in o["lamps"][0][1].items()}, flush=True)
    return m.mean()


def final(name, cache, root, out, photons):
    import json, c41
    p = store._path(name); b = store.load(name); w = round(b["info"]["wash"], 2); film, k = store.make(b); q, P, T, *_ = c41.fit(film, k); d = json.loads(p.read_text()); d["cd4_ratio"] = round(q, 3); p.write_text(json.dumps(d, ensure_ascii=False, indent=1)); print(f"剩下 w = {w:.2f}; D2 C-41 RMS {c41.rms(P - T):.3f} D (≤ 0.10), 速率比 {q:.2f}", flush=True)
    trace(name, cache, photons, (1.0, w)); o = one((w, name, cache, root)); e = show(o); up = bool((np.diff(o["eps"][:, 0]) > 0).all()); v = [abs(o["off"][i] - o["off"][2]) for i in (0, 1)]
    for t, ok in ((f"1 色卡五个数: 平均差 {e:.2f} 档 (≤ 0.35), 单调上升 {up}", e <= .35 and up), (f"2 速度差 红 − 蓝 {v[0]:.3f} 绿 − 蓝 {v[1]:.3f} (≤ 0.10)", max(v) <= .10), (f"3 留出灯泡 {o['lamps'][0][0]:.2f} 档 (≤ 0.5)", o["lamps"][0][0] <= .5)): print("检验", t, "通过" if ok else "不通过")
    s1, s = (store.load_optics(Path(cache) / f"w{x:.2f}.json") for x in (1.0, w)); f = washed_film(film, reference(s1), reference(s)); store.save(out, b, f.absorbed, source=f"docs/tasks/T73_800T_PHYSICAL.md 第 5.18 节: {Path(name).stem} 洗掉一部分吸收染料, 剩 {w}; 光晕能量取自实测 (T68)", cd4_ratio=round(q, 3), wash=w); store.save_optics(out, s)


if __name__ == "__main__":
    if sys.argv[1] == "trace": trace(sys.argv[2], sys.argv[3], int(float(sys.argv[4])) if len(sys.argv) > 4 else 500_000)
    elif sys.argv[1] == "test": test(*sys.argv[2:5])
    else: final(*sys.argv[2:6], int(float(sys.argv[6])) if len(sys.argv) > 6 else 1_000_000)
