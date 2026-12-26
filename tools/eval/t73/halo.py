"""T73 O2′ / O3′: 锁定的 5219 配方 → 光晕能量与形状, 对 T68 的实测 (docs/tasks/T73_800T_PHYSICAL.md 第 4、5.9 节)。
    FILMLAB_DATA=… python3 tools/eval/t73/halo.py 配方名或 json [每波长光子数]"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[2]))
from film800t import develop as V, identify as I, optics as O, recipe as R, store                                             # noqa: E402

ED = np.array([0, 40, 80, 120, 160, 200, 240, 280, 320, 370, 420, 480, 560, 660, 800, 1000, 1300, 1700.])
RINGS = np.array([0, 30, 60, 150, 250, 400, 600, 1000, 3001.]); MEASURED = (.003, .009, .046, .170, .364, .198, .151, .060)
CORE = {3: .95, 2: 1.03}; CCT = {2: 2830, 3: 2990}                      # 灯芯光通量的校正与灯丝色温 (T68)
RED = ("快青", "中青", "慢青", "亚微米R1", "亚微米R2")


def recipe():
    """5.9 锁定的第一份配方 (只由特性曲线反推)"""
    r = json.load(open(HERE.parents[2] / "film800t/data/recipe_5219.json")); v = np.array(r["v"]); u = I.unpack(v); return r, v, u, R.stack_5219(u["silver"], u["fast"])


def spectrum(w, T): return I.photons_per_lxs(w, T) * np.gradient(w.astype(float))


def summary(s, T):
    H = np.einsum("l,lcdr->cdr", spectrum(s["wl"], T), s["hist"]); n = list(s["names"]); q = {c: float(H[n.index(c), 1].sum() / H[n.index(c), 0].sum()) for c in RED + ("快品", "中品", "慢品", "快黄-平板")}; r = H[n.index("快青"), 1]; E = np.r_[O.EDGES, 3001.]; d = np.diff(np.interp(RINGS, E, np.r_[0, np.cumsum(r)])); return q, d / d.sum()


def kernels(s, T):
    H = np.einsum("l,lcdr->cdr", spectrum(s["wl"], T), s["hist"]); n = list(s["names"]); out = []
    for q in RED: j = n.index(q); out.append(np.diff(np.interp(ED, O.EDGES, np.r_[0, np.cumsum(H[j, 1, :-1])])) / H[j, 0].sum())
    return np.array(out)


def frames(levels):
    from filmlab import generation; generation.use("t62_base")
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe as rc
    e = Engine(Params(**{**rc("cinestill_800t"), "roll": None, "grain": 0})); g = lambda h: e._log_exposure(np.repeat(np.atleast_1d(h)[:, None], 3, 1))[:, 0]
    return [f for f in json.load(open(HERE / "bulbs.json"))["frames"] if f["level"] in levels], g


def bulbs(s, film, k, levels=(2,), verbose=True):
    """每个位置: 直接光 + 各类晶体各自的光晕 → 显影 → 青密度 → 折成等效曝光, 减去直接光 = 预测的红晕"""
    fr, g = frames(levels); G, G1, rows = {}, {}, []; grid = np.logspace(0, 2.2, 45); rec = {c.name: c.record for _, c in film.classes}
    for f in fr:
        K = kernels(s, CCT[f["level"]]); q = [r for r in f["rows"] if r["site"][0] != "盘" and .02 < r["real"][0] < .78 and r["hw"] > .01]; d0 = np.array([max(r["tR"] - r["hw"], 1e-3) for r in q]); src = np.array([np.array(r["A"]) + CORE[f["level"]] * f["phiR"] * np.array(r["B"]) for r in q]); hk = src @ K.T
        lx = lambda h: 10.0 ** (g(np.maximum(h, 1e-9).ravel() * 2.0 ** f["ev"]).reshape(np.shape(h)) + V.LOGH_0); tG = np.array([r["tG"] for r in q]); one = np.ones((len(q), 1 + len(grid))); other = lx(tG)[:, None] * one
        red = lambda j: np.c_[lx(d0 + hk[:, j]), lx(d0[:, None] * grid)]; D = V.density(V.develop(film, film.silver({n: red(RED.index(n)) if c == "R" else other for n, c in rec.items()}), k))[..., 0]
        for i, r in enumerate(q):
            pred = d0[i] * 10 ** np.interp(D[i, 0], np.maximum.accumulate(D[i, 1:]) + 1e-9 * np.arange(len(grid)), np.log10(grid)) - d0[i]; b = [j for j, (u, v) in enumerate(((0, 250), (250, 500), (500, 2000))) if u <= r["lo"] < v][0]
            G.setdefault((r["site"][0], b), []).append(np.log2(r["hw"] / max(pred, 1e-6))); G1.setdefault((r["site"][0], b), []).append(np.log2(r["hw"] / max(hk[i, 0], 1e-6))); rows.append((f["sid"], r["site"], r["lo"], r["hw"], float(pred), hk[i].round(3).tolist()))
    m = {q: float(np.median(v)) for q, v in sorted(G.items())}; o = float(np.mean([abs(v) for v in m.values()])); o1 = float(np.mean([abs(np.median(v)) for v in G1.values()]))
    if verbose: print("   log2(实测 ÷ 预测) 中位:", {f"{a}{('<250', '250–500', '≥500')[b]}": (round(v, 2), len(G[a, b])) for (a, b), v in m.items()}, "| 平均 %.2f 档 (只看快层 %.2f)" % (o, o1))
    return o, m, rows


def main(name, N):
    """5.11 以后的配方: store 里的 json"""
    b = store.load(name); film, k = store.make(b); t = time.time(); s = O.solve(N, wl=I.WL, stack=b["stack"], absorber=b["absorber"], edge=b["info"].get("edge", 0.0), **b["info"].get("optics", {})); store.save_optics(name, s); print(f"== {name}, 每波长 {N} 光子, {time.time() - t:.0f} s, 光谱形状误差 {np.round(s['spectral_error'], 3)}"); print("实测 (T68) 返回 ÷ 直接 0.039 (0.034–0.046), 分布", MEASURED)
    for T in (3200, 2830): q, d = summary(s, T); print(f"   {T} K 返回 ÷ 直接", {a: round(x, 4) for a, x in q.items()}, "快青分布", d.round(3).tolist())
    q = summary(s, 3200)[0]["快青"]; print("O2 快青 3200 K %.4f (0.027–0.055)" % q, "通过" if .027 <= q <= .055 else "不通过")
    for lv in ((2,), (3,)): print("  中档三帧 (留出)" if lv == (2,) else "  亮档三帧 (只报告)"); o, _, _ = bulbs(s, film, k, lv); print("  O3 平均 %.2f 档 (≤ 0.50)" % o, "通过" if o <= .5 else "不通过") if lv == (2,) else None


if __name__ == "__main__": main(sys.argv[1], int(float(sys.argv[2])) if len(sys.argv) > 2 else 1_000_000)
