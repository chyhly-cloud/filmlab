"""T73 D2: 锁定的 5219 配方只换成 C-41 药液, 预测 CineStill 官方 800T / C-41 曲线。允许一个三层共用的数: 还原速率比 CD-4 ÷ CD-3。
    FILMLAB_DATA=… python3 tools/eval/t73/c41.py 配方名或 json"""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from film800t import develop as V, identify as I, store                                                                       # noqa: E402


def status_m(eng, D, agent):
    """峰值染料密度 (C M Y) → Status M 净密度: 用现行链的染料光谱 (显影剂不同, 光谱不同) 与标准 Status M 响应"""
    from filmlab.stocks import WAVELENGTHS as W
    d = json.load(open(HERE.parents[1] / "eval/t54/status_m.json")); w = np.arange(380, 781, 5.0); M = np.stack([np.interp(W, *np.array(d[k]).T, left=0, right=0) for k in "rgb"], 1)
    t = 10.0 ** -((D / I.PEAK) @ eng._dye_spectra(agent).T + eng.e.stock.base_density); t0 = 10.0 ** -eng.e.stock.base_density; return -np.log10((t @ M) / (t0 @ M))


def setup(process="C-41"):
    from filmlab import generation; generation.use("t62_base")
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe as rc
    return Engine(Params(**{**rc("cinestill_800t"), "process": process, "roll": None, "grain": 0, "scene_lights": None, "exposure_ev": 0.0}))


def chart():
    c = json.load(open(HERE.parent / "t66/curves.json")); st = np.array(c["stops"]); q = (st >= -5.01) & (st <= 6.01); D = np.stack([c["cs41"][k] for k in "RGB"], 1); return st[q], (D - D[:4].mean(0))[q], np.array(c["zero_logH"])


def predict(ratio, eng, film, k, st, zero, process=V.C41, agent="CD-4"):
    """图中每档 → 档案 log 曝光 (每层自己的零点) → 显影 → Status M 净密度。三层零点相差 ≤ 0.05, 各算一遍取本层"""
    out = np.empty((len(st), 3))
    for i in range(3): x = eng._log_exposure(eng._expose_lin((.184 * 10.0 ** (st * np.log10(2) + zero[i]))[:, None] * np.ones(3), eng.M_ref, compensation=False)).mean(1); D, _ = I.curve(film, k, x, replace(process, rate=ratio)); out[:, i] = status_m(eng, D, agent)[:, i]
    return out


def fit(film, k):
    """→ CD-4 ÷ CD-3 还原速率比, 预测, 图, 档, 引擎"""
    eng = setup(); st, T, z = chart(); f = minimize_scalar(lambda a: rms(predict(np.exp(a), eng, film, k, st, z) - T), bounds=(-1.5, 2), method="bounded"); q = float(np.exp(f.x)); return q, predict(q, eng, film, k, st, z), T, st, z, eng


def rms(e): return float(np.sqrt((e ** 2).mean()))


if __name__ == "__main__":
    film, k = store.make(store.load(sys.argv[1])); q, P, T, st, z, eng = fit(film, k); e = P - T
    print(f"CD-4 ÷ CD-3 还原速率 ×{q:.2f}: RMS {rms(e):.3f} D (R G B {np.sqrt((e ** 2).mean(0)).round(3)}) 判据 ≤ 0.10:", "通过" if rms(e) <= .10 else "不通过")
    print("不改速率 (×1): RMS %.3f" % rms(predict(1.0, eng, film, k, st, z) - T)); i = [int(np.argmin(abs(st - s))) for s in range(-5, 7)]
    for a in i: print("%+.0f" % st[a], P[a].round(3).tolist(), T[a].round(3).tolist(), e[a].round(3).tolist())
    s = lambda y: [float(np.polyfit(st[(y[:, c] > .2) & (y[:, c] < 1.2)] * .30103, y[(y[:, c] > .2) & (y[:, c] < 1.2), c], 1)[0]) for c in range(3)]; print("斜率 (净密度 0.2–1.2) 预测", np.round(s(P), 3), "图", np.round(s(T), 3))
