"""T73: 整套模拟 (光子散射 + 显影 + 抑制剂横向扩散) 的 MTF, 对柯达 H-1-5219 官方 MTF (3200 K, ECN-2, Status M)。
正弦曝光 → 各类晶体按自己的径向分布变糊 → 显影 → Status M 密度 → 用中性曲线折回曝光 → 调制度之比。官方片有背面碳层, 只用直接光。
    FILMLAB_DATA=… python3 tools/eval/t73/mtf.py 光学.npz"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from film800t import develop as V, identify as I, optics as O                                                          # noqa: E402

F = np.array([10, 20, 30, 40, 50, 60, 70.]); OFFICIAL = np.array([[1.04, .977, .867, .700, .590, .504, .435], [1.04, .986, .867, .663, .520, .429, .350], [1.00, .786, .573, .427, .322, .254, .202]])          # [O], 数字化见 T41 第 2.2 节
FL = np.array([2.5, 5.0])                                                # 官方低频平台 3–8 c/mm 约 1.02–1.04


def class_mtf(sol, f, T=3200):
    H = np.einsum("l,lcr->cr", I.photons_per_lxs(sol["wl"], T) * np.gradient(sol["wl"].astype(float)), sol["hist"][:, :, 0]); return {n: O.mtf(H[i], f) for i, n in enumerate(sol["names"])}


def system_mtf(film, k, sol, eng, f=F, stop=1.0, mod=.5, optical_only=False):
    from c41 import status_m
    m = class_mtf(sol, f); x = np.linspace(-9, 9, 145); dens = lambda D: status_m(eng, D, "CD-3"); neutral = dens(I.curve(film, k, x * np.log10(2))[0]); H0 = 10.0 ** (stop * np.log10(2) + V.LOGH_0); out = []
    dark = V.density(V.develop(film, film.silver({n: np.full(1, 1e-9) for n in film.absorbed}), k))[0]
    for i, q in enumerate(f):
        n, per = 32, 8; px = 1000 / q / n; c = np.cos(2 * np.pi * np.arange(n * per) / n)[None]; S = film.silver({a: H0 * (1 + mod * m[a][i] * c) for a in film.absorbed}); kk = V.replace(k, d_i=1e-6) if optical_only else k
        D = dens((V.density(V.develop(film, S.astype(np.float64), kk, px_um=None if optical_only else px)) - dark).reshape(-1, 3)); e = np.stack([2.0 ** np.interp(D[:, j], np.maximum.accumulate(neutral[:, j]) + 1e-9 * np.arange(len(x)), x) for j in range(3)], -1); s = slice(2 * n, 6 * n); w = np.exp(-2j * np.pi * np.arange(n * per) / n)[s]
        out.append([2 * abs((e[s, j] * w).mean()) / e[s, j].mean() / mod for j in range(3)])
    return np.array(out).T, m


if __name__ == "__main__":
    from c41 import setup
    from halo import recipe
    r, v, u, stack = recipe(); film, k = I.film_of(v, r["absorbed"], u["fast"]); eng = setup("ECN-2"); z = dict(np.load(sys.argv[1], allow_pickle=True)); z["names"] = [str(a) for a in z["names"]]
    M, m = system_mtf(film, k, z, eng, np.r_[FL, F]); print("c/mm", np.r_[FL, F].tolist())
    for j, c in enumerate("RGB"): print(c, "预测", M[j].round(2).tolist(), "官方", OFFICIAL[j].tolist(), "| 差 RMS %.3f" % np.sqrt(np.mean((M[j, 2:] - OFFICIAL[j]) ** 2)))
    for n in ("快青", "中青", "慢青", "快品", "中品", "慢品", "快黄-三维", "慢黄-大"): print("  光学", n, m[n].round(2).tolist())
