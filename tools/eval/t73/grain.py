"""T73 G1′: 锁定的配方在均匀曝光下按晶体个数撒泊松, 走一遍带横向抑制剂扩散的显影, 48 µm 圆孔量 Status M 密度起伏, 对柯达 H-1-5219 官方颗粒度曲线。
    FILMLAB_DATA=… python3 tools/eval/t73/grain.py"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from film800t import develop as V, identify as I, image as M                                                            # noqa: E402
from c41 import setup, status_m                                                                                         # noqa: E402
from halo import recipe                                                                                                 # noqa: E402

PX, N = 2.0, 512


def official():
    k = json.load(open(HERE.parent / "t45/k5219_gran.json")); return [(np.maximum.accumulate(np.array(k["density_" + c]) - k["density_" + c][0]) + 1e-9 * np.arange(len(k["logE"])), np.array(k["sigma_" + c])) for c in "RGB"]


def rms(film, k, eng, stop, seed=1, lateral=True, **kw):
    H = {n: np.full((N, N), 10.0 ** (stop * np.log10(2) + V.LOGH_0)) for n in film.absorbed}; S = M.silver(film, H, PX, np.random.default_rng(seed)); kk = k if lateral else V.replace(k, d_i=k.d_i); D = M.develop_image(film, kk, S, PX, tile=256, **kw); m = status_m(eng, D.astype(float), "CD-3")
    r = np.arange(-12, 13); a = (np.hypot(r[:, None], r[None]) * PX <= 24).astype(float); a /= a.sum(); q = np.stack([fftconvolve(m[..., c], a, mode="valid") for c in range(3)], -1); return q.std((0, 1)), m.mean((0, 1)), D


if __name__ == "__main__":
    r, v, u, stack = recipe(); film, k = I.film_of(v, r["absorbed"], u["fast"]); eng = setup("ECN-2"); T = official(); print("档: 预测 RMS ×1000 (R G B) | 官方 (同一净密度) | 比")
    for s in (-3, -1, 0, 1, 3, 5):
        q, m, _ = rms(film, k, eng, s); o = np.array([np.interp(m[c], *T[c]) for c in range(3)]); print("%+d 净密度 %s: %s | %s | %s" % (s, m.round(3).tolist(), (q * 1e3).round(2).tolist(), (o * 1e3).round(2).tolist(), (q / o).round(2).tolist()), "判据 0.75–1.25: " + "/".join("过" if .75 <= x <= 1.25 else "不过" for x in q / o) if s == 0 else "", flush=True)
