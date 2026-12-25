"""T66 诊断: 5219 ECN-2 中性斜率, 四个来源对照。python3 blue.py curves.json 四联图.jpg"""
import json, sys
import numpy as np
from compare import *                                                    # noqa: F401,F403
from compare import R0, X, chart, slope
from filmlab import stocks, spectral                                     # noqa: E402
from filmlab.engine import Engine
from digitize import frame
from PIL import Image


def true_m():
    d = json.load(open(R0 / "tools/eval/t54/status_m.json")); W = np.arange(380, 781, 5.0); return np.stack([np.interp(W, *np.array(d[k]).T, left=0, right=0) for k in "rgb"], 1)


def model_total(process, resp, x=X, gen="t62_base", key="cinestill_800t"):
    generation.use(gen); e = Engine(Params(**{**recipe(key), "process": process, "roll": None, "grain": 0, "scene_lights": None, "exposure_ev": 0.0}))
    H = e._expose_lin((0.184 * 10.0 ** x)[:, None] * np.ones(3), e.M_ref, compensation=False); T = e._transmittance(e._develop(e._log_exposure(H))); return -np.log10(np.maximum(T @ resp / resp.sum(0), 1e-12))


def black(im):
    """右下格 Kodak 黑线: 每列暗像素段, 去掉图框与文字, 按上次位置追踪"""
    L, R, T, B = 666.0, 1142.5, 661.5, 1137.5; a = im.astype(float); o = {}; y0 = {"B": 1004, "G": 1045, "R": 1108}
    for k in "BGR":
        p = y0[k]; v = []
        for x in range(int(L) + 4, int(R) - 3):
            c = a[int(T) + 3:int(B) - 3, x]; q = np.where((c.max(1) < 110) & (np.ptp(c, 1) < 40))[0] + int(T) + 3; q = q[np.abs(q - p) < 7]
            if len(q): p = q.mean(); v.append((x, p))
        v = np.array(v); s = (v[:, 0] - L) / (R - L) * 16 - 8; o[k] = (s, (B - v[:, 1]) / (B - T) * 3.0)
    return o


if __name__ == "__main__":
    M, G = true_m(), dm.status_response("M"); inc = lambda d: np.maximum.accumulate(d - d[:4].mean(0), 0) + 1e-8 * np.arange(len(d)).reshape(-1, *[1] * (d.ndim - 1)); K = json.load(open(R0 / "tools/eval/t45/k5219_gran.json")); print({k: (v if isinstance(v, str) else len(v)) for k, v in K.items()})
    im = np.asarray(Image.open(sys.argv[2]).convert("RGB")); print("右下格图框", np.round(frame(im, (640), 1165, 640, 1160), 1)); bk = black(im); st = K.get("logE") or K.get("logH") or K.get("log_exposure"); a, b = model_total("ECN-2", G), model_total("ECN-2", M); ax = np.log10(2); s, c = chart(sys.argv[1], ax)
    for i, k in enumerate("RGB"):
        for lo, hi in ((.2, 1.2), (.2, .7), (.7, 1.2)):
            r = [("模型(高斯M)", slope(X, inc(a)[:, i], lo, hi)), ("模型(标准M)", slope(X, inc(b)[:, i], lo, hi)), ("Cs2 图", slope(s, inc(c["cs2"])[:, i], lo, hi))]
            d = np.array(K["density_" + k]); r.append(("Kodak 表", slope(np.array(st), inc(d[:, None])[:, 0], lo, hi)))
            x, y = bk[k]; o = np.argsort(x); r.append(("图中 Kodak 黑线", slope(x[o] * ax, inc(y[o][:, None])[:, 0], lo, hi))); print(k, f"净密度 {lo}–{hi}", "  ".join(f"{n} {v:.3f}" for n, v in r))
    e = Engine(Params(**{**recipe("cinestill_800t"), "process": "ECN-2", "roll": None, "grain": 0})); print("乳剂净密度最大 S_nom", e.e.S_nom.max(0).round(2), "层校正", e.layer_cal, "Dmin 标准M", b[0].round(3), "高斯M", a[0].round(3), "图 Cs2", c["cs2"][0].round(3))
