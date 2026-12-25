"""T70 第 2 节: 由厂家 800T / C-41 曲线求每层的密度倍数 g 与感光度平移 s (log10 H)。只看图, 不看扫描。
python3 fit_chart.py curves.json 四联图.jpg      (curves.json 由 ../t66/digitize.py 生成)"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t66"))
from blue import *                                                       # noqa: F401,F403
from blue import X, black, chart, model_total, true_m
from filmlab import chemistry
from scipy.optimize import least_squares

ORIG = chemistry.kinetic_curve


def with_layers(g, s, resp):
    """C-41 里的 800T: 每层 S(x) = g·S_nom(x + s)"""
    def kc(curve, tau, x=None, kind="color"): return np.stack([np.interp(x + s[c], x, curve[:, c]) for c in range(3)], 1) * np.asarray(g)[None] if kind == "color" and abs(tau - 1) > 1e-9 else ORIG(curve, tau, x, kind)
    chemistry.kinetic_curve = kc
    try: return model_total("C-41", resp)
    finally: chemistry.kinetic_curve = ORIG


if __name__ == "__main__":
    M = true_m(); ax = np.log10(2); m2 = model_total("ECN-2", M); n2 = m2 - m2[0]; bk = black(np.asarray(Image.open(sys.argv[2]).convert("RGB"))); st, c = chart(sys.argv[1], ax); c4 = c["cs41"] - c["cs41"][:4].mean(0); sh = []
    for i, k in enumerate("RGB"):                                         # 曝光零点: 模型 ECN-2 对图中 Kodak 官方线 (T66 第 4 节, 同一算法)
        x, y = bk[k]; o = np.argsort(x); d = np.maximum.accumulate(y[o] - np.median(y[o][:12])) + 1e-7 * np.arange(len(o)); v = np.linspace(.1, 1, 19); sh.append((np.interp(v, n2[:, i] + 1e-9 * np.arange(len(X)), X) - np.interp(v, d, x[o] * ax)).mean())
    q = (st / ax >= -5.01) & (st / ax <= 6.01); rms = lambda e: float(np.sqrt((e ** 2).mean()))

    def err(d): d = d - d[0]; return np.stack([np.interp(st[q] + sh[i], X, d[:, i]) for i in range(3)], 1) - c4[q]
    t = 1 / .85; g0, s0 = t ** chemistry.KIN_A, chemistry.KIN_SHIFT * np.log(t); e0 = err(with_layers(g0, s0, M)); f = least_squares(lambda p: err(with_layers(p[:3], p[3:], M)).ravel(), np.r_[g0, s0], diff_step=1e-3, bounds=([.7] * 3 + [-.3] * 3, [1.8] * 3 + [.6] * 3)); g, s = f.x[:3], f.x[3:]; e1 = err(f.fun * 0 if False else with_layers(g, s, M))
    print("现在 g", g0.round(4), "s", s0.round(4), "RMS %.4f" % rms(e0), np.sqrt((e0 ** 2).mean(0)).round(3)); print("求解 g", g.round(4).tolist(), "s", s.round(4).tolist(), "RMS %.4f" % rms(e1), np.sqrt((e1 ** 2).mean(0)).round(3), "判据 1 (≤ 0.036):", "通过" if rms(e1) <= .036 else "不过")
    i = [np.abs(st[q] / ax - v).argmin() for v in range(-5, 7)]; print("档        ", " ".join(f"{v:+6d}" for v in range(-5, 7)))
    for n, e in (("现在", e0), ("求解后", e1)): [print(f"{n} {k} 模型−图", " ".join(f"{v:+6.3f}" for v in e[i, j])) for j, k in enumerate("RGB")]; print(f"{n} R−G      ", " ".join(f"{v:+6.3f}" for v in e[i, 0] - e[i, 1])); print(f"{n} B−G      ", " ".join(f"{v:+6.3f}" for v in e[i, 2] - e[i, 1]))
