"""T66 第二轮: 只解 τ。基准 = 图中 Kodak ECN-2 黑线。python3 tau.py curves.json 四联图.jpg"""
import sys
import numpy as np
from blue import *                                                       # noqa: F401,F403
from blue import true_m, model_total, black, chart, X
from scipy.optimize import minimize_scalar
from filmlab import chemistry
import dataclasses


def with_tau(t, resp, key="cinestill_800t"):
    """ECN-2 乳剂在 C-41 显影液里的 τ = C-41 活性 / ECN-2 活性"""
    D = chemistry.DEVELOPERS; keep = D["ECN-2 CD"]; D["ECN-2 CD"] = dataclasses.replace(keep, activity=1.0 / t)
    try: return model_total("C-41", resp, key=key)
    finally: D["ECN-2 CD"] = keep


if __name__ == "__main__":
    M = true_m(); ax = np.log10(2); m2 = model_total("ECN-2", M); n2 = m2 - m2[0]; bk = black(np.asarray(Image.open(sys.argv[2]).convert("RGB"))); s, c = chart(sys.argv[1], ax); c4 = c["cs41"] - c["cs41"][:4].mean(0); sh = []
    for i, k in enumerate("RGB"):
        x, y = bk[k]; o = np.argsort(x); d = np.maximum.accumulate(y[o] - np.median(y[o][:12])) + 1e-7 * np.arange(len(o)); g = np.linspace(.1, 1, 19); r = np.interp(g, n2[:, i] + 1e-9 * np.arange(len(X)), X) - np.interp(g, d, x[o] * ax); sh.append(r.mean()); print(k, "曝光平移", round(r.mean(), 3), "离散", round(r.std(), 3))
    q = (s / ax >= -5.01) & (s / ax <= 6.01)

    def err(t):
        d = with_tau(t, M); d = d - d[0]; return np.stack([np.interp(s[q] + sh[i], X, d[:, i]) for i in range(3)], 1) - c4[q]
    rms = lambda e: np.sqrt((e ** 2).mean()); f = minimize_scalar(lambda t: rms(err(t)), bounds=(1.0, 2.2), method="bounded")
    for t in (1.0, 1 / .85, 1.3, 1.4, 1.5, f.x): e = err(t); print(f"τ {t:.3f}  RMS {rms(e):.4f}  各层 {np.sqrt((e ** 2).mean(0)).round(3)}  平均偏差 {e.mean(0).round(3)}")
    e0, e1 = err(1 / .85), err(f.x); i = [np.abs(s[q] / ax - t).argmin() for t in range(-5, 7)]; [print(k, "模型−图 现在", e0[i, j].round(2), "\n  最优 ", e1[i, j].round(2)) for j, k in enumerate("RGB")]
    print("每层单独解 τ:", [round(minimize_scalar(lambda t: rms(err(t)[:, j]), bounds=(1.0, 2.5), method="bounded").x, 3) for j in range(3)])
