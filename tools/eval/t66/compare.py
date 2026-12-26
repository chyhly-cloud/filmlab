"""T66: 模型的 800T 中性曲线 (设计光源 3200 K, Status M) 对 CineStill 官方 Cs41 / Cs2。python3 compare.py curves.json"""
import json, sys
from pathlib import Path
import numpy as np
R0 = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R0))
from filmlab import generation, densitometry as dm, chemistry            # noqa: E402
from filmlab.engine import Params                                         # noqa: E402
from filmlab.recipes import recipe                                        # noqa: E402
X = np.arange(-3.2, 3.21, .05)


def model(process, gen="t62_base", x=X):
    """→ Status M 净密度 (n, 3)"""
    generation.use(gen); return dm.step_wedge(Params(**{**recipe("cinestill_800t"), "process": process, "roll": None, "grain": 0, "scene_lights": None, "exposure_ev": 0.0}), x)[2]


def slope(x, d, lo=.2, hi=1.2):
    """净密度 lo → hi 的平均斜率 D / log10 H"""
    return (hi - lo) / (np.interp(hi, d, x) - np.interp(lo, d, x))


def chart(f, axis):
    j = json.load(open(f)); s = np.array(j["stops"]) * axis; return s, {n: np.stack([np.array(j[n][k]) for k in "RGB"], 1) for n in ("cs41", "cs2")}


def aligned(f, axis, m2):
    """用 Cs2 对齐每层的曝光零点 (各层一个平移, 只看净密度 0.1–1.0); → 图的 x (模型轴), 净密度"""
    s, c = chart(f, axis); net = {k: v - v[:4].mean(0) for k, v in c.items()}; sh = []
    for i in range(3):
        g = np.linspace(.1, 1.0, 19); a = np.maximum.accumulate(net["cs2"][:, i] + 1e-7 * np.arange(len(s))); sh.append((np.interp(g, m2[:, i] + 1e-9 * np.arange(len(X)), X) - np.interp(g, a, s)).mean())
    return s, np.array(sh), net


if __name__ == "__main__":
    m2, m4 = model("ECN-2"), model("C-41")
    for name, axis in (("每档 0.301", np.log10(2)), ("图上顶轴 5/16", 5 / 16)):
        s, sh, net = aligned(sys.argv[1], axis, m2); print("==", name)
        for i, k in enumerate("RGB"):
            a = [slope(s, np.maximum.accumulate(net[n][:, i] + 1e-7 * np.arange(len(s)))) for n in ("cs2", "cs41")]; b = [slope(X, d[:, i] + 1e-9 * np.arange(len(X))) for d in (m2, m4)]
            print(f"{k}: 斜率 Cs2 图 {a[0]:.3f} 模型 {b[0]:.3f} ({b[0] / a[0] - 1:+.1%}) | Cs41 图 {a[1]:.3f} 模型 {b[1]:.3f} ({b[1] / a[1] - 1:+.1%}) | Cs41/Cs2 图 {a[1] / a[0]:.3f} 模型 {b[1] / b[0]:.3f}")
            r = [np.interp(s + sh[i], X, d[:, i]) for d in (m2, m4)]; print("   档      " + " ".join(f"{t:6.0f}" for t in range(-5, 8, 1))); q = [np.abs(s / axis - t).argmin() for t in range(-5, 8)]
            print("   图 Cs41−Cs2 " + " ".join(f"{v:+.3f}" for v in (net["cs41"] - net["cs2"])[q, i])); print("   模型        " + " ".join(f"{v:+.3f}" for v in (r[1] - r[0])[q])); print("   Cs2 模型−图 " + " ".join(f"{v:+.3f}" for v in (r[0] - net["cs2"][:, i])[q]))
