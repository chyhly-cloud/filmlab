"""T64: S1 "RGB → 三层曝光" 的形式, 只在训练集里折半交叉验证 (理想观察者; 不看检验集)。python3 forms.py spectra.npz
L0 现行; L1 现行形式 + 实测光谱训练; P2 / P3 = 二 / 三阶根多项式 (非负系数, 一次齐次, 保白) + 实测光谱训练, 权重 = 每层各自的相对误差。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t61"))
from sim import *                                                                 # noqa: F401,F403
P2 = lambda x: np.stack([x[:, 0], x[:, 1], x[:, 2], np.sqrt(x[:, 0] * x[:, 1]), np.sqrt(x[:, 1] * x[:, 2]), np.sqrt(x[:, 0] * x[:, 2])], 1)
c3 = lambda a, b, c: np.cbrt(a * b * c)
P3 = lambda x: np.concatenate([P2(x), np.stack([c3(x[:, i], x[:, i], x[:, j]) for i in range(3) for j in range(3) if i != j] + [c3(*x.T)], 1)], 1)
to_xyz = np.linalg.inv(lights._daylight_wb()[0]).T
SP = {"s": lambda r: np.clip(r, 0, None), "x": lambda r: np.clip(r @ to_xyz, 0, None), "b": lambda r: np.concatenate([np.clip(r, 0, None), np.clip(r @ to_xyz, 0, None)], 1)}


def nn(F, y, wF, wy):
    w = 1 / np.maximum(y, 1e-9); m = nnls(F * w[:, None], np.ones(len(y)), maxiter=2000)[0]; return m * wy / (wF @ m)


def model(kind, sp, L, sens, T):
    feat = {"L": lambda x: x, "P2": P2, "P3": P3}[kind]; g = lambda r: feat(SP[sp](r)); tr = lights.camera_rgb(T * L); y = T * L @ sens; M = np.stack([nn(g(tr), y[:, k], g(lights.camera_rgb(L)[None])[0], (L @ sens)[k]) for k in range(3)], 1); return lambda r: np.maximum(g(r) @ M, 1e-9)


HUE = ("红", "黄", "绿", "青", "蓝", "品红")


def hue_of(t): u = t - t.mean(1, keepdims=True); return np.degrees(np.arctan2(np.sqrt(3) * (u[:, 1] - u[:, 2]), 2 * u[:, 0] - u[:, 1] - u[:, 2])) % 360


def setup(fk):
    eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); st = eng.e.stock

    def show(H): s_ = eng._develop(eng._log_exposure(H)); return np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(s_))), 0, 1)
    lab = lambda v: rgb2lab(np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)[None])[0]
    return st, 10.0 ** st.log_sensitivity, lambda H: lab(show(H))


if __name__ == "__main__":
    T = np.load(sys.argv[1])["train"]; rng = np.random.default_rng(3); idx = rng.permutation(len(T)); A, B = T[idx[::2]], T[idx[1::2]]; gray = np.linspace(.03, .9, 20)[:, None] * np.ones((1, 81)); generation.use("t62_base")
    for fk in FILMS:
        st, sens, look = setup(fk); acc = {}
        for cls in lights.classes():
            for _, L in cls.members[:4]:
                L = L / (lights.camera_rgb(L) @ LUMA); y = B * L @ sens; t = np.log10(y / (L @ sens)); h = hue_of(t); c = np.ptp(t, 1); rgb = lights.camera_rgb(B * L); ref = look(y)
                ms = {"L0": film.exposure_response(st, L, None, "spectral" if cls.key == "daylight" else "linear_wp_bxyz")}
                for k, s in (("L", "s"), ("L", "x"), ("L", "b"), ("P2", "s"), ("P2", "x"), ("P2", "b"), ("P3", "s"), ("P3", "x")): ms[k + s] = model(k, s, L, sens, np.concatenate([A, gray]))
                for m, f in ms.items():
                    H = np.clip(f(rgb), 1e-9, None); e = np.log10(H) - np.log10(y); d = deltaE_ciede2000(ref, look(H)); k = (abs((h - 180 + 180) % 360 - 180) < 30) & (c > .3); w = (h < 90) & (c > .3)
                    acc.setdefault((cls.key == "daylight", m), []).append([d.mean(), d[c > .5].mean(), *np.sqrt((np.maximum(e, -1.5) ** 2).mean(0)), np.median(e[k, 0]), d[k].mean(), np.median(e[w, 2]), d[w].mean()])
        for day in (True, False):
            print(fk, "日光" if day else "人造光", " ΔE 全部 / 高彩度 | logH RMS RGB | 青: 红层偏差, ΔE | 暖: 蓝层偏差, ΔE")
            for (dd, m), v in acc.items():
                if dd == day: v = np.nanmean(v, 0); print(f"  {m:4s} {v[0]:.2f} / {v[1]:.2f} | {v[2]:.3f} {v[3]:.3f} {v[4]:.3f} | {v[5]:+.3f} {v[6]:.2f} | {v[7]:+.3f} {v[8]:.2f}")
