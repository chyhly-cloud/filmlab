"""T64 探索: 理想观察者的 RGB → 三层曝光。L = 现行 (日光: 光谱重建; 人造光: 线性), G = 高斯过程条件期望 (特征 = xy 色度, 目标 = 对数曝光相对 XYZ 线性映射的残差)。
训练 = 引擎自带的合成反射光谱; 检验 = 实测反射光谱 (rawtoaces 190 + ColorChecker 24)、陡边滤片、单色光源。python3 sim.py rawtoaces-data目录"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t61"))
from sim import *                                                                 # noqa: F401,F403
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve


def xy(rgb):
    X = np.maximum(np.asarray(rgb, float) @ spectral._SRGB_TO_XYZ.T, 0) + 1e-9; return X[..., :2] / X.sum(-1, keepdims=True)


class GP:
    """各层独立: 平方指数核 (各向异性长度), 边际似然定超参 (子样本), 均值 0 → 远离训练色度时退回基线。"""

    def __init__(self, x, y, n=1200, seed=0):
        rng = np.random.default_rng(seed); k = rng.permutation(len(x))[:n]; self.x = x[k]; self.m = []
        for c in range(y.shape[1]):
            t = y[k, c]; sub = rng.permutation(n)[:350]

            def nll(p, idx=sub):
                l1, l2, sf, sn = np.exp(p); K = self.K(self.x[idx], self.x[idx], l1, l2, sf) + sn ** 2 * np.eye(len(idx))
                try: L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError: return 1e6
                a = np.linalg.solve(L, t[idx]); return .5 * a @ a + np.log(np.diag(L)).sum()
            p = minimize(nll, np.log([.08, .08, .3, .05]), method="Nelder-Mead", options=dict(maxiter=150)).x; l1, l2, sf, sn = np.exp(p)
            self.m.append((l1, l2, sf, sn, cho_solve(cho_factor(self.K(self.x, self.x, l1, l2, sf) + (sn ** 2 + 1e-8) * np.eye(n)), t)))

    @staticmethod
    def K(a, b, l1, l2, sf): return sf ** 2 * np.exp(-.5 * (((a[:, None, 0] - b[None, :, 0]) / l1) ** 2 + ((a[:, None, 1] - b[None, :, 1]) / l2) ** 2))

    def __call__(self, x): return np.stack([self.K(x, self.x, l1, l2, sf) @ a for l1, l2, sf, sn, a in self.m], 1)


def steps():
    """陡边滤片: 长通 / 短通 / 带阻, 边宽 10–25 nm, 残余透过 0.5%。"""
    lo = lambda c, w: 1 / (1 + np.exp(-(W - c) / (w / 4))); o, n = [], []
    for c in (480, 500, 520, 540, 560, 580, 600, 620):
        for w in (10, 25): o.append(lo(c, w)); n.append(f"长通{c}")
    for c in (480, 500, 520, 560, 600): o.append(1 - lo(c, 20)); n.append(f"短通{c}")
    for a, b in ((480, 580), (500, 600), (460, 560)): o.append(1 - lo(a, 20) + lo(b, 20)); n.append(f"带阻{a}-{b}"); o.append(lo(a, 20) - lo(b, 20)); n.append(f"带通{a}-{b}")
    return .005 + .9 * np.clip(o, 0, 1), n


if __name__ == "__main__":
    _, R = load(sys.argv[1]); generation.use("t62_base"); T = lights.training_reflectances(); Q, qn = steps(); G1 = np.linspace(.02, .9, 6)[:, None] * np.ones((1, 81)); tot = {}
    for fk in FILMS:
        eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); st = eng.e.stock; sens = 10.0 ** st.log_sensitivity; corr = eng.p.corrections
        lin = ("linear_wp" if "linear_white" in corr else "linear") + ("_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else "")

        def show(H): s_ = eng._develop(eng._log_exposure(H)); return np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(s_))), 0, 1)
        lab = lambda v: rgb2lab(np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)[None])[0]
        for cls in lights.classes():
            for name, L in (cls.members[:3] if len(sys.argv) < 3 else cls.members):
                s = 1.0 / (lights.camera_rgb(L) @ LUMA); f0 = film.exposure_response(st, L, None, "spectral" if cls.key == "daylight" else lin); fb = film.exposure_response(st, L, None, "linear_wp_xyz"); cam = lambda r: lights.camera_rgb(r * L * s)
                tr = cam(T); g = GP(xy(tr), np.log10(np.maximum(T * L * s @ sens, 1e-9)) - np.log10(np.maximum(fb(tr), 1e-9)))
                for tn, X in (("反射", R), ("滤片", Q), ("中性", G1)):
                    ref = np.log10(X * L * s @ sens); rgb = cam(X); a = np.log10(np.clip(f0(rgb), 1e-9, None)); b = np.log10(np.maximum(fb(rgb), 1e-9)) + g(xy(rgb)); lr = lab(show(10 ** ref))
                    for m, h in (("L", a), ("G", b)):
                        d = deltaE_ciede2000(lr, lab(show(10 ** h))); tot.setdefault((fk, cls.key, tn, m), []).append((d.mean(), np.quantile(d, .95), *np.abs(np.maximum(h, ref - 2) - ref).mean(0)))
        for tn in ("反射", "滤片", "中性"):
            for cls in lights.classes():
                u, v = (np.mean(tot[(fk, cls.key, tn, m)], 0) for m in "LG"); print(f"{fk[:9]} {tn} {cls.key:12s} ΔE {u[0]:5.2f} → {v[0]:5.2f}  95% {u[1]:5.1f} → {v[1]:5.1f}   |ΔlogH| RGB {np.round(u[2:], 2)} → {np.round(v[2:], 2)}", flush=True)
