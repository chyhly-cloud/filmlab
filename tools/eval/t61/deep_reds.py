"""T61 压力测试: 长波截止型光谱 (红色颜料 / 染料: 短波低平台 + 560–650 nm 陡升), 训练集和检验集里都很少。
A / D1 / D2 的成片 ΔE00 与成片蓝分量偏差 (码值), 只取深红 (理想观察者 G/R < 0.05)。用法: python3 deep_reds.py rawtoaces-data目录"""
import sys
from sim2 import *                                                                # noqa: F401,F403


def reds(n=300, seed=3):
    rng = np.random.default_rng(seed); lo = np.exp(rng.uniform(np.log(.004), np.log(.08), (n, 1))); hi = rng.uniform(.3, .9, (n, 1)); w0 = rng.uniform(570, 650, (n, 1)); k = rng.uniform(5, 20, (n, 1))
    return lo + (hi - lo) / (1 + np.exp(-(W - w0) / k)) + np.exp(rng.uniform(np.log(1e-3), np.log(.06), (n, 1))) * np.exp(-((W - rng.uniform(400, 460, (n, 1))) / 40) ** 2)


if __name__ == "__main__":
    cams, _ = load(sys.argv[1]); T = lights.training_reflectances(); generation.use("t59_base"); D65 = spectral.illuminant("D65"); R = reds(); v = lights.camera_rgb(R * D65); R = R[v[:, 1] < .05 * v[:, 0]]; print(len(R), "条深红光谱")
    for fk in FILMS:
        eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); sens = 10.0 ** eng.e.stock.log_sensitivity; corr = eng.p.corrections
        lin = ("linear_wp" if "linear_white" in corr else "linear") + ("_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else "")

        def show(H): st = eng._develop(eng._log_exposure(H)); q = np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(st))), 0, 1); return np.where(q <= .0031308, 12.92 * q, 1.055 * np.maximum(q, 1e-9) ** (1 / 2.4) - .055)
        lab = lambda q: rgb2lab(q[None])[0]
        for cls in lights.classes():
            acc = {}
            for name, L in cls.members:
                s = 1.0 / (lights.camera_rgb(L) @ LUMA); t = show(R * L * s @ sens); f = film.exposure_response(eng.e.stock, L, None, "spectral" if cls.key == "daylight" else lin); o = show(np.clip(f(lights.camera_rgb(R * L * s)), 1e-9, None)); acc.setdefault("A0", []).append((deltaE_ciede2000(lab(t), lab(o)).mean(), 255 * (o - t)[:, 2].mean()))
                for S in cams.values():
                    wb = D65 @ S; c = lambda q: q @ S / wb; P = wp_lstsq(c(T * D65), lights.camera_rgb(T * D65), c(D65), lights.camera_rgb(D65)); tx, ty, wx, wy = c(T * L * s), lights.camera_rgb(T * L) * s, c(L * s), lights.camera_rgb(L) * s; x = c(R * L * s)
                    for m, q in (("A", x @ P), ("D1", x @ wp_lstsq(tx, ty, wx, wy)), ("D2", rp(x) @ wp_lstsq(rp(tx), ty, rp(wx[None])[0], wy))): o = show(np.clip(f(q), 1e-9, None)); acc.setdefault(m, []).append((deltaE_ciede2000(lab(t), lab(o)).mean(), 255 * (o - t)[:, 2].mean()))
            print(f"{fk:18s} {cls.key:13s}", "  ".join(f"{m} {np.mean([a for a, _ in acc[m]]):.1f} ({np.mean([b for _, b in acc[m]]):+.0f})" for m in ("A0", "A", "D1", "D2")))
