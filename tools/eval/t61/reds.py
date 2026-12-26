"""T61 检查: 按颜色分组看修正前后的成片 ΔE00 与蓝通道偏差 (真机样片里饱和红的蓝色分量上升, 平均值会掩盖它)。用法: python3 reds.py rawtoaces-data目录"""
import sys
from sim2 import *                                                                # noqa: F401,F403

if __name__ == "__main__":
    cams, R = load(sys.argv[1]); T = lights.training_reflectances(); generation.use("t59_base"); D65 = spectral.illuminant("D65"); v = lights.camera_rgb(R * D65); mx, mn = v.max(1), v.min(1); sat = (mx - mn) / mx; hue = np.argmax(v, 1)
    G = {"饱和红": (sat > .75) & (hue == 0) & (v[:, 1] < .35 * v[:, 0]), "饱和橙黄": (sat > .75) & (hue == 0) & (v[:, 1] >= .35 * v[:, 0]), "饱和绿": (sat > .6) & (hue == 1), "饱和蓝": (sat > .6) & (hue == 2), "低饱和": sat < .35}
    print({k: int(m.sum()) for k, m in G.items()})
    for fk in FILMS:
        eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); sens = 10.0 ** eng.e.stock.log_sensitivity; corr = eng.p.corrections
        lin = ("linear_wp" if "linear_white" in corr else "linear") + ("_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else "")

        def show(H): st = eng._develop(eng._log_exposure(H)); q = np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(st))), 0, 1); return np.where(q <= .0031308, 12.92 * q, 1.055 * np.maximum(q, 1e-9) ** (1 / 2.4) - .055)
        lab = lambda q: rgb2lab(q[None])[0]
        for cls in lights.classes():
            acc = {}
            for name, L in cls.members:
                s = 1.0 / (lights.camera_rgb(L) @ LUMA); t = show(R * L * s @ sens); f = film.exposure_response(eng.e.stock, L, None, "spectral" if cls.key == "daylight" else lin)
                acc.setdefault("A0", []).append((deltaE_ciede2000(lab(t), lab(show(np.clip(f(lights.camera_rgb(R * L * s)), 1e-9, None)))), 0 * t[:, 2]))
                for S in cams.values():
                    wb = D65 @ S; c = lambda q: q @ S / wb; P = wp_lstsq(c(T * D65), lights.camera_rgb(T * D65), c(D65), lights.camera_rgb(D65)); tx, ty, wx, wy = c(T * L * s), lights.camera_rgb(T * L) * s, c(L * s), lights.camera_rgb(L) * s; x = c(R * L * s)
                    for m, q in (("A", x @ P), ("D1", x @ wp_lstsq(tx, ty, wx, wy)), ("D2", rp(x) @ wp_lstsq(rp(tx), ty, rp(wx[None])[0], wy))): o = show(np.clip(f(q), 1e-9, None)); acc.setdefault(m, []).append((deltaE_ciede2000(lab(t), lab(o)), 255 * (o - t)[:, 2]))
            print(fk, cls.key, " | ".join(f"{g}: " + " ".join(f"{m} {np.mean([a[k] for a, _ in acc[m]]):.1f}" + (f"({np.mean([b[k] for _, b in acc[m]]):+.0f})" if m != "A0" else "") for m in ("A0", "A", "D1", "D2")) for g, k in G.items()))
