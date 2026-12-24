"""T61 事后诊断 (不参与判据): 相机失配占多少误差。A = 真实相机 (52 台中位), A0 = 同一路径但相机就是 CIE 观察者 (完全没有失配)。
A − A0 是任何"知道相机敏感度"的方法在这条路径上能拿回的上限。另列曝光误差的中位绝对值 (RMS 会被近零曝光主导)。用法: python3 bound.py rawtoaces-data目录"""
import sys
import numpy as np
from sim import *                                                                 # noqa: F401,F403

if __name__ == "__main__":
    cams, R = load(sys.argv[1]); T = lights.training_reflectances(); generation.use("t59_base"); D65 = spectral.illuminant("D65")
    for fk in FILMS:
        eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); sens = 10.0 ** eng.e.stock.log_sensitivity; corr = eng.p.corrections
        lin = ("linear_wp" if "linear_white" in corr else "linear") + ("_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else "")

        def show(H): st = eng._develop(eng._log_exposure(H)); return np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(st))), 0, 1)
        lab = lambda v: rgb2lab(np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)[None])[0]
        print(f"\n{fk}: 成片 ΔE00 平均   A0 (理想相机) / A (实测相机中位) / 差 ;  |曝光误差| 中位 (档) A0 / A ;  A 中 |误差| > 3 档的比例")
        for cls in lights.classes():
            v0, v1 = [], []
            for name, L in cls.members:
                s = 1.0 / (lights.camera_rgb(L) @ LUMA); true = R * L * s @ sens; f = film.exposure_response(eng.e.stock, L, None, "spectral" if cls.key == "daylight" else lin); ref = lab(show(true))
                m = lambda rgb: (lambda h: (deltaE_ciede2000(ref, lab(show(h))).mean(), np.median(np.abs(np.log2(h / true))), (np.abs(np.log2(h / true)) > 3).mean()))(np.clip(f(rgb), 1e-9, None))
                v0.append(m(lights.camera_rgb(R * L * s))); q = []
                for S in cams.values():
                    wb = D65 @ S; Dk = 1.0 / (lights.camera_rgb(D65) @ LUMA); x = T * D65 @ S / wb; y = lights.camera_rgb(T * D65) * Dk
                    P = np.linalg.lstsq(np.vstack([x, 1e4 * np.ones((1, 3))]), np.vstack([y, 1e4 * np.ones((1, 3))]), rcond=None)[0]; q.append(m(R * L * s @ S / wb @ P))
                v1.append(np.median(q, 0))
            a, b = np.mean(v0, 0), np.mean(v1, 0); print(f"  {cls.key:12s} {a[0]:.2f} {b[0]:.2f} {b[0] - a[0]:+.2f}   {a[1]:.3f} {b[1]:.3f}   {100 * b[2]:.1f}%")
