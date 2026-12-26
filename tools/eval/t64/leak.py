"""T64: 饱和暖色里相机蓝通道的漏光。陡边长通滤片在白炽灯下: 相机白平衡响应相对中性的比值 (52 台范围, 推算的 G81), 真实胶片蓝层曝光, 现行模型 (libraw / T63 修正) 算出的蓝层曝光。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t61"))
from sim import *                                                                 # noqa: F401,F403
from filmlab import camera
W = spectral.WAVELENGTHS; generation.use("t62_base"); known, mats = camera._prior(); D65 = spectral.illuminant("D65")
N = camera.raw_to_cam(np.array([[7610, -2780, -576], [-4614, 12195, 2733], [-1375, 2393, 6490]], float)); g81 = camera.infer(N, known, mats); cam = camera.Camera("G81", N, g81)
eng = E.Engine(E.Params(**{**recipe("cinestill_800t"), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); st = eng.e.stock; sens = 10.0 ** st.log_sensitivity
for ln in ("3000K 白炽 / 卤素", "FL2", "Phosphor LED YAG"):
    cls, L = next((c, l) for c in lights.classes() for n, l in c.members if n == ln); L = L / (lights.camera_rgb(L) @ LUMA); f = film.exposure_response(st, L, None, "linear_wp_bxyz")
    nc = L @ g81; nr = (nc @ np.linalg.inv(N).T); wh = f(nr[None])[0]; wo = f(cam.observe(nr[None], L))[0]; print("\n", ln, "中性 sRGB", np.round(nr / nr[0], 3))
    for c in (460, 480, 500, 520, 540, 560, 580, 600, 620):
        q = L / (1 + np.exp(-(W - c) / 4)); x = q @ g81 / nc; rgb = q @ g81 @ np.linalg.inv(N).T; al = np.array([(q @ s) / (L @ s) for s in known.values()]); t = np.log10((q @ sens) / (L @ sens)); a = np.log10(np.maximum(f(rgb[None])[0], 1e-5) / wh); b = np.log10(np.maximum(f(cam.observe(rgb[None], L))[0], 1e-5) / wo)
        print(f"长通{c}  相机 RGB/中性 {np.round(x, 3)}  52 台 B/中性 {np.quantile(al[:, 2], .1):.3f}–{np.quantile(al[:, 2], .9):.3f}  胶片真值 logH {np.round(t, 2)}  现行 {np.round(a, 2)}  T63 {np.round(b, 2)}")
