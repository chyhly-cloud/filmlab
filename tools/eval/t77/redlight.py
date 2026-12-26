"""T77 第 11 节: 自发红光 (信标、尾灯、红招牌) 进胶片三层的曝光与光晕源: 光谱直接积分 ÷ 模型由相机三个数推算的值。
python3 redlight.py 一张该机型的RAW"""
import sys, warnings; from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from filmlab import generation, lights, camera, film, spectral, rawio
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe
generation.use("t62_base"); cam = camera.for_raw(sys.argv[1]); e = Engine(Params(**{**recipe("cinestill_800t"), "camera": cam})); st = e.e.stock; wl = np.arange(380, 781, 5.0); s = cam.sensitivity; print(cam.name, lights.WB_REFERENCE)
import rawpy
with rawpy.imread(sys.argv[1]) as r: wb = np.array(r.daylight_whitebalance[:3])
D = spectral.illuminant("D65"); sn = s / (D @ s); wy = lights._daylight_wb()[1]; N = np.linalg.inv(cam.to_cam); sens = 10.0 ** st.log_sensitivity
T_down, direct, back = film.emulsion_stack(st, e.v.layer_absorbance, e.v.yellow_filter); red = lambda S: S * 1.0
src = [(f"LED {c} nm", np.exp(-.5 * ((wl - c) / 8.5) ** 2)) for c in (610, 620, 630, 640, 650, 660, 680)]
src += [(f"白炽 2700K + 长通 {c}", lights._blackbody(2700) / (1 + np.exp(-(wl - c) / 5))) for c in (580, 590, 600, 610, 620, 630)]
src += [("氖灯 (585–703 主线)", sum(a * np.exp(-.5 * ((wl - c) / 3) ** 2) for c, a in ((585, .3), (597, .2), (614, .6), (627, .3), (640, 1), (651, .4), (668, .4), (693, .3), (703, 1))))]
C = {c.key: c for c in lights.classes()}
print("光源                      相机原始 G/R  B/R |  真实 ÷ 模型 (红层直接曝光 / 红层光晕源), 按画面被判成的光源类别"); keys = ("tungsten", "fluorescent", "led", "hps")
for n, S in src:
    raw = S @ sn; rr = raw / wb; rgb = N @ raw * 1.0; o = []
    # 绝对标度: D65 白 (Y = 1) 的相机读数为 1; 真实曝光按同一条光谱积分 (同一标度: camera_rgb 的分母)
    k = 1 / (lights.camera_rgb(D) @ np.array([.2126, .7152, .0722])); S1 = S * k
    for key in keys:
        L = C[key].members[0][1]; m = "linear_wp_bxyz"; x = cam.observe(rgb[None], L)
        h = film.expose(x, film.exposure_response(st, L, None, m))[0]; b = e._halation_response(st, L, None, e.v, e._back_reflect, m)(x)[0]
        unit = (L @ sens) / (L @ direct); bt = S1 @ (T_down[:, None] * back * e.v.diffuse_fraction * e._back_reflect * unit[None]); ht = S1 @ sens; o.append(f"{ht[0] / h[0]:.2f} / {bt[0] / max(b[0], 1e-12):.2f}")
    print(f"{n:22s} {rr[1] / rr[0]:.3f} {rr[2] / rr[0]:.3f} | ", "   ".join(f"{a} {b}" for a, b in zip(keys, o)))
S = C["tungsten"].members[1][1] * .5; k = 1 / (lights.camera_rgb(D) @ np.array([.2126, .7152, .0722])); L = C["tungsten"].members[0][1]; x = cam.observe((N @ (S @ sn))[None], L); print("校验 (2700K 白光, 应 ≈ 1)", (S * k @ sens / film.expose(x, film.exposure_response(st, L, None, "linear_wp_bxyz"))[0]).round(2))
