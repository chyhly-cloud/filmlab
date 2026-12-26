"""T64: 真实物体的饱和色, 三层曝光有没有系统偏差。检验 = 实测反射光谱 (190 + ColorChecker 24), 相机 = 49 台实测 (Adobe 矩阵, 无修正 / T61 修正) 与理想观察者; 人造光全部成员。
按真值三层曝光的色相与彩度 (对中性的 log10) 分组, 报告 模型 − 真值 的 logH 偏差 (中位) 与 16–84 分位。python3 warm.py rawtoaces-data目录"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t61"))
from sim import *                                                                 # noqa: F401,F403
from filmlab import camera
_, R = load(sys.argv[1]); generation.use("t62_base"); known, mats = camera._prior(); names = list(mats)[::4]; print(len(names), "台相机")
H = ("红", "黄", "绿", "青", "蓝", "品红")
for fk in FILMS:
    eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); st = eng.e.stock; sens = 10.0 ** st.log_sensitivity; acc = {}
    for cls in lights.classes():
        if cls.key == "daylight": continue
        for _, L in cls.members:
            L = L / (lights.camera_rgb(L) @ LUMA); f = film.exposure_response(st, L, None, "linear_wp_bxyz"); t = np.log10((R * L @ sens) / (L @ sens)); c = np.ptp(t, 1); u = t - t.mean(1, keepdims=True)
            hue = np.degrees(np.arctan2(np.sqrt(3) * (u[:, 1] - u[:, 2]), 2 * u[:, 0] - u[:, 1] - u[:, 2])) % 360; est = {"理想": lambda r: lights.camera_rgb(r)}
            for n in names: g, N = known[n], mats[n]; cm = camera.Camera(n, N, g); est["无修正", n] = (lambda r, g=g, N=N: r @ g @ np.linalg.inv(N).T); est["T61", n] = (lambda r, g=g, N=N, cm=cm: cm.observe(r @ g @ np.linalg.inv(N).T, L))
            for k, e in est.items():
                h = np.log10(np.maximum(f(e(R * L)), 1e-4)) - np.log10(np.maximum(f(e(L[None])), 1e-9)); k = k[0] if isinstance(k, tuple) else k
                for i, n in enumerate(H):
                    m = (abs((hue - 60 * i + 180) % 360 - 180) < 30)
                    for lo, hi in ((.3, .6), (.6, 9)): q = m & (c >= lo) & (c < hi); acc.setdefault((k, n, lo), []).append((h - t)[q])
    print("\n" + fk)
    for lo in (.3, .6):
        for n in H:
            s = [f"{n} 彩度≥{lo}"]
            for k in ("理想", "无修正", "T61"): v = np.concatenate(acc[(k, n, lo)]); s.append(f"{k} " + (" ".join(f"{a:+.2f}[{b:+.2f},{d:+.2f}]" for b, a, d in np.quantile(v, [.16, .5, .84], axis=0).T) if len(v) else "—"))
            print("  ".join(s), f" n={len(np.concatenate(acc[('理想', n, lo)])) // sum(len(c.members) for c in lights.classes() if c.key != 'daylight')}")
