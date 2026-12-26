"""T63 §8 补验肤色: NIST 皮肤光谱, 49 台相机逐台留一推算, 人造光。python3 skin.py skin.txt"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "t64")]
from skin import *                                                                # noqa: F401,F403
from skin import load_nist
from filmlab import camera

if __name__ == "__main__":
    R = load_nist(sys.argv[1]); generation.use("t62_base"); known, mats = camera._prior(); names = list(mats); print(len(names), "台相机,", len(R), "人"); acc = {}
    cams = {n: camera.Camera(n, mats[n], camera.infer(mats[n], {k: v for k, v in known.items() if k != n}, {k: v for k, v in mats.items() if k != n})) for n in names}
    for fk in FILMS:
        st, sens, look = setup(fk)
        for cls in lights.classes():
            if cls.key == "daylight": continue
            for _, L in cls.members[:3]:
                L = L / (lights.camera_rgb(L) @ LUMA); f = film.exposure_response(st, L, None, "linear_wp_bxyz"); ref = look(R * L @ sens); acc.setdefault((fk, cls.key, "理想相机"), []).append(deltaE_ciede2000(ref, look(np.clip(f(lights.camera_rgb(R * L)), 1e-9, None))).mean())
                for n in names:
                    rgb = (R * L @ known[n]) @ np.linalg.inv(mats[n]).T
                    for m, x in (("不修正", rgb), ("修正", cams[n].observe(rgb, L))): acc.setdefault((fk, cls.key, m), []).append(deltaE_ciede2000(ref, look(np.clip(f(x), 1e-9, None))).mean())
    A, B = [], []
    for fk in FILMS:
        for cls in lights.classes():
            if cls.key == "daylight": continue
            i, a, b = (np.array(acc[fk, cls.key, m]) for m in ("理想相机", "不修正", "修正")); A.append(a.mean()); B.append(b.mean()); print(f"{fk[:9]} {cls.name[:12]:14s} 肤色 ΔE00 不修正 {a.mean():.2f} → 修正 {b.mean():.2f} ({b.mean() - a.mean():+.2f})  理想相机 {i.mean():.2f}  变差的相机×灯 {(b > a).mean():.0%}")
    print(f"平均 {np.mean(A):.2f} → {np.mean(B):.2f}; 单格最大变差 {np.max(np.array(B) - A):+.2f}")
