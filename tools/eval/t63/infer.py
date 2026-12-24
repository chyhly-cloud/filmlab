"""T63 仿真 (判据见 docs/tasks/T63_CAMERA_FROM_MATRIX.md 第 3 节): 留一台相机, 由它的 libraw 矩阵推算敏感度。用法: python3 infer.py rawtoaces-data目录 [输出.json]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t61"))
from sim2 import *                                                                # noqa: F401,F403
from filmlab import camera

if __name__ == "__main__":
    _, R = load(sys.argv[1]); generation.use("t62_base"); D65 = spectral.illuminant("D65"); T = lights.training_reflectances()
    mats = {k: camera.raw_to_cam(np.array(v["xyz_to_cam"], float).reshape(3, 3)) for k, v in json.loads(Path(__file__).with_name("matrices.json").read_text()).items()}
    S0 = {k: v / (D65 @ v) for k, v in camera._table().items()}; names = [k for k in mats]; print(len(names), "台")
    est, avg, err = {}, {}, {}
    for c in names:
        others = [k for k in S0 if k != c]; est[c] = camera.infer(mats[c], {k: S0[k] for k in others}, {k: mats[k] for k in others if k in mats}); avg[c] = np.mean([S0[k] for k in others], 0)
        err[c] = [np.sqrt(((q - S0[c]) ** 2).mean() / (S0[c] ** 2).mean()) for q in (avg[c], est[c])]
    print("归一敏感度相对 RMS 误差 (中位): 平均敏感度 %.3f, 推算 %.3f" % tuple(np.median(list(err.values()), 0)))
    rows, keys = {}, [c.key for c in lights.classes()]; art = [k for k in keys if k != "daylight"]; out = {}
    for fk in FILMS:
        eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); sens = 10.0 ** eng.e.stock.log_sensitivity; corr = eng.p.corrections
        lin = ("linear_wp" if "linear_white" in corr else "linear") + ("_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else "")

        def show(H): st = eng._develop(eng._log_exposure(H)); return np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(st))), 0, 1)
        lab = lambda v: rgb2lab(np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)[None])[0]
        for cls in lights.classes():
            for name, L in cls.members:
                s = 1.0 / (lights.camera_rgb(L) @ LUMA); ref = lab(show(R * L * s @ sens)); f = film.exposure_response(eng.e.stock, L, None, "spectral" if cls.key == "daylight" else lin)
                de = lambda rgb: float(deltaE_ciede2000(ref, lab(show(np.clip(f(rgb), 1e-9, None)))).mean())
                for c in names:
                    rgb = (R * L * s @ S0[c]) @ np.linalg.inv(mats[c]).T; rows.setdefault((fk, cls.key, c, "A"), []).append(de(rgb))
                    for m, q in (("M", avg[c]), ("E", est[c]), ("K", S0[c])): rows.setdefault((fk, cls.key, c, m), []).append(de(camera.Camera(c, mats[c], q).observe(rgb, L)))
        g = lambda ks, c, m: np.mean([np.mean(rows[(fk, z, c, m)]) for z in ks])
        for nm, ks in [(k, [k]) for k in keys] + [("人造光平均", art), ("全部", keys)]:
            v = {m: np.array([g(ks, c, m) for c in names]) for m in "AMEK"}; md = {m: float(np.median(q)) for m, q in v.items()}; w = int((v["E"] > v["A"] + 1e-9).sum()); wm = [names[i] for i in np.argsort(v["A"] - v["E"])[:2]]
            out[f"{fk}|{nm}"] = dict({m: round(q, 3) for m, q in md.items()}, worse=w); print(f"{fk} {nm:12s} A {md['A']:.2f}  M {md['M']:.2f}  E {md['E']:.2f}  K {md['K']:.2f}   E 变差 {w}/{len(names)}  拿回 {100 * (md['A'] - md['E']) / max(md['A'] - md['K'], 1e-6):.0f}%  最差 {wm}")
    if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False))
