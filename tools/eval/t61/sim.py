"""T61: 知道相机的光谱敏感度, 能让胶片三层曝光准多少 (仿真; 判据见 docs/tasks/T61_CAMERA_SPECTRAL.md 第 3 节)。
用法: python3 tools/eval/t61/sim.py rawtoaces-data目录 [输出.json]"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import colour                                                                     # noqa: E402
from skimage.color import deltaE_ciede2000, rgb2lab                               # noqa: E402
from filmlab import film, generation, lights, spectral                            # noqa: E402
from filmlab import engine as E                                                   # noqa: E402
from filmlab.recipes import recipe                                                # noqa: E402

FILMS = ("cinestill_800t", "kodak_portra_400"); W = spectral.WAVELENGTHS; LUMA = np.array([0.2126, 0.7152, 0.0722])


def load(root):
    cams = {}
    for f in sorted((Path(root) / "data/camera").glob("*.json")):
        m = json.loads(f.read_text())["spectral_data"]["data"]["main"]; S = np.array([m[str(int(w))] for w in W], float); cams[f.name.replace("_380_780_5.json", "")] = np.clip(S, 0, None) / S.max(0)
    m = json.loads((Path(root) / "data/training/training_spectral.json").read_text())["spectral_data"]["data"]["main"]
    R = [np.array([m[str(int(w))] for w in W], float).T]
    sh = colour.SpectralShape(W[0], W[-1], W[1] - W[0])
    R.append(np.stack([s.copy().align(sh).values for s in colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"].values()]))
    R = np.clip(np.concatenate(R), 1e-4, 1.0); return cams, R


def fit(x, y, white_x, white_y):
    """非负、相对误差加权、保白 (与 lights.linear_response(white_preserving) 相同)。"""
    w = 1.0 / np.maximum(y.mean(1), 1e-9); M = np.stack([nnls(x * w[:, None], y[:, k] * w)[0] for k in range(3)], 1)
    return M * (white_y / np.maximum(white_x @ M, 1e-12))[None, :]


def main(root, out=None):
    cams, R = load(root); T = lights.training_reflectances(); generation.use("t59_base"); D65 = spectral.illuminant("D65"); gray = np.full((1, 81), 0.18)
    print(len(cams), "台相机,", len(R), "条检验反射光谱, 白平衡", lights.WB_REFERENCE)
    res = {}
    for fk in FILMS:
        kw = recipe(fk); eng = E.Engine(E.Params(**{**kw, "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); stock = eng.e.stock
        sens = 10.0 ** stock.log_sensitivity; corr = eng.p.corrections; lin = "linear_wp" if "linear_white" in corr else "linear"
        lin += "_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else ""

        def show(H): st = eng._develop(eng._log_exposure(H)); return np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(st))), 0, 1)
        lab = lambda v: rgb2lab(np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)[None])[0]
        for cls in lights.classes():
            for known in (True, False):
                for name, L in cls.members:
                    s = 1.0 / (lights.camera_rgb(L) @ LUMA); Lx = L * s; La = L if known else cls.members[0][1]; sa = 1.0 / (lights.camera_rgb(La) @ LUMA); true = R * Lx @ sens
                    fA = film.exposure_response(stock, La, None, "spectral" if cls.key == "daylight" else lin); xc = lights.camera_rgb(T * La * sa); yc = T * La * sa @ sens
                    MC = fit(np.clip(xc, 0, None), yc, np.clip(lights.camera_rgb(La) * sa, 0, None), La * sa @ sens); ref = lab(show(true))
                    for cam, S in cams.items():
                        wb = D65 @ S; c = lambda spec: spec @ S / wb; Dk = 1.0 / (lights.camera_rgb(D65) @ LUMA)
                        x = c(T * D65); y = lights.camera_rgb(T * D65) * Dk; P = np.linalg.lstsq(np.vstack([x, 1e4 * np.ones((1, 3))]), np.vstack([y, 1e4 * np.ones((1, 3))]), rcond=None)[0]   # 保白 3×3
                        rgb = c(R * Lx) @ P * 1.0; MB = fit(c(T * La * sa), yc, c(La * sa), La * sa @ sens)
                        est = dict(A=np.clip(fA(rgb), 1e-9, None), B=np.clip(c(R * Lx) @ MB, 1e-9, None), C=np.clip(np.clip(rgb, 0, None) @ MC, 1e-9, None))
                        for k, h in est.items():
                            e = np.log2(np.maximum(h, 1e-6) / np.maximum(true, 1e-6)); de = deltaE_ciede2000(ref, lab(show(h)))
                            res.setdefault((fk, cls.key, known, cam, k), []).append((float((e ** 2).mean()), float(de.mean())))
    rows = {k: (np.sqrt(np.mean([a for a, _ in v])), np.mean([b for _, b in v])) for k, v in res.items()}; summ = {}
    for known in (True, False):
        for fk in FILMS:
            print(f"\n{fk}  光源{'已知' if known else '只知类别'}   52 台相机中位: 曝光 RMS (档) A / B / C ;  成片 ΔE00 A / B / C")
            for c in [c.key for c in lights.classes()] + ["人造光平均"]:
                keys = [x.key for x in lights.classes() if x.key != "daylight"] if c == "人造光平均" else [c]
                q = {k: np.array([np.mean([rows[(fk, z, known, cam, k)] for z in keys], 0) for cam in cams]) for k in "ABC"}; md = {k: np.median(v, 0) for k, v in q.items()}
                worse = int((q["B"][:, 0] > q["A"][:, 0]).sum()); summ[f"{fk}|{known}|{c}"] = {k: md[k].round(4).tolist() for k in "ABC"} | {"worse": worse}
                print(f"  {c:12s} {md['A'][0]:.3f} {md['B'][0]:.3f} {md['C'][0]:.3f} ({100 * (md['B'][0] / md['A'][0] - 1):+.0f}%)   {md['A'][1]:.2f} {md['B'][1]:.2f} {md['C'][1]:.2f}   B 比 A 差的相机 {worse}")
    if out: Path(out).write_text(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
