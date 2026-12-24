"""T61 第二轮: 用相机敏感度做分光源的 相机 → 标准观察者 映射 (判据见文档第 5 节)。用法: python3 sim2.py rawtoaces-data目录 [输出.json]"""
import sys
from sim import *                                                                 # noqa: F401,F403


def rp(x): x = np.clip(x, 0, None); r, g, b = x.T; return np.stack([r, g, b, np.sqrt(r * g), np.sqrt(g * b), np.sqrt(r * b)], 1)


def wp_lstsq(x, y, wx, wy):
    """相对误差加权最小二乘, 白点精确 (拉格朗日乘子)。"""
    w = 1.0 / np.maximum(y @ LUMA, 1e-6)[:, None]; X, Y = x * w, y * w; n = X.shape[1]; G = X.T @ X + 1e-6 * np.trace(X.T @ X) / n * np.eye(n)
    K = np.block([[G, wx[:, None]], [wx[None], np.zeros((1, 1))]]); return np.linalg.solve(K, np.vstack([X.T @ Y, wy[None]]))[:n]


if __name__ == "__main__":
    cams, R = load(sys.argv[1]); T = lights.training_reflectances(); generation.use("t59_base"); D65 = spectral.illuminant("D65"); kD = 1.0 / (lights.camera_rgb(D65) @ LUMA); cache, fc, rows, noise = {}, {}, {}, {}
    rng = np.random.default_rng(1)
    for fk in FILMS:
        eng = E.Engine(E.Params(**{**recipe(fk), "roll": None, "scene_lights": None, "scene_illuminant": "D65", "timing": "gray", "grain": 0})); sens = 10.0 ** eng.e.stock.log_sensitivity; corr = eng.p.corrections
        lin = ("linear_wp" if "linear_white" in corr else "linear") + ("_xyz" if "xyz_exposure" in corr else "_bxyz" if "blue_xyz" in corr else "")

        def show(H): st = eng._develop(eng._log_exposure(H)); return np.clip(eng.scanner.to_rgb(eng.scanner.normalized_density(eng._transmittance(st))), 0, 1)
        lab = lambda v: rgb2lab(np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)[None])[0]
        for cls in lights.classes():
            for name, L in cls.members:
                s = 1.0 / (lights.camera_rgb(L) @ LUMA); ref = lab(show(R * L * s @ sens))
                for known in (True, False):
                    an, La = (name, L) if known else cls.members[0]; sa = 1.0 / (lights.camera_rgb(La) @ LUMA)
                    f = fc.setdefault((fk, cls.key, an), film.exposure_response(eng.e.stock, La, None, "spectral" if cls.key == "daylight" else lin)); de = lambda rgb: float(deltaE_ciede2000(ref, lab(show(np.clip(f(rgb), 1e-9, None)))).mean())
                    rows.setdefault((fk, cls.key, known, "ideal", "A0"), []).append(de(lights.camera_rgb(R * L * s)))
                    for cam, Sc in cams.items():
                        wb = D65 @ Sc; c = lambda q: q @ Sc / wb; k = (cam, cls.key, an)
                        if (cam, "P") not in cache: cache[(cam, "P")] = wp_lstsq(c(T * D65), lights.camera_rgb(T * D65) * kD, c(D65), lights.camera_rgb(D65) * kD)
                        if k not in cache: tx, ty, wx, wy = c(T * La * sa), lights.camera_rgb(T * La) * sa, c(La * sa), lights.camera_rgb(La) * sa; cache[k] = wp_lstsq(tx, ty, wx, wy), wp_lstsq(rp(tx), ty, rp(wx[None])[0], wy)
                        P, (M1, M2) = cache[(cam, "P")], cache[k]; x = c(R * L * s); es = {"A": x @ P, "D1": x @ M1, "D2": rp(x) @ M2}
                        for m, v in es.items(): rows.setdefault((fk, cls.key, known, cam, m), []).append(de(v))
                        if fk == FILMS[0] and known:
                            z = x + rng.normal(0, 0.01, x.shape) * np.sqrt(np.maximum(x, 1e-4)); sd = {m: np.sqrt(np.mean((q - es[m]) ** 2)) for m, q in (("A", z @ P), ("D1", z @ M1), ("D2", rp(z) @ M2))}
                            for m in ("D1", "D2"): noise.setdefault((cam, m), []).append(sd[m] / sd["A"])
    out = {}; keys = [c.key for c in lights.classes()]; art = [k for k in keys if k != "daylight"]; g = lambda fk, ks, kn, cam, m: np.mean([np.mean(rows[(fk, z, kn, cam, m)]) for z in ks])
    for fk in FILMS:
        for kn in (True, False):
            print(f"\n{fk} 光源{'已知' if kn else '只知类别'}: 成片 ΔE00  A0 上限 / A / D1 / D2 (52 台中位)")
            for nm, ks in [(k, [k]) for k in keys] + [("人造光平均", art), ("全部", keys)]:
                v = {m: np.array([g(fk, ks, kn, cam, m) for cam in cams]) for m in ("A", "D1", "D2")}; a0 = g(fk, ks, kn, "ideal", "A0"); w = {m: int((v[m] > v["A"] + 1e-9).sum()) for m in ("D1", "D2")}; md = {m: float(np.median(q)) for m, q in v.items()}
                out[f"{fk}|{kn}|{nm}"] = dict(A0=round(a0, 3), **{m: round(q, 3) for m, q in md.items()}, worse=w); print(f"  {nm:12s} {a0:.2f} / {md['A']:.2f} / {md['D1']:.2f} / {md['D2']:.2f}   变差的相机 D1 {w['D1']} D2 {w['D2']}   拿回上限的 {100 * (md['A'] - md['D1']) / max(md['A'] - a0, 1e-6):.0f}% / {100 * (md['A'] - md['D2']) / max(md['A'] - a0, 1e-6):.0f}%")
    for m in ("D1", "D2"): q = [np.mean(noise[(cam, m)]) for cam in cams]; out["noise_" + m] = round(float(np.median(q)), 3); print("噪声放大 /A", m, round(float(np.median(q)), 3), "最大", round(float(np.max(q)), 3))
    if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False))
