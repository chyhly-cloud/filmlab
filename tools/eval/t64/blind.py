"""T64 判据 1–4: 盲测 (IT8.7/2 289 色块, CES 99 种实物), 用生产代码 film.exposure_response(method="measured")。python3 blind.py spectra.npz [输出.json]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forms import *                                                               # noqa: F401,F403
from filmlab import camera

if __name__ == "__main__":
    Z = np.load(sys.argv[1]); generation.use("t62_base"); D65 = spectral.illuminant("D65"); known, mats = camera._prior(); acc, camr, out = {}, {}, {}
    class CamM(camera.Camera):                                                    # 只报告: 相机修正的训练集也换成实测光谱
        def fit(self, L):
            a = lights.training_reflectances; lights.training_reflectances = lights.measured_reflectances
            try: return super().fit(L)
            finally: lights.training_reflectances = a
    for fk in FILMS:
        st, sens, look = setup(fk)
        for cls in lights.classes():
            day = cls.key == "daylight"
            for i, (_, L) in enumerate(cls.members):
                L = L / (lights.camera_rgb(L) @ LUMA); f = {"现行": film.exposure_response(st, L, None, "spectral" if day else "linear_wp_bxyz"), "T64": film.exposure_response(st, L, None, "measured")}
                for ds in ("it8", "ces", "train"):
                    R = Z[ds]; y = R * L @ sens; t = np.log10(y / (L @ sens)); h, c = hue_of(t), np.ptp(t, 1); ref = look(y); k = (abs(h - 180) < 30) & (c > .3)
                    for m, g in f.items():
                        H = np.clip(g(lights.camera_rgb(R * L)), 1e-9, None); e = np.log10(H) - np.log10(y); d = deltaE_ciede2000(ref, look(H)); acc.setdefault((ds, fk, cls.key, m), []).append([d.mean(), np.quantile(d, .95), np.median(e[k, 0]) if k.any() else np.nan])
                    if ds == "ces" and i < 3:
                        for n in mats:
                            rgb = (R * L @ known[n]) @ np.linalg.inv(mats[n]).T; est = {"现行": rgb if day else camera.Camera(n, mats[n], known[n]).observe(rgb, L)}; est["T64"] = est["现行"]
                            if not day: est["T64+相机"] = CamM(n, mats[n], known[n]).observe(rgb, L)
                            for m, x in est.items(): camr.setdefault((n, m, fk, cls.key), []).append(deltaE_ciede2000(ref, look(np.clip(f["现行" if m == "现行" else "T64"](x), 1e-9, None))).mean())
    keys = [c.key for c in lights.classes()]; art = [k for k in keys if k != "daylight"]; g8 = []
    for ds in ("it8", "ces", "train"):
        for fk in FILMS:
            for nm, ks in (("日光", ["daylight"]), ("人造光", art)):
                u, v = (np.nanmean([np.nanmean(acc[(ds, fk, k, m)], 0) for k in ks], 0) for m in ("现行", "T64")); out[f"{ds}|{fk}|{nm}"] = [np.round(u, 3).tolist(), np.round(v, 3).tolist()]
                if ds != "train": g8.append(u[0] - v[0])
                print(f"{'Munsell+叶 (非盲)' if ds == 'train' else ds.upper()} {fk[:9]} {nm}: ΔE {u[0]:.2f} → {v[0]:.2f}  95% {u[1]:.1f} → {v[1]:.1f}  青色红层偏差 {u[2]:+.3f} → {v[2]:+.3f}")
    print(f"8 格平均降低 {np.mean(g8):.3f}, 最小 {np.min(g8):+.3f}")
    r = [(np.mean([x[0] for x in acc[(ds, fk, k, 'T64')]]) / np.mean([x[0] for x in acc[(ds, fk, k, '现行')]]), ds, fk, k) for ds in ("it8", "ces") for fk in FILMS for k in keys]; print("最差的类别:", [(round(a, 3), *b) for a, *b in sorted(r, reverse=True)[:4]])
    v = {m: np.array([np.mean([np.mean(camr[(n, m if k != "daylight" or m != "T64+相机" else "T64", fk, k)]) for fk in FILMS for k in keys]) for n in mats]) for m in ("现行", "T64", "T64+相机")}
    print(f"49 台相机 CES: 现行 {np.median(v['现行']):.2f}  T64 {np.median(v['T64']):.2f} 变差 {(v['T64'] > v['现行']).sum()} 台  T64+相机同训练集 {np.median(v['T64+相机']):.2f} 变差 {(v['T64+相机'] > v['现行']).sum()} 台")
    if len(sys.argv) > 2: Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False))
