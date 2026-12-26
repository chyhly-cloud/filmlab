"""T64 §9 第三轮: 训练集加 NIST 皮肤单数编号 50 人, 其余形式不变。python3 round3.py skin.txt agfait872.mat 纸张目录"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from skin import *                                                                # noqa: F401,F403
from skin import load_nist


def responses(L, sens, st, extra):
    """→ {名称: RGB → 三层曝光}: 旧映射、T64 (190 条)、T64 + extra。"""
    T0 = lights.measured_reflectances(); f = {"旧": film.exposure_response(st, L, None, "spectral"), "T64": lights.measured_response(L, sens)}
    keep = lights.measured_reflectances; lights.measured_reflectances = lambda: np.vstack([T0, np.clip(extra, 1e-4, 1.0)])
    try: f["第三轮"] = lights.measured_response(L, sens)
    finally: lights.measured_reflectances = keep
    return f


if __name__ == "__main__":
    import scipy.io as sio
    from colour import SpectralShape
    from colour.quality.cfi2017 import load_TCS_CIE2017
    R = load_nist(sys.argv[1]); A, B = R[0::2], R[1::2]; W = np.arange(380, 781, 5.0); on = lambda a: np.clip(np.stack([np.interp(W, np.arange(400, 701, 10), r) for r in np.asarray(a, float)]), None, None); sc = lambda r: np.clip(r / (100.0 if np.nanmax(r) > 5 else 1.0), 1e-4, 1.2)
    p = {q.stem: q for q in Path(sys.argv[3]).rglob("*.mat")}; S = {"it8": sc(on(sio.loadmat(sys.argv[2])["agfa"].T)), "ces": sc(load_TCS_CIE2017(SpectralShape(380, 780, 5)).values.T), "paper": sc(np.concatenate([on(sio.loadmat(p[k])[k].T) for k in ("newsprintsce", "papersce", "cardboardsce")]))}
    print({k: len(v) for k, v in S.items()}, "训练皮肤", len(A), "检验", len(B)); generation.use("t64_base"); D = [spectral.illuminant(n) for n in ("D50", "D55", "D65", "D75")]; D = [L / (lights.camera_rgb(L) @ LUMA) for L in D]; N = ("旧", "T64", "第三轮"); o = []
    for fk in ("kodak_portra_400", "fujifilm_pro_400h", "kodak_gold_200", "fujifilm_velvia_100", "cinestill_800t"):
        st = Engine(Params(**{**recipe(fk), "roll": None, "grain": 0})).e.stock; sens = 10.0 ** st.log_sensitivity; e = {n: [] for n in N}
        for L in D:
            for n, f in responses(L, sens, st, A).items(): e[n].append(np.log10(np.maximum(f(lights.camera_rgb(B * L)), 1e-9)) - np.log10(B * L @ sens))
        e = {n: np.concatenate(v) for n, v in e.items()}; r = [np.sqrt(((v - v.mean(1, keepdims=True)) ** 2).mean()) for v in e.values()]; o.append(r); print(f"K1 {fk:20s} 颜色 RMS " + "  ".join(f"{n} {x:.4f}" for n, x in zip(N, r)) + f"   红层偏差 " + "  ".join(f"{v[:, 0].mean():+.3f}" for v in e.values()))
    a = np.array(o); print("K1 平均", np.round(a.mean(0), 4), "第三轮 − 旧 最大", round((a[:, 2] - a[:, 0]).max(), 4)); cells = []
    for fk in FILMS:
        st, sens, look = setup(fk); F = [responses(L, sens, st, A) for L in D]
        for ds, X in (("skin", B), *S.items()):
            v = []
            for n in N:
                v.append(np.concatenate([deltaE_ciede2000(look(X * L @ sens), look(np.clip(f[n](lights.camera_rgb(X * L)), 1e-9, None))) for L, f in zip(D, F)]))
            m = [x.mean() for x in v]; print(f"{'K2' if ds == 'skin' else '集 '} {fk[:9]} {ds:5s} ΔE00 " + "  ".join(f"{n} {x:.2f}" for n, x in zip(N, m)) + f"   95% " + " / ".join(f"{np.quantile(x, .95):.1f}" for x in v))
            if ds != "skin": cells.append(m[0] - m[2])
    print(f"6 格: 平均降低 {np.mean(cells):.3f} (要求 ≥ 0.3), 最小 {np.min(cells):+.3f} (要求 ≥ 0)")
