"""T64 §8 补验肤色: NIST 实测人体皮肤反射光谱 (doi 10.18434/M38597, 100 人, 不入库)。python3 skin.py skin.txt"""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forms import *                                                               # noqa: F401,F403
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe


def load_nist(f):
    rows = list(csv.reader(open(f, encoding="utf-8", errors="replace"))); h = next(i for i, r in enumerate(rows) if r and r[0].startswith("Wavelength")); k = [j for j, n in enumerate(rows[h]) if n.strip() == "Average"]
    d = np.array([[float(r[0])] + [float(r[j]) for j in k] for r in rows[h + 1:] if r and r[0].strip().replace(".", "").isdigit()]); W = np.arange(380, 781, 5.0); return np.stack([np.interp(W, d[:, 0], d[:, j]) for j in range(1, d.shape[1])])


if __name__ == "__main__":
    R = load_nist(sys.argv[1]); print("人数", len(R), "550 nm 反射率范围", R[:, 34].min().round(3), R[:, 34].max().round(3)); generation.use("t64_base"); D = [spectral.illuminant(n) for n in ("D50", "D55", "D65", "D75")]
    D = [L / (lights.camera_rgb(L) @ LUMA) for L in D]; o = []
    for fk in ("kodak_portra_400", "fujifilm_pro_400h", "kodak_gold_200", "fujifilm_velvia_100", "cinestill_800t"):
        st = Engine(Params(**{**recipe(fk), "roll": None, "grain": 0})).e.stock; sens = 10.0 ** st.log_sensitivity; v = []
        for m in ("spectral", "measured"):
            e = np.concatenate([np.log10(np.maximum(film.exposure_response(st, L, None, m)(lights.camera_rgb(R * L)), 1e-9)) - np.log10(R * L @ sens) for L in D]); c = e - e.mean(1, keepdims=True); v.append((np.sqrt((c ** 2).mean()), e.mean(0), np.sqrt((c ** 2).mean(1)).max()))
        o.append((v[0][0], v[1][0])); print(f"{fk:20s} 颜色 RMS {v[0][0]:.4f} → {v[1][0]:.4f}  最差一人 {v[0][2]:.3f} → {v[1][2]:.3f}  三层平均偏差 {np.round(v[0][1], 3)} → {np.round(v[1][1], 3)}")
    a = np.array(o); print(f"K1: 平均 {a[:, 0].mean():.4f} → {a[:, 1].mean():.4f}; 单种胶片最大增加 {(a[:, 1] - a[:, 0]).max():+.4f}")
    for fk in FILMS:
        st, sens, look = setup(fk); d = {m: [] for m in ("spectral", "measured")}
        for L in D:
            ref = look(R * L @ sens)
            for m in d: d[m].append(deltaE_ciede2000(ref, look(np.clip(film.exposure_response(st, L, None, m)(lights.camera_rgb(R * L)), 1e-9, None))))
        x, y = (np.concatenate(d[m]) for m in d); print(f"K2 {fk}: ΔE00 {x.mean():.2f} → {y.mean():.2f}  95% {np.quantile(x, .95):.2f} → {np.quantile(y, .95):.2f}  变差的人 {(y > x).mean():.0%}")
